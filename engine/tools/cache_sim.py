#!/usr/bin/env python3
"""Replay a routing trace (engine --dump-routing FILE) through expert-cache policies, offline.

  python3 cache_sim.py trace.bin --cache-gb 3.2 --block-mb 1.4 [--engine-reuse 71.3] [--sweep 1,2,3,4]

The replay follows what the engine demands: for every forward call, layer by layer, the distinct experts of the call's tokens in
order of first use (the engine's own order). A cache of `cache-gb / block-mb` blocks serves them. Reported per policy: share of
demanded blocks found in the cache, overall and for generation only (calls of one token), and SSD megabytes read per generated token.

Model limits, stated plainly: it counts demand accesses only. The engine's guesses (prefetch) also occupy slots, which lowers its real
hit rate a little; so first CALIBRATE: run the LRU line against the engine's own "from cache" figure for the same run (--engine-reuse)
and only trust a policy ranking if they agree within a point or two. Routing at temperature 0 is deterministic, so one trace can be
replayed any number of times.
"""
import argparse
import struct
import sys
from collections import OrderedDict, defaultdict

MAGIC = b"MOEROUTE1\n"


def read_trace(path):
    """-> (layers, experts, topk, calls); calls = [(tokens, pos, request, [(layer, [expert order of first use], [experts of the last 8 tokens, sorted])])]"""
    data = open(path, "rb").read()
    if not data.startswith(MAGIC):
        raise SystemExit("not a routing trace (bad magic)")
    o = len(MAGIC)
    layers, experts, topk = struct.unpack_from("<3I", data, o)
    o += 12
    calls, request = [], 0
    cur = None
    while o < len(data):
        t = data[o]
        o += 1
        if t == 0x10:
            n, pos = struct.unpack_from("<2I", data, o)
            o += 8
            cur = (n, pos, request, [])
            calls.append(cur)
        elif t == 0x11:
            layer = data[o]
            o += 1
            n = cur[0]
            need = n * topk * 2
            if o + need > len(data):
                break  # a cut tail (the process was stopped): ignore the partial record
            ids = struct.unpack_from(f"<{n * topk}H", data, o)
            o += need
            seen, order = set(), []
            for e in ids:
                if e not in seen:
                    seen.add(e)
                    order.append(e)
            tail = sorted(set(ids[max(0, n - 8) * topk:])) if n > 1 else []  # the engine keeps the last 8 tokens' experts warm
            cur[3].append((layer, order, tail))
        elif t == 0x12:
            request, kept = struct.unpack_from("<2I", data, o)
            o += 8
        else:
            raise SystemExit(f"bad record type {t:#x} at byte {o - 1}")
    return layers, experts, topk, calls


# ---- policies: key = (layer, expert). access(key, protect) -> True on a hit. `protect` = the keys the current layer needs: like the
# engine (which marks every expert of a layer as demanded before it reads any), a miss never evicts one of them.

def _victim(d, protect):
    for k in d:
        if k not in protect:
            return k
    return next(iter(d))


class LRU:
    name = "LRU (the engine today)"

    def __init__(self, cap, **_):
        self.cap, self.d = cap, OrderedDict()

    def __contains__(self, k):
        return k in self.d

    def touch(self, k):
        if k in self.d:
            self.d.move_to_end(k)

    def access(self, k, protect=frozenset()):
        d = self.d
        if k in d:
            d.move_to_end(k)
            return True
        if len(d) >= self.cap:
            del d[_victim(d, protect)]
        d[k] = 1
        return False


class SLRU:
    """Segmented LRU: a block must be used twice before it is protected from the one-off blocks of a long prompt."""

    def __init__(self, cap, frac=0.8, **_):
        self.cap = cap
        self.pcap = max(1, int(cap * frac))
        self.prob, self.prot = OrderedDict(), OrderedDict()
        self.name = f"SLRU (protected {int(frac * 100)}%)"

    def __contains__(self, k):
        return k in self.prot or k in self.prob

    def touch(self, k):
        if k in self.prot:
            self.prot.move_to_end(k)
        elif k in self.prob:
            self.prob.move_to_end(k)

    def access(self, k, protect=frozenset()):
        if k in self.prot:
            self.prot.move_to_end(k)
            return True
        if k in self.prob:
            del self.prob[k]
            self.prot[k] = 1
            if len(self.prot) > self.pcap:
                old = next(iter(self.prot))
                del self.prot[old]
                self.prob[old] = 1
            return True
        if len(self.prob) + len(self.prot) >= self.cap:
            if self.prob:
                del self.prob[_victim(self.prob, protect)]
            else:
                del self.prot[_victim(self.prot, protect)]
        self.prob[k] = 1
        return False


class LayerQuota:
    """One LRU per layer with a fixed share of the cache. Shares: equal, or proportional to `weights` (from a trace)."""

    def __init__(self, cap, layers=0, weights=None, label="equal", **_):
        w = weights or [1.0] * layers
        tot = sum(w)
        self.q = [max(1, int(cap * x / tot)) for x in w]
        self.d = [OrderedDict() for _ in range(layers)]
        self.name = f"per-layer quota ({label})"

    def __contains__(self, k):
        return k in self.d[k[0]]

    def touch(self, k):
        if k in self.d[k[0]]:
            self.d[k[0]].move_to_end(k)

    def access(self, k, protect=frozenset()):
        d, q = self.d[k[0]], self.q[k[0]]
        if k in d:
            d.move_to_end(k)
            return True
        if len(d) >= q:
            del d[_victim(d, protect)]
        d[k] = 1
        return False


class FreqAdmit:
    """LRU, but a new block only replaces the least recently used one if it has been wanted at least as often (counts are halved
    regularly, so the memory of what a conversation uses fades)."""
    name = "LRU + frequency admission"

    def __init__(self, cap, **_):
        self.cap, self.d, self.f, self.n = cap, OrderedDict(), defaultdict(int), 0

    def __contains__(self, k):
        return k in self.d

    def touch(self, k):
        if k in self.d:
            self.d.move_to_end(k)

    def access(self, k, protect=frozenset()):
        self.n += 1
        if self.n % (self.cap * 8) == 0:
            self.f = defaultdict(int, {a: b // 2 for a, b in self.f.items() if b > 1})
        self.f[k] += 1
        d = self.d
        if k in d:
            d.move_to_end(k)
            return True
        if len(d) >= self.cap:
            victim = _victim(d, protect)
            if self.f[k] < self.f[victim]:
                return False  # not admitted: read once, not kept
            del d[victim]
        d[k] = 1
        return False


def replay(calls, policy):
    """The engine's order of events: per layer, every expert the layer needs is demanded at once (cached ones cannot be evicted by this
    layer's misses), the cached ones are used first, then the missing ones in order of first use; after reading a prompt the experts of
    its last 8 tokens are touched (layer 0 last, so generation starts with them)."""
    hit = tot = dhit = dtot = dtokens = 0
    for n, _pos, _req, per_layer in calls:
        if n == 1:
            dtokens += 1
        for layer, order, _tail in per_layer:
            keys = [(layer, e) for e in order]
            protect = frozenset(keys)
            present = [k for k in keys if k in policy]
            absent = [k for k in keys if k not in policy]
            for k in present + absent:
                h = policy.access(k, protect)
                tot += 1
                hit += h
                if n == 1:
                    dtot += 1
                    dhit += h
        if n > 1:
            for layer, _order, tail in reversed(per_layer):
                for e in tail:
                    policy.touch((layer, e))
    return hit, tot, dhit, dtot, dtokens


def replay_warm(calls, policy, conv_of, warm_blocks):
    """Like `replay`, but at the start of every request of a conversation that has a profile (the experts it used while generating in its
    earlier requests, hottest first) the `warm_blocks` hottest ones are loaded into the cache first. Those loads are SSD reads and are
    counted. Returns (misses during the requests, blocks read by the warm-ups, requests that were warmed)."""
    from collections import Counter
    prof, cur_req, cur_conv, misses, warmed, nwarm = {}, None, None, 0, 0, 0
    for n, _pos, req, per_layer in calls:
        if req != cur_req:
            cur_req, cur_conv = req, conv_of(req)
            hot = [k for k, _ in prof.get(cur_conv, Counter()).most_common(warm_blocks)] if warm_blocks and cur_conv else []
            if hot:
                nwarm += 1
                for k in reversed(hot):  # the hottest end up the most recently used
                    if k not in policy:
                        warmed += 1
                    policy.access(k)
        for layer, order, _tail in per_layer:
            keys = [(layer, e) for e in order]
            protect = frozenset(keys)
            for k in [k for k in keys if k in policy] + [k for k in keys if k not in policy]:
                misses += not policy.access(k, protect)
            if n == 1 and cur_conv:
                c = prof.setdefault(cur_conv, Counter())
                c.update(keys)
        if n > 1:
            for layer, _order, tail in reversed(per_layer):
                for e in tail:
                    policy.touch((layer, e))
    return misses, warmed, nwarm


def affinity(calls, conv_of, k):
    """Does a conversation's own earlier generation predict its next generation better than other conversations' does? For every request
    that has history: the share of its generation's expert accesses covered by the k hottest experts of (a) its own earlier generation,
    (b) the same number of requests of other conversations, (c) all earlier generation, (d) the previous request."""
    from collections import Counter
    gen = {}
    for n, _p, req, per_layer in calls:
        if n == 1:
            c = gen.setdefault(req, Counter())
            for layer, order, _t in per_layer:
                c.update((layer, e) for e in order)
    cover = lambda target, hot: sum(v for x, v in target.items() if x in hot) / sum(target.values())
    hotset = lambda c: {x for x, _ in c.most_common(k)}
    res = {"own": [], "other": [], "all": [], "previous": []}
    for r in sorted(gen):
        mine = [q for q in gen if q < r and conv_of(q) and conv_of(q) == conv_of(r)]
        others = [q for q in sorted(gen) if q < r and conv_of(q) != conv_of(r)]
        if not mine or not others:
            continue
        own, oth, glob = Counter(), Counter(), Counter()
        for q in mine:
            own += gen[q]
        for q in others[-len(mine):]:
            oth += gen[q]
        for q in gen:
            if q < r:
                glob += gen[q]
        for name, h in (("own", own), ("other", oth), ("all", glob), ("previous", gen.get(r - 1, Counter()))):
            res[name].append(cover(gen[r], hotset(h)))
    return {n: sum(v) / len(v) for n, v in res.items() if v}, len(res["own"])


def layer_weights(calls, layers, upto=0.5):
    """Distinct experts each layer used in the first part of the trace: a layer that touches more experts needs more room."""
    seen = [set() for _ in range(layers)]
    for _n, _p, _r, per_layer in calls[: max(1, int(len(calls) * upto))]:
        for layer, order, _tail in per_layer:
            seen[layer].update(order)
    return [max(1, len(s)) for s in seen]


def policies(cap, layers, calls):
    return [
        LRU(cap),
        SLRU(cap, 0.8),
        SLRU(cap, 0.5),
        LayerQuota(cap, layers=layers),
        LayerQuota(cap, layers=layers, weights=layer_weights(calls, layers), label="by distinct experts, first half"),
        FreqAdmit(cap),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--cache-gb", type=float, default=3.0)
    ap.add_argument("--block-mb", type=float, required=True, help="size of one expert block (the engine prints 'expert block X MB')")
    ap.add_argument("--sweep", help="comma-separated cache sizes in GB, instead of --cache-gb")
    ap.add_argument("--conv-pattern", help="conversation of each request in order, repeated, e.g. ABCD; a conversation can then be warmed with the "
                    "experts it used before (a letter that never returns, like a one-off chat, gets no profile: use a letter in --one-off)")
    ap.add_argument("--one-off", default="", help="letters of --conv-pattern whose chats are new every time (no profile)")
    ap.add_argument("--warm", default="0,100,300,600,1468", help="blocks to load when a conversation comes back (with --conv-pattern)")
    ap.add_argument("--engine-reuse", type=float, help="the engine's own 'from cache' percentage for this run, to calibrate the LRU line")
    a = ap.parse_args()
    layers, experts, topk, calls = read_trace(a.trace)
    requests = len({c[2] for c in calls})
    print(f"trace: {len(calls)} forward calls, {layers} layers x {experts} experts (top-{topk}), {requests} request(s), "
          f"{sum(1 for c in calls if c[0] == 1)} generated tokens")
    sizes = [float(x) for x in a.sweep.split(",")] if a.sweep else [a.cache_gb]
    for gb in sizes:
        cap = int(gb * 1e3 / a.block_mb)
        print(f"\ncache {gb:g} GB = {cap} blocks of {a.block_mb:g} MB ({cap / (layers * experts) * 100:.0f}% of all {layers * experts} experts)")
        print(f"  {'policy':46s} {'from cache':>10s} {'generation':>10s} {'SSD MB/token':>13s}")
        for p in policies(cap, layers, calls):
            hit, tot, dhit, dtot, dtok = replay(calls, p)
            mb = (dtot - dhit) * a.block_mb / max(1, dtok)
            print(f"  {p.name:46s} {hit / max(1, tot) * 100:9.1f}% {dhit / max(1, dtot) * 100:9.1f}% {mb:13.1f}")
        if a.conv_pattern:
            pat = a.conv_pattern
            conv_of = lambda r: None if pat[(r - 1) % len(pat)] in a.one_off else pat[(r - 1) % len(pat)]
            aff, nreq = affinity(calls, conv_of, cap)
            print(f"\n  affinity ({nreq} requests with history): the {cap} hottest experts of ... cover this share of the next generation's accesses "
                  f"(random choice: {cap / (layers * experts) * 100:.0f}%): " + ", ".join(f"{n} {v * 100:.1f}%" for n, v in aff.items()))
            print(f"\n  warming a returning conversation with its own hottest experts (LRU, total SSD traffic incl. the warm-up reads):")
            print(f"  {'warm blocks':>12s} {'misses':>8s} {'warm reads':>11s} {'SSD GB total':>13s} {'vs no warm':>11s}")
            base = None
            for w in [int(x) for x in a.warm.split(",")]:
                m, wr, nw = replay_warm(calls, LRU(cap), conv_of, w)
                gbt = (m + wr) * a.block_mb / 1e3
                base = gbt if base is None else base
                print(f"  {w:12d} {m:8d} {wr:11d} {gbt:13.2f} {(gbt / base - 1) * 100:+10.1f}%")
        if a.engine_reuse is not None and gb == sizes[0]:
            h, t, *_ = replay(calls, LRU(cap))
            print(f"  calibration: simulated LRU {h / max(1, t) * 100:.1f}% against the engine's {a.engine_reuse:.1f}% "
                  f"(difference {h / max(1, t) * 100 - a.engine_reuse:+.1f} points)")


if __name__ == "__main__":
    main()
