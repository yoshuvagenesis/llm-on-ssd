"""Tests for --dump-routing and cache_sim.py (synthetic models; real routing is needed to rank policies, not to test the tooling).

  python3 test_routing.py [path/to/moe-engine]       # must end with ROUTING TEST PASSED
"""
import os
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np

import cache_sim as cs
import test_state as ts

FAILS = []


def check(name, ok, detail=""):
    print(f"   {'OK  ' if ok else 'FAIL'} {name}" + ("" if ok else f": {detail}"))
    if not ok:
        FAILS.append(name)


def write_trace(path, layers, experts, topk, calls):
    """calls: [(tokens, pos, [(layer, [expert ids, tokens*topk of them])])]; written exactly as the engine does."""
    with open(path, "wb") as f:
        f.write(cs.MAGIC + struct.pack("<3I", layers, experts, topk))
        for n, pos, per_layer in calls:
            f.write(b"\x10" + struct.pack("<2I", n, pos))
            for layer, ids in per_layer:
                f.write(bytes([0x11, layer]) + struct.pack(f"<{len(ids)}H", *ids))


def policy_tests():
    # scan resistance: a hot set used twice, a long scan of one-off blocks, then the hot set again
    seq = [(0, e) for e in (1, 2)] * 2 + [(0, e) for e in range(100, 120)] + [(0, e) for e in (1, 2)]
    res = {}
    for P in (cs.LRU(8), cs.SLRU(8, 0.5)):
        res[P.name] = [P.access(k) for k in seq]
    lru, slru = res[cs.LRU(8).name], res[cs.SLRU(8, 0.5).name]
    check("LRU: the scan flushes the hot set (both hot blocks miss afterwards)", lru[-2:] == [False, False], lru[-2:])
    check("SLRU: the hot set survives the scan", slru[-2:] == [True, True], slru[-2:])
    check("every policy: capacity is never exceeded", all(
        (lambda P: ([P.access((0, e)) for e in range(50)], (len(P.d) if hasattr(P, "d") and not isinstance(P.d, list) else
                                                           len(P.prob) + len(P.prot) if hasattr(P, "prot") else sum(len(x) for x in P.d)))[1] <= 8)(P)
        for P in (cs.LRU(8), cs.SLRU(8, 0.5), cs.FreqAdmit(8), cs.LayerQuota(8, layers=4))))
    # frequency admission: a one-off block does not replace a block used many times
    P = cs.FreqAdmit(2)
    for _ in range(5):
        P.access((0, 1)); P.access((0, 2))
    P.access((0, 99))
    check("frequency admission keeps proven blocks against a one-off", P.access((0, 1)) and P.access((0, 2)))
    # per-layer quota: a layer cannot take another layer's share
    Q = cs.LayerQuota(4, layers=2)
    for e in range(10):
        Q.access((0, e))
    Q.access((1, 7))
    check("per-layer quota: layer 0's scan leaves layer 1's block alone", Q.access((1, 7)))


def trace_tests(engine):
    for arch in ("qwen35", "qwen3"):
        with tempfile.TemporaryDirectory() as d:
            pack = ts.build(d, arch, "q8")
            P = ts.ids(37, 1)
            j = ",".join(map(str, P))
            base = ["--pack", pack, "--prompt-ids", j, "--max-new", "6", "--prefill-batch", "16"]
            tr, la, lb = os.path.join(d, "r.bin"), os.path.join(d, "a.bin"), os.path.join(d, "b.bin")
            r1 = ts.run(base + ["--dump-routing", tr, "--dump-logits", la])
            r2 = ts.run(base + ["--dump-logits", lb])
            check(f"{arch}: both runs succeed", r1.returncode == 0 and r2.returncode == 0, (r1.stderr + r2.stderr)[-300:])
            check(f"{arch}: dumping the routing does not change the output (logits byte-identical)", open(la, "rb").read() == open(lb, "rb").read())
            layers, experts, topk, calls = cs.read_trace(tr)
            check(f"{arch}: header matches the model", layers > 0 and experts > 1 and topk > 0, (layers, experts, topk))
            toks = [c[0] for c in calls]
            check(f"{arch}: the prompt was read in chunks of 16, then generation one token at a time", toks[:3] == [16, 16, 5] and set(toks[3:]) == {1}, toks)
            check(f"{arch}: every call has a record for every layer, in order", all([x[0] for x in c[3]] == list(range(layers)) for c in calls))
            check(f"{arch}: expert ids are valid", all(0 <= e < experts for c in calls for _l, o, _t in c[3] for e in o))
            # with a cache that holds everything, the engine's own "from cache" figure must equal the simulated LRU's
            m = re.search(r"from cache ([\d.]+)%", r1.stderr)
            h, t, *_ = cs.replay(calls, cs.LRU(layers * experts))
            check(f"{arch}: simulated LRU (everything fits) equals the engine's own 'from cache' figure",
                  m is not None and abs(float(m.group(1)) - h / t * 100) < 0.15, (m and m.group(1), h / t * 100))


def calibration_test():
    """With the guesses switched off the engine makes demand accesses only, so a simulated LRU of the same size must give exactly the
    engine's own 'from cache' figure, even with a cache small enough to evict constantly. (Exact for qwen35; the engine's own figure moves by
    about half a point between identical runs on qwen3, because reader threads make a few eviction decisions timing-dependent: so the
    bound is one point.)"""
    for arch in ("qwen35", "qwen3"):
        with tempfile.TemporaryDirectory() as d:
            pack = ts.build(d, arch, "q8")
            P = ",".join(map(str, ts.ids(60, 4)))
            for cache_gb in ("0.0000002", "0.0000004"):
                tr = os.path.join(d, "c.bin")
                r = ts.run(["--pack", pack, "--prompt-ids", P, "--max-new", "30", "--prefill-batch", "16", "--prefetch-width", "0",
                            "--cache-gb", cache_gb, "--dump-routing", tr])
                m, n = re.search(r"from cache ([\d.]+)%", r.stderr), re.search(r"expert cache [\d.]+ \((\d+) blocks", r.stderr)
                layers, experts, topk, calls = cs.read_trace(tr)
                if not (m and n):
                    check(f"{arch}: finite-cache calibration ran", False, r.stderr[-300:])
                    continue
                cap = int(n.group(1))
                h, t, *_ = cs.replay(calls, cs.LRU(cap))
                check(f"{arch}: cache of {cap} blocks (guesses off): simulated LRU {h / t * 100:.1f}% equals the engine's {m.group(1)}%",
                      0 < cap < layers * experts and abs(float(m.group(1)) - h / t * 100) < 1.0, (cap, m.group(1), h / t * 100))


def main():
    print("== policies")
    policy_tests()
    print("== trace from the engine")
    trace_tests(ts.ENGINE)
    print("== finite-cache calibration")
    calibration_test()
    print("ROUTING TEST PASSED" if not FAILS else "ROUTING TEST FAILED: " + "; ".join(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
