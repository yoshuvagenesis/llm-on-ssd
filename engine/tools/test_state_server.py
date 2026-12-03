"""The server's saved conversations (--state-dir) on tiny models, both architectures, temperature 0.

  python3 test_state_server.py [path/to/moe-engine]        # must end with STATE SERVER TEST PASSED

The rule everything is judged by: an answer must be EXACTLY the answer the same request gets from a server that never left the
conversation (keeps it in memory, with the exact tokens of its earlier answers). A freshly started server is NOT a fair reference
on these tiny random models: they write bytes that are not valid text, so reading an earlier answer back from its text gives other
tokens than were generated. (The engine-level test_state.py compares logits byte for byte against a cold read.) Checks:
  - going A -> B -> A: the saved A is loaded (": restored" in the stream, most of it counted as reused) and the answer is identical,
  - the same message asked again after switching away (DeltaNet: back to the snapshot; reads 1 token),
  - a server restart in between (answers log keeps the history tokens exact),
  - a damaged saved file, a file from another model, a folder that cannot be created, a tiny size limit,
  - without --state-dir nothing is written.
"""
import json
import os
import re
import sys
import tempfile
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_server as ts  # noqa: E402

ts.ENGINE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "target", "release", "moe-engine")
FAILS = []


def check(name, ok, detail=""):
    print(f"   {'OK ' if ok else 'FAIL'} {name}" + (f": {str(detail)[:300]}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def words(tag, n=45):
    return f"{tag}: " + " ".join(f"{tag.lower()}{i % 7}-{(i * 13) % 11}" for i in range(n))


def ask(s, msgs):
    content, comments, _ = s.stream(msgs, max_tokens=12)
    rd = [tuple(int(x) for x in c.split()[2:5]) for c in comments if c.startswith(": reading")]
    rs = [tuple(float(x) for x in c.split()[2:4]) for c in comments if c.startswith(": restored")]
    return content, (rd[0] if rd else None), (rs[0] if rs else None)


def state_stats(s):
    return json.loads(s.req("GET", "/api/stats")[1])["state"]


def chain(pack, tok, first, follow_ups):
    """The reference: one server, no state folder, the conversation simply continues in memory. Returns every answer."""
    s = ts.Server(pack, tok)
    try:
        msgs = list(first)
        out = [ask(s, msgs)[0]]
        for u in follow_ups:
            msgs = msgs + [{"role": "assistant", "content": out[-1]}, {"role": "user", "content": u}]
            out.append(ask(s, msgs)[0])
        return out
    finally:
        s.close()


def run(arch):
    with tempfile.TemporaryDirectory() as d:
        pack, tok = ts.build(d, arch)
        sd = os.path.join(d, "states")
        A1 = [{"role": "user", "content": words("Alpha")}]
        B1 = [{"role": "user", "content": words("Bravo")}]
        ref_a = chain(pack, tok, A1, ["And what then?", "Thanks, one more thing."])
        ref_b = chain(pack, tok, B1, ["Please continue."])
        s = ts.Server(pack, tok, ["--state-dir", sd])
        try:
            a1, rd, rs = ask(s, A1)
            check("first request: nothing to restore, and the answer equals the reference", rs is None and a1 == ref_a[0], (a1, ref_a[0]))
            b1, rd, rs = ask(s, B1)
            check("second conversation: the answer equals the reference", b1 == ref_b[0], (b1, ref_b[0]))
            st = state_stats(s)
            check("switching to B saves A (one state on disk)", st["saves"] == 1 and st["saved"] == 1 and len(os.listdir(sd)) >= 1, st)
            files = [f for f in os.listdir(sd) if f.endswith(".state")]
            check("saved files are private (0600), folder 0700", all(oct(os.stat(os.path.join(sd, f)).st_mode & 0o777) == "0o600" for f in files)
                  and oct(os.stat(sd).st_mode & 0o777) == "0o700")
            A2 = A1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": "And what then?"}]
            a2, rd, rs = ask(s, A2)
            check("going back to A loads the saved state", rs is not None and rs[0] > 40, (rd, rs))
            check("...and reads only the new message", rd is not None and rd[2] > 40 and rd[1] < 40, rd)
            check("...and the answer is identical to the one from a server that never left the conversation", a2 == ref_a[1], (a2, ref_a[1]))
            B2 = B1 + [{"role": "assistant", "content": b1}, {"role": "user", "content": "Please continue."}]
            b2, rd, rs = ask(s, B2)
            check("going back to B loads B (saved when A came back)", rs is not None, (rd, rs))
            check("...with the identical answer", b2 == ref_b[1], (b2, ref_b[1]))
            st = state_stats(s)
            check("statistics count the saves and loads", st["restores"] == 2 and st["saves"] >= 2 and st["last"]["action"] == "restored", st)
            # the same message again, right after switching away (a DeltaNet state saved with its snapshot can serve it; once the
            # conversation has moved on to a second turn nothing can, in memory or on disk, because a recurrent state cannot be cut)
            C1 = [{"role": "user", "content": words("Charlie")}]
            D1 = [{"role": "user", "content": words("Delta")}]
            c1, rd, rs = ask(s, C1)
            ask(s, D1)
            again, rd, rs = ask(s, C1)
            check("the same message again after switching away is answered from the saved state (reads one token)",
                  rs is not None and rd is not None and rd[1] == 1, (rd, rs))
            check("...and gives the same answer as the first time", again == c1, (again, c1))
        finally:
            s.close()
        # restart: the saved conversations are still there, and the history re-renders to the same tokens
        s = ts.Server(pack, tok, ["--state-dir", sd])
        try:
            A3 = A2 + [{"role": "assistant", "content": a2}, {"role": "user", "content": "Thanks, one more thing."}]
            a3, rd, rs = ask(s, A3)
            check("after a restart a saved conversation is loaded", rs is not None and rs[0] > 40, (rd, rs))
            check("...with the identical answer", a3 == ref_a[2], (a3, ref_a[2]))
        finally:
            s.close()
        # a different model's files in the same folder are ignored and left alone
        d2 = os.path.join(d, "other")
        os.makedirs(d2)
        import numpy as np
        saved_rng = np.random.default_rng
        np.random.default_rng = lambda seed=None, _o=saved_rng: _o(99 if seed == 3 else seed)  # a different random model
        try:
            pack2, tok2 = ts.build(d2, arch)
        finally:
            np.random.default_rng = saved_rng
        before = sorted((f, os.stat(os.path.join(sd, f)).st_size) for f in os.listdir(sd) if f.endswith(".state"))
        s2 = ts.Server(pack2, tok2, ["--state-dir", sd])
        try:
            st0 = state_stats(s2)
            r2, rd, rs = ask(s2, A3)
            check("a server for another model finds none of the saved conversations and loads nothing", st0["saved"] == 0 and rs is None, (st0, rs))
        finally:
            s2.close()
        after = sorted((f, os.stat(os.path.join(sd, f)).st_size) for f in os.listdir(sd) if f.endswith(".state"))
        check("...and leaves the first model's files alone", all(x in after for x in before), (before, after))
        s = ts.Server(pack, tok, ["--state-dir", sd])
        try:
            a3c, rd, rs = ask(s, A3)
            check("...so the first model can still load its own conversation afterwards", rs is not None and a3c == ref_a[2], (rs, a3c, ref_a[2]))
        finally:
            s.close()
        # a damaged state file is never used: the conversation is read again, the answer is still right
        for f in [f for f in os.listdir(sd) if f.endswith(".state")]:
            p = os.path.join(sd, f)
            raw = bytearray(open(p, "rb").read())
            raw[len(raw) // 2] ^= 0xFF
            open(p, "wb").write(bytes(raw))
        s = ts.Server(pack, tok, ["--state-dir", sd])
        try:
            damaged = {f for f in os.listdir(sd) if f.endswith(".state")}
            a3b, rd, rs = ask(s, A3)
            st = state_stats(s)
            check("a damaged state file is refused and the conversation is read again", rs is None and a3b == ref_a[2] and "could not be loaded" in st["error"], (rs, st))
            now = {f for f in os.listdir(sd) if f.endswith(".state")}
            check("...and the damaged file is removed from the folder", len(damaged - now) >= 1, (damaged, now))
        finally:
            s.close()
        # a state file that ends in the middle of its arrays (a disk that filled up, a copy cut short) is refused AND leaves nothing
        # behind: the half-read DeltaNet state used to stay while the position was still 0, so the next conversation started from it
        sd3 = os.path.join(d, "states_cut")
        s = ts.Server(pack, tok, ["--state-dir", sd3])
        try:
            c1, _, _ = ask(s, A1)
            ask(s, B1)
        finally:
            s.close()
        for f in [f for f in os.listdir(sd3) if f.endswith(".state")]:
            p = os.path.join(sd3, f)
            raw = open(p, "rb").read()
            open(p, "wb").write(raw[:len(raw) // 2])
        s = ts.Server(pack, tok, ["--state-dir", sd3])
        try:
            C2 = A1 + [{"role": "assistant", "content": c1}, {"role": "user", "content": "And what then?"}]
            c2, rd, rs = ask(s, C2)
            check("a state file cut short is refused and the next answer is not affected by the half-read state",
                  rs is None and c2 == ref_a[1] and "could not be loaded" in state_stats(s)["error"], (rs, c2, ref_a[1], state_stats(s)))
        finally:
            s.close()
        # a size limit keeps only the newest state
        sd2 = os.path.join(d, "states_small")
        s = ts.Server(pack, tok, ["--state-dir", sd2, "--state-max-gb", "0.00002"])
        try:
            ask(s, A1)
            ask(s, B1)
            ask(s, [{"role": "user", "content": words("Charlie")}])
            ask(s, [{"role": "user", "content": words("Delta")}])
            st = state_stats(s)
            ok_files = [f for f in os.listdir(sd2) if f.endswith(".state")]
            check("a tiny size limit keeps only the newest state", len(ok_files) == 1 and st["saved"] == 1, (ok_files, st))
            a2s, rd, rs = ask(s, A2)
            check("...and the answer (read again, with the exact earlier tokens) still equals the reference", a2s == ref_a[1], (a2s, ref_a[1]))
        finally:
            s.close()
        # a folder that cannot be created: the server still works
        s = ts.Server(pack, tok, ["--state-dir", "/proc/not-allowed/states"])
        try:
            r, rd, rs = ask(s, A1)
            check("an unusable state folder does not stop the server", r == a1 and not state_stats(s)["enabled"])
        finally:
            s.close()
        # without --state-dir nothing is written
        s = ts.Server(pack, tok)
        try:
            ask(s, A1)
            ask(s, B1)
            check("without --state-dir nothing is saved", not state_stats(s)["enabled"] and state_stats(s)["saves"] == 0)
        finally:
            s.close()


def main():
    for arch in ("qwen3", "qwen35"):
        print(f"===== {'Qwen3-MoE' if arch == 'qwen3' else 'Qwen3.5/3.6-MoE (DeltaNet)'}")
        run(arch)
    print("STATE SERVER TEST PASSED" if not FAILS else "STATE SERVER TEST FAILED: " + "; ".join(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
