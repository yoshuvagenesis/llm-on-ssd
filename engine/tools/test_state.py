"""Saving and loading the conversation state must give EXACTLY the numbers of a model that never stopped.

  python test_state.py [path/to/moe-engine]        # must end with STATE TEST PASSED

On tiny random models (Qwen3 attention-only and Qwen3.5/3.6 with DeltaNet), q8 and q4b dense, AVX2 and SSE kernels:
  1. read P1, save, load, read P2: the logits for P2 are byte-identical to reading P1+P2 in one go (also with different prompt batch sizes),
  2. the same after going back inside the loaded conversation (--truncate-to), which for DeltaNet models means back to the saved snapshot,
  3. a damaged file, a truncated file, a file saved by other kernels or another pack, and garbage are all refused (never half loaded),
  4. the state file is private (mode 0600) and no temporary file is left behind.
"""
import os
import stat
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "trace"))
import qwen35_ref  # noqa: E402
import selftest  # noqa: E402
from reference_check import CFG  # noqa: E402

ENGINE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "target", "release", "moe-engine")
V = 512
FAILS = []


def check(name, ok, detail=""):
    print(f"   {'OK ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def run(args, env=None):
    e = dict(os.environ)
    e.pop("MOE_SIMD", None)
    e.update(env or {})
    return subprocess.run([ENGINE, *args, "--threads", "2"], capture_output=True, text=True, env=e)


def logits(path):
    return np.fromfile(path, np.float32).reshape(-1, V)


def build(d, arch, dense):
    if arch == "qwen35":
        qwen35_ref.build(d, np.random.default_rng(21))
    else:
        selftest.CFG.clear()
        selftest.CFG.update(CFG)
        selftest.build(d, np.random.default_rng(21))
    pack = os.path.join(d, "m.moe")
    subprocess.run([sys.executable, os.path.join(HERE, "convert.py"), "--model", d, "--out", pack, "--dense-fmt", dense], check=True, stdout=subprocess.DEVNULL)
    return pack


def ids(n, seed):
    return [int(x) for x in np.random.default_rng(seed).integers(0, V, n)]


def one(arch, dense, simd):
    env = {"MOE_SIMD": simd} if simd else {}
    tag = f"{arch} dense {dense} kernels {simd or 'default'}"
    with tempfile.TemporaryDirectory() as d:
        pack = build(d, arch, dense)
        P1, P2 = ids(37, 1), ids(23, 2)
        j = lambda v: ",".join(map(str, v))
        sf = os.path.join(d, "s.state")
        # straight run: P1 + P2 in one go
        straight = os.path.join(d, "y.bin")
        r = run(["--pack", pack, "--prompt-ids", j(P1 + P2), "--max-new", "5", "--dump-logits", straight, "--prefill-batch", "512"], env)
        assert r.returncode == 0, r.stderr
        Y = logits(straight)
        # save after P1 (with the snapshot just before its last token, as the server does), load, read P2
        r = run(["--pack", pack, "--prompt-ids", j(P1), "--max-new", "1", "--save-state", sf, "--snapshot-before-last", "--prefill-batch", "16"], env)
        assert r.returncode == 0, r.stderr
        check(f"{tag}: state file is private (0600) and no temporary file is left",
              stat.S_IMODE(os.stat(sf).st_mode) == 0o600 and not os.path.exists(sf[:-6] + ".tmp"))
        for batch in (512, 8):
            xf = os.path.join(d, "x.bin")
            r = run(["--pack", pack, "--load-state", sf, "--prompt-ids", j(P2), "--max-new", "5", "--dump-logits", xf, "--prefill-batch", str(batch)], env)
            X = logits(xf) if r.returncode == 0 else None
            ok = r.returncode == 0 and X.shape[0] == Y.shape[0] - len(P1) and np.array_equal(X, Y[len(P1):])
            check(f"{tag}: load then read P2 (prompt batch {batch}) is byte-identical to reading P1+P2 in one go", ok, (r.stderr or "")[-300:])
        # what a loaded conversation already holds counts against --max-context (len(P1) = 37 tokens are in the file)
        r = run(["--pack", pack, "--load-state", sf, "--prompt-ids", j(P2), "--max-new", "5", "--max-context", "50"], env)
        check(f"{tag}: a loaded conversation plus the prompt that do not fit in --max-context are refused", r.returncode != 0 and "do not fit" in r.stderr, r.stderr[-200:])
        r = run(["--pack", pack, "--load-state", sf, "--prompt-ids", j(P2), "--max-new", "50", "--max-context", "70"], env)
        check(f"{tag}: ...and the answer is shortened to the room that is left (70 - 37 - 23 = 10)", r.returncode == 0 and "generating at most 10 tokens" in r.stderr, r.stderr[-200:])
        r = run(["--pack", pack, "--serve", "--load-state", sf], env)
        check(f"{tag}: --load-state together with --serve is refused (the server loads conversations itself)", r.returncode != 0 and "one-shot" in r.stderr, r.stderr[-200:])
        # go back inside the loaded conversation: to the snapshot position (the saved snapshot is exact), and to a position in the
        # middle (an attention-only model cuts its KV cache there; a DeltaNet model cannot and starts over from 0)
        for cut in (len(P1) - 1, 20):
            xf = os.path.join(d, "t.bin")
            r = run(["--pack", pack, "--load-state", sf, "--truncate-to", str(cut), "--prompt-ids", j(P2), "--max-new", "1"], env)
            kept = next((int(ln.split()[2]) for ln in r.stderr.splitlines() if ln.startswith("truncated to")), None)
            if r.returncode != 0 or kept is None:
                check(f"{tag}: load then go back to {cut}", False, r.stderr[-300:])
                continue
            rest = (P1 + P2)[kept:]  # what the model has not read after going back to `kept` tokens
            rr = run(["--pack", pack, "--load-state", sf, "--truncate-to", str(cut), "--prompt-ids", j(rest), "--max-new", "5", "--dump-logits", xf], env)
            check(f"{tag}: load, go back to {cut} (the model kept {kept}) and read on is byte-identical",
                  rr.returncode == 0 and np.array_equal(logits(xf), logits(straight)[kept:]), rr.stderr[-200:])
        if arch == "qwen35":
            # A snapshot of a conversation that is gone must not survive. Load P1's state (its snapshot is at len(P1)-1), cut back
            # below the snapshot (a DeltaNet model can only start over), read a different conversation Q and save it. Before the
            # fix the old snapshot stayed, was saved with Q, and a later cut back to a position past it restored P1's recurrent
            # state next to Q's attention rows: silently wrong output.
            Q = ids(50, 5)
            stale = os.path.join(d, "stale.state")
            r = run(["--pack", pack, "--load-state", sf, "--truncate-to", "20", "--prompt-ids", j(Q), "--max-new", "1", "--save-state", stale], env)
            check(f"{tag}: a conversation read after starting over is saved without the old conversation's snapshot", r.returncode == 0, r.stderr[-300:])
            r = run(["--pack", pack, "--load-state", stale, "--truncate-to", "45", "--prompt-ids", j(Q[-1:]), "--max-new", "1"], env)
            kept = next((int(ln.split()[2]) for ln in r.stderr.splitlines() if ln.startswith("truncated to")), None)
            check(f"{tag}: ...it has no snapshot, so cutting it back goes to 0 (not into the old conversation's snapshot)",
                  r.returncode == 0 and "snapshot at" not in r.stderr and kept == 0, (kept, r.stderr[-300:]))
        # refusals
        raw = open(sf, "rb").read()
        for name, data in (("a damaged byte", raw[:len(raw) // 2] + bytes([raw[len(raw) // 2] ^ 0xFF]) + raw[len(raw) // 2 + 1:]),
                           ("a truncated file", raw[:-100]), ("garbage", b"not a state file at all" * 50)):
            bad = os.path.join(d, "bad.state")
            open(bad, "wb").write(data)
            r = run(["--pack", pack, "--load-state", bad, "--prompt-ids", j(P2), "--max-new", "1"], env)
            check(f"{tag}: {name} is refused", r.returncode != 0 and "error" in r.stderr)
        # the same model shape with different weights (for example the same model quantized another way) must be refused too
        d2 = os.path.join(d, "other_weights")
        os.makedirs(d2)
        if arch == "qwen35":
            qwen35_ref.build(d2, np.random.default_rng(77))
        else:
            selftest.CFG.clear()
            selftest.CFG.update(CFG)
            selftest.build(d2, np.random.default_rng(77))
        pack2 = os.path.join(d2, "m.moe")
        subprocess.run([sys.executable, os.path.join(HERE, "convert.py"), "--model", d2, "--out", pack2, "--dense-fmt", dense], check=True, stdout=subprocess.DEVNULL)
        check(f"{tag}: the two packs have the same size (so only their content tells them apart)", os.path.getsize(pack) == os.path.getsize(pack2))
        r = run(["--pack", pack2, "--load-state", sf, "--prompt-ids", j(P2), "--max-new", "1"], env)
        check(f"{tag}: a state saved with another pack of the same shape and size is refused", r.returncode != 0 and "different" in r.stderr, r.stderr[-200:])
        other = "sse" if (simd or "") != "sse" else ""
        if other == "sse":
            r = run(["--pack", pack, "--load-state", sf, "--prompt-ids", j(P2), "--max-new", "1"], {"MOE_SIMD": "sse"})
            check(f"{tag}: a state saved with other kernels is refused", r.returncode != 0 and "different" in r.stderr)


def main():
    for arch in ("qwen3", "qwen35"):
        for dense in ("q8", "q4b"):
            print(f"== {arch}, dense {dense}")
            one(arch, dense, "")
    print("== SSE kernels")
    one("qwen35", "q4b", "sse")
    one("qwen3", "q8", "sse")
    print("STATE TEST PASSED" if not FAILS else "STATE TEST FAILED: " + "; ".join(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
