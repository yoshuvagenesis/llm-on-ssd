"""Tests for converting with activation-aware rules and for reusing experts (tiny models, a few seconds each).

  python test_convert_calib.py        # must end with CONVERT CALIB TEST PASSED

Checks that
  1. --reuse-experts gives exactly the bytes of a normal conversion (same settings),
  2. --quant weighted / gptq with --calib write a valid pack that the engine runs, change only the attention/DeltaNet
     projections (everything else, the experts included, is byte-identical to a --quant search pack), and do change those,
  3. the engine's activation dump (--dump-acts) leaves the logits exactly as they were.
"""
import filecmp
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "trace"))
import qwen35_ref  # noqa: E402

ENGINE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "target", "release", "moe-engine")


def convert(model, out, *args):
    subprocess.run([sys.executable, os.path.join(HERE, "convert.py"), "--model", model, "--out", out, *args], check=True, stdout=subprocess.DEVNULL)


def header(path):
    b = open(path, "rb").read()
    n, ds = struct.unpack("<QQ", b[8:24])
    lines = b[24:24 + n].decode().splitlines()
    t = {l.split()[1]: (int(l.split()[5]), int(l.split()[6])) for l in lines if l.startswith("t ")}
    return b, ds, t, lines


def main():
    bad = []

    def check(name, ok):
        print(f"   {'OK ' if ok else 'FAIL'} {name}")
        if not ok:
            bad.append(name)

    with tempfile.TemporaryDirectory() as d:
        qwen35_ref.build(d, np.random.default_rng(3))
        base = os.path.join(d, "search.moe")
        convert(d, base, "--dense-fmt", "q4b")
        # calibration activations: three short sequences, each from a fresh engine process
        for i in range(3):
            ids = ",".join(str(x) for x in np.random.default_rng(40 + i).integers(0, 512, 48))
            lg_a, lg_b = os.path.join(d, f"a{i}.bin"), os.path.join(d, f"b{i}.bin")
            subprocess.run([ENGINE, "--pack", base, "--prompt-ids", ids, "--max-new", "1", "--dump-logits", lg_a, "--threads", "2"], check=True, capture_output=True)
            subprocess.run([ENGINE, "--pack", base, "--prompt-ids", ids, "--max-new", "1", "--dump-logits", lg_b, "--threads", "2",
                            "--dump-acts", os.path.join(d, "calib", f"seq{i}")], check=True, capture_output=True)
            check(f"--dump-acts does not change the logits (sequence {i})", open(lg_a, "rb").read() == open(lg_b, "rb").read())
        calib = os.path.join(d, "calib")
        check("dump files have the expected size", os.path.getsize(os.path.join(calib, "seq0", "L0.xn.f32")) == 48 * 128 * 4)

        whole = os.path.join(d, "g.moe")
        reuse = os.path.join(d, "g_reuse.moe")
        convert(d, whole, "--dense-fmt", "q4b", "--quant", "gptq", "--calib", calib, "--jobs", "2")
        convert(d, reuse, "--dense-fmt", "q4b", "--quant", "gptq", "--calib", calib, "--jobs", "2", "--reuse-experts", base)
        check("--reuse-experts writes the same bytes as quantizing the experts again", filecmp.cmp(whole, reuse, shallow=False))

        for method in ("weighted", "gptq"):
            p = os.path.join(d, f"{method}.moe")
            convert(d, p, "--dense-fmt", "q4b", "--quant", method, "--calib", calib, "--jobs", "2")
            b0, ds0, t0, h0 = header(base)
            b1, ds1, t1, h1 = header(p)
            changed, same_others = [], True
            for name, (off, n) in t0.items():
                a = b0[ds0 + off:ds0 + off + n]
                b = b1[ds1 + t1[name][0]:ds1 + t1[name][0] + n]
                is_target = any(name.endswith("." + k) for k in ("lqkv", "lz", "wq", "wk", "wv", "lout", "wo"))
                if is_target and a != b:
                    changed.append(name)
                if not is_target and a != b:
                    same_others = False
            e_same = all(b0[ds0 + o:ds0 + o + n] == b1[ds1 + o:ds1 + o + n] for ln0, ln1 in zip(h0, h1)
                         if ln0.startswith("e ") for o, n in [(int(ln0.split()[3]), int(ln0.split()[4]))])
            check(f"{method}: changes the projections ({len(changed)} tensors) and nothing else", len(changed) >= 8 and same_others and e_same)
            r = subprocess.run([ENGINE, "--pack", p, "--prompt-ids", "1,2,3,4,5,6,7,8", "--max-new", "6", "--threads", "2", "--quiet"], capture_output=True)
            check(f"{method}: the engine runs the pack", r.returncode == 0)
    print("CONVERT CALIB TEST PASSED" if not bad else "CONVERT CALIB TEST FAILED: " + "; ".join(bad))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
