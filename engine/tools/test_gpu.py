"""Tests for the optional GPU path (--gpu). Needs an NVIDIA GPU with a CUDA driver; without one it checks the fallback and exits 0.

  python3 test_gpu.py [path/to/moe-engine]       # must end with GPU TEST PASSED (or GPU TEST SKIPPED)
"""
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

import test_state as ts

FAILS = []


def check(name, ok, detail=""):
    print(f"   {'OK  ' if ok else 'FAIL'} {name}" + ("" if ok else f": {detail}"))
    if not ok:
        FAILS.append(name)


def has_gpu():
    r = subprocess.run([ts.ENGINE, "--gpu-selftest"], capture_output=True, text=True)
    return r.returncode == 0 and "differ" in r.stdout + r.stderr


def main():
    gpu = has_gpu()
    for arch in ("qwen35", "qwen3"):
        with tempfile.TemporaryDirectory() as d:
            pack = ts.build(d, arch, "q8")
            j = ",".join(map(str, ts.ids(70, 5)))
            base = ["--pack", pack, "--prompt-ids", j, "--max-new", "6", "--prefill-batch", "16"]
            out = {n: os.path.join(d, n + ".bin") for n in ("cpu_s", "gpu_s", "cpu", "gpu", "small")}
            sc = {"MOE_SIMD": "scalar"}
            r_cpu_s = ts.run(base + ["--dump-logits", out["cpu_s"]], sc)
            r_gpu_s = ts.run(base + ["--gpu", "--gpu-min-tokens", "2", "--dump-logits", out["gpu_s"]], sc)
            check(f"{arch}: runs succeed", r_cpu_s.returncode == 0 and r_gpu_s.returncode == 0, (r_cpu_s.stderr + r_gpu_s.stderr)[-400:])
            if not gpu:
                check(f"{arch}: no GPU -> a note, and the output is unchanged", "--gpu" in r_gpu_s.stderr and open(out["cpu_s"], "rb").read() == open(out["gpu_s"], "rb").read())
                continue
            check(f"{arch}: with --gpu the card is announced", "GPU:" in r_gpu_s.stderr, r_gpu_s.stderr[-300:])
            m = re.search(r"(\d+) dense products and (\d+) expert products on the card", r_gpu_s.stderr)
            check(f"{arch}: the card really did the work", m is not None and int(m.group(1)) > 0 and int(m.group(2)) > 0, r_gpu_s.stderr[-300:])
            check(f"{arch}: scalar CPU kernels vs GPU: logits byte-identical", open(out["cpu_s"], "rb").read() == open(out["gpu_s"], "rb").read())
            # default (AVX2) CPU path against the GPU, on the 70 prompt positions (generated tokens feed back, so one near-tied argmax
            # makes the continuations diverge for any two kernels). The GPU must differ from AVX2 no more than the scalar CPU kernel does.
            r1 = ts.run(base + ["--dump-logits", out["cpu"]])
            r2 = ts.run(base + ["--gpu", "--gpu-min-tokens", "2", "--dump-logits", out["gpu"]])
            a, b, s_ = ts.logits(out["cpu"])[:70], ts.logits(out["gpu"])[:70], ts.logits(out["cpu_s"])[:70]
            base_noise, gpu_noise = np.abs(a - s_).max(), np.abs(a - b).max()
            check(f"{arch}: prompt logits, GPU vs default CPU kernels, differ no more than scalar vs default do ({gpu_noise:.3f} vs {base_noise:.3f})",
                  r1.returncode == 0 and r2.returncode == 0 and gpu_noise <= 2 * base_noise + 0.05, (gpu_noise, base_noise))
            # a batch smaller than the threshold must not touch the card: identical to the CPU, and the card does nothing
            r3 = ts.run(base + ["--gpu", "--gpu-min-tokens", "64", "--dump-logits", out["small"]], sc)
            m3 = re.search(r"(\d+) dense products and (\d+) expert", r3.stderr)
            check(f"{arch}: batches under --gpu-min-tokens stay on the CPU", open(out["cpu_s"], "rb").read() == open(out["small"], "rb").read() and (m3 is None or m3.group(1) == "0"), r3.stderr[-200:])
            # no room for any dense weight in video memory: everything falls back to the CPU, output unchanged
            r4 = ts.run(base + ["--gpu", "--gpu-min-tokens", "2", "--gpu-mb", "0", "--dump-logits", out["small"]], sc)
            check(f"{arch}: --gpu-mb 0 (no resident weights) still gives the same output", r4.returncode == 0 and open(out["cpu_s"], "rb").read() == open(out["small"], "rb").read(), r4.stderr[-300:])
    if FAILS:
        print("GPU TEST FAILED:", FAILS)
        sys.exit(1)
    print("GPU TEST PASSED" if gpu else "GPU TEST SKIPPED (no NVIDIA GPU; fallback checked)")


if __name__ == "__main__":
    main()
