"""How closely does the engine follow the independent reference, over many random tiny models?

  python sweep_reference.py [--seeds 8] [--quant search,absmax] [--arch qwen35] [--dense q8] [--scale 0.15] [path/to/moe-engine]

Prints, per quantizer setting and per random model, the worst relative logit error and how many steps
agree to float rounding before the first int8 rounding flip. This is the data behind the pass rules in
reference_check.py (use it to re-tune them, or to compare AVX2 with MOE_SIMD=sse). See that file for why
a single model's result says little.
"""
import argparse
import os

import numpy as np

import reference_check as rc

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", nargs="?", default=os.path.join(HERE, "..", "target", "release", "moe-engine"))
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--quant", default="search,absmax")
    ap.add_argument("--arch", default="qwen35", choices=["qwen3", "qwen35"])
    ap.add_argument("--dense", default="q8", choices=["q8", "q4b"])
    ap.add_argument("--scale", type=float, default=0.15, help="weight scale of the random model; smaller = calmer")
    a = ap.parse_args()
    print(f"engine kernels: {os.environ.get('MOE_SIMD') or 'default (AVX2 if the CPU has it)'} | {a.arch}, dense {a.dense}, weight scale {a.scale}")
    for quant in a.quant.split(","):
        res = [rc.run_seed(a.engine, a.arch, "q4b", a.dense, 11 + s, a.scale, quant=quant) for s in range(a.seeds)]
        worst = [float(e.max()) for e, _ in res]
        pre = [rc.prefix(e) for e, _ in res]
        print(f"quant {quant:<7} worst error per seed: " + " ".join(f"{w:.0e}" for w in worst))
        print(f"{'':<13} steps exact (<1e-5) before the first flip: " + " ".join(map(str, pre)) + f" | median {np.median(pre):.0f}")
        ok, msg = rc.judge(a.arch, res)
        print(f"{'':<13} reference_check verdict: {'pass' if ok else 'FAIL'} | {msg}")


if __name__ == "__main__":
    main()
