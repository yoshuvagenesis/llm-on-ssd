"""Is one pack really better than another? Paired comparison from per-token log-likelihoods.

  python3 compare_ppl.py A.nll B.nll [--block 64] [--boot 2000]

A.nll and B.nll are written by `moe-engine --perplexity text --nll-out FILE` for the SAME text and tokens. For every token the
difference in negative log-likelihood (A minus B) is taken; the mean difference is a log-perplexity ratio (positive: B is better).
A block bootstrap (neighbouring tokens are not independent, so whole blocks are resampled) gives a 95% confidence interval.
Two perplexities that differ by 0.02 can be noise; this says whether they are.
"""
import argparse

import numpy as np


def load(path):
    return np.fromfile(path, np.float32).astype(np.float64)


def paired(a, b, block=64, boot=2000, seed=0):
    n = min(len(a), len(b))
    d = a[:n] - b[:n]
    nb = n // block
    blocks = d[:nb * block].reshape(nb, block).mean(1)
    rng = np.random.default_rng(seed)
    means = np.array([blocks[rng.integers(0, nb, nb)].mean() for _ in range(boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--boot", type=int, default=2000)
    x = ap.parse_args()
    A, B = load(x.a), load(x.b)
    m, lo, hi, n = paired(A, B, x.block, x.boot)
    ppl = lambda v: float(np.exp(v.mean()))
    print(f"A perplexity {ppl(A):.4f}   B perplexity {ppl(B):.4f}   over {n} tokens")
    print(f"B vs A: perplexity {100 * (np.exp(-m) - 1):+.2f}% (95% interval {100 * (np.exp(-hi) - 1):+.2f}% to {100 * (np.exp(-lo) - 1):+.2f}%)"
          f"  ->  {'B is better' if lo > 0 else 'A is better' if hi < 0 else 'no clear difference'}")


if __name__ == "__main__":
    main()
