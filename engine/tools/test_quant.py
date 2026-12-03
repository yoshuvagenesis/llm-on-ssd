"""Tests for the 4-bit scale rules in packfmt.quant_q4.

  python test_quant.py        # must end with QUANT TEST PASSED

Checks that
  1. "absmax" is byte-for-byte the original rule (so old packs can be reproduced),
  2. "search" never has a larger squared error than "absmax" in any single block, for several
     kinds of data, in both stored formats (q4 with f32 scales, q4b with bf16 scales),
  3. the output is valid for the pack format: values in -8..7, bf16-representable scales for
     q4b, zero blocks stay zero, and encode -> decode gives back what the quantizer chose,
  4. "search" lowers the total error on ordinary data (it is worth having).
"""
import numpy as np

import packfmt as pf

QK = 32


def original_absmax(w, bf16_scales=False):
    """The quantizer exactly as it was before the search option was added."""
    rows, cols = w.shape
    b = w.reshape(rows, cols // QK, QK).astype(np.float32)
    idx = np.abs(b).argmax(-1)
    mx = np.take_along_axis(b, idx[..., None], -1)[..., 0]
    d = (mx / -8.0).astype(np.float32)
    if bf16_scales:
        d = pf.bf16_to_f32(pf.to_bf16_bits(d))
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1), 0.0).astype(np.float32)
    q = np.clip(np.rint(b * inv[..., None]), -8, 7).astype(np.int8)
    return q.reshape(rows, cols), d


def block_err(w, q, d):
    rows, cols = w.shape
    b = w.reshape(rows, cols // QK, QK).astype(np.float64)
    deq = q.reshape(rows, cols // QK, QK).astype(np.float64) * d[..., None].astype(np.float64)
    return ((b - deq) ** 2).sum(-1)


def datasets():
    rng = np.random.default_rng(7)
    shape = (96, 256)
    out = {
        "gaussian": rng.standard_normal(shape),
        "laplace": rng.laplace(size=shape),
        "student-t": rng.standard_t(3, size=shape),
        "tiny values": rng.standard_normal(shape) * 1e-6,
        "large values": rng.standard_normal(shape) * 1e3,
        "one-sided": np.abs(rng.standard_normal(shape)),
        "constant blocks": np.full(shape, 0.37),
    }
    z = rng.standard_normal(shape)
    z[:10] = 0.0  # whole zero blocks
    z[10, :QK] = 0.0
    out["with zero blocks"] = z
    spike = rng.standard_normal(shape) * 0.01
    spike[:, ::QK] = 5.0  # one outlier per block
    out["outliers"] = spike
    return {k: v.astype(np.float32) for k, v in out.items()}


def test_activation_aware(check):
    """The weighted search and GPTQ: valid output, never worse where promised, and better on real-looking (correlated,
    uneven) inputs, measured on inputs not used for fitting."""
    rng = np.random.default_rng(11)
    cols, rows, n = 256, 96, 3000
    A = rng.standard_normal((cols, cols)) * 0.3 + np.eye(cols)
    chan = np.exp(rng.standard_normal(cols) * 0.8)
    X = (rng.standard_normal((n, cols)) @ A) * chan
    Xv = (rng.standard_normal((n, cols)) @ A) * chan
    W = (rng.standard_normal((rows, cols)) * 0.02).astype(np.float32)
    H = X.T @ X / n
    deqf = lambda q, d: (q.reshape(rows, cols // QK, QK).astype(np.float64) * d[..., None].astype(np.float64)).reshape(rows, cols)
    oerr = lambda Wq, Xe: np.linalg.norm((W - Wq) @ Xe.T) / np.linalg.norm(W @ Xe.T)
    qa, da = pf.quant_q4(W, True, "absmax")
    qw, dw = pf.quant_q4(W, True, "weighted", importance=np.diag(H))
    qg, dg = pf.quant_q4_gptq(W, H, True)
    # weighted: never worse than absmax in the weighted error, per block
    h = np.diag(H) / np.diag(H).mean()
    werr = lambda q, d: (((W.reshape(rows, -1, QK) - deqf(q, d).reshape(rows, -1, QK)) ** 2) * h.reshape(-1, QK)[None]).sum(-1)
    check("weighted search is never worse than absmax in its own (weighted) error",
          (werr(qw, dw) <= werr(qa, da) * (1 + 1e-4) + 1e-12).all())
    for name, q, d in (("weighted", qw, dw), ("gptq", qg, dg)):
        valid = q.dtype == np.int8 and q.min() >= -8 and q.max() <= 7 and np.array_equal(d, pf.bf16_to_f32(pf.to_bf16_bits(d)))
        check(f"{name}: valid values and bf16 scales", valid)
    e_s = oerr(deqf(*pf.quant_q4(W, True, "search")), Xv)
    e_w, e_g = oerr(deqf(qw, dw), Xv), oerr(deqf(qg, dg), Xv)
    check(f"weighted search lowers the held-out output error ({e_w:.4f} vs search {e_s:.4f})", e_w < e_s)
    check(f"gptq lowers it further ({e_g:.4f})", e_g < e_w)
    # dead input channels (never active) must not break GPTQ
    H2 = H.copy(); H2[7, :] = 0; H2[:, 7] = 0
    q2, d2 = pf.quant_q4_gptq(W, H2, True)
    check("gptq copes with an input channel that is always zero", np.isfinite(d2).all())
    # ...and does not throw its weights away: a channel silent on the calibration text may be active on other text
    col = deqf(q2, d2)[:, 7]
    rel = np.linalg.norm(W[:, 7] - col) / np.linalg.norm(W[:, 7])
    check(f"...the dead channel keeps its weights, rounded (relative error {rel:.3f}, not 1.0 as when zeroed)", (q2[:, 7] != 0).any() and rel < 0.35)
    # a silent channel gets a small, non-zero importance in the weighted search too (importance 0 lets its big weights be clipped for free);
    # the weight is deliberately small, so this only has to be never worse than 0
    Wb = W.copy(); Wb[:, 7] = 0.5  # a weight far larger than the block's others
    dd = np.diag(H).copy(); dd[7] = 0
    qd, dgd = pf.quant_q4(Wb, True, "weighted", importance=np.where(dd == 0, pf.dead_channel_weight(dd), dd))
    qz, dgz = pf.quant_q4(Wb, True, "weighted", importance=dd)
    err = lambda q, d: np.abs(Wb[:, 7] - deqf(q, d)[:, 7]).max()
    check(f"weighted: a silent channel's large weight is reproduced no worse with a small importance than with none ({err(qd, dgd):.3f} vs {err(qz, dgz):.3f})",
          err(qd, dgd) <= err(qz, dgz) + 1e-9)
    # encode / decode with statistics round trip
    old = pf.Q4_METHOD
    pf.Q4_METHOD = "gptq"
    try:
        blob = pf.encode("q4b", W, stats={"diag": np.diag(H), "H": H})
        want = deqf(*pf.quant_q4_gptq(W, H, True)).astype(np.float32)
        check("encode/decode round trip with gptq statistics", np.array_equal(pf.decode("q4b", blob, rows, cols), want))
        check("a tensor without statistics falls back to the search rule",
              pf.encode("q4b", W) == (lambda m: (pf.__setattr__("Q4_METHOD", "search"), pf.encode("q4b", W))[1])(None))
    finally:
        pf.Q4_METHOD = old


def main():
    fails = []

    def check(name, ok, detail=""):
        print(f"   {'OK ' if ok else 'FAIL'} {name}" + (f": {detail}" if not ok and detail else ""))
        if not ok:
            fails.append(name)

    for bf16 in (False, True):
        fmt = "q4b" if bf16 else "q4"
        print(f"== {fmt} ({'bf16' if bf16 else 'f32'} scales)")
        total_gain = []
        for name, w in datasets().items():
            qo, do = original_absmax(w, bf16)
            qa, da = pf.quant_q4(w, bf16, method="absmax")
            check(f"{name}: absmax equals the original rule", np.array_equal(qo, qa) and np.array_equal(do, da))
            qs, ds = pf.quant_q4(w, bf16, method="search")
            ea, es = block_err(w, qa, da), block_err(w, qs, ds)
            worse = es > ea * (1 + 1e-5) + 1e-30
            check(f"{name}: search is never worse in any block", not worse.any(),
                  f"{int(worse.sum())} blocks worse, max ratio {float((es / np.maximum(ea, 1e-30))[worse].max()):.4f}" if worse.any() else "")
            valid = qs.dtype == np.int8 and qs.min() >= -8 and qs.max() <= 7 and ds.dtype == np.float32 and np.isfinite(ds).all()
            if bf16:
                valid = valid and np.array_equal(ds, pf.bf16_to_f32(pf.to_bf16_bits(ds)))
            check(f"{name}: valid values and scales", valid)
            zero = (np.abs(w.reshape(*ds.shape, QK)).max(-1) == 0)
            check(f"{name}: zero blocks stay zero", (qs.reshape(*ds.shape, QK)[zero] == 0).all() and (ds[zero] == 0).all())
            blob = pf.encode(fmt, w)
            deq = pf.decode(fmt, blob, *w.shape)
            want = (qs.reshape(*ds.shape, QK).astype(np.float32) * ds[..., None]).reshape(w.shape)
            check(f"{name}: encode/decode round trip", np.array_equal(deq, want))
            if name in ("gaussian", "laplace", "student-t"):
                total_gain.append(1 - np.sqrt(es.sum() / ea.sum()))
        gain = float(np.mean(total_gain))
        check(f"search lowers the error on ordinary data ({gain * 100:.1f}%)", gain > 0.02)
    print("== activation-aware rules")
    test_activation_aware(check)
    print("QUANT TEST PASSED" if not fails else "QUANT TEST FAILED: " + ", ".join(fails))
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
