"""Compare the 4-bit scale rules of packfmt.quant_q4 ("absmax" and "search") on a matrix.

  python bench_quant.py                                   # synthetic matrices (several shapes of tail)
  python bench_quant.py --safetensors f.safetensors --tensor NAME [--expert 0]   # a real tensor

Prints the weight error (RMSE of decode(encode(w)) against w, in the stored q4b format) for
each method, how much of the error the search removes, how many blocks changed, and the time
per matrix with a projection for a whole model conversion.
"""
import argparse
import json
import os
import struct
import time

import numpy as np

import packfmt as pf


def synthetic():
    rng = np.random.default_rng(0)
    shape = (768, 2048)  # one expert's gate/up matrix in Qwen3-30B-A3B
    return {
        "gaussian": rng.standard_normal(shape),
        "laplace (heavier tails)": rng.laplace(size=shape),
        "student-t, 4 dof (heavy tails)": rng.standard_t(4, size=shape),
    }


def _open_range(path):
    """Return read(start, length) for a local file or an http(s) URL (byte-range requests,
    so only the requested bytes are downloaded)."""
    if path.startswith(("http://", "https://")):
        import urllib.request

        def read(start, length):
            req = urllib.request.Request(path, headers={"Range": f"bytes={start}-{start + length - 1}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()

        return read

    def read(start, length):
        with open(path, "rb") as f:
            f.seek(start)
            return f.read(length)

    return read


def read_safetensors_tensor(path, name, expert):
    """One tensor (or one expert's slice of a fused [E, rows, cols] tensor), read with
    byte ranges so the rest of the file is not loaded (path may be a local file or a URL)."""
    read = _open_range(path)
    (n,) = struct.unpack("<Q", read(0, 8))
    header = json.loads(read(8, n))
    info = header[name]
    s, e = info["data_offsets"]
    shape = info["shape"]
    dt = info["dtype"]
    item = {"BF16": 2, "F16": 2, "F32": 4}[dt]
    if len(shape) == 3 and expert is not None:
        per = shape[1] * shape[2] * item
        s += expert * per
        e = s + per
        shape = shape[1:]
    buf = read(8 + n + s, e - s)
    if dt == "BF16":
        a = (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif dt == "F16":
        a = np.frombuffer(buf, np.float16).astype(np.float32)
    else:
        a = np.frombuffer(buf, np.float32)
    return a.reshape(shape)


def rmse(w, fmt):
    rows, cols = w.shape
    out = pf.decode(fmt, pf.encode(fmt, w.astype(np.float32)), rows, cols)
    return float(np.sqrt(np.mean((out - w) ** 2)))


def run(name, w, fmt):
    w = np.asarray(w, dtype=np.float32)
    res = {}
    for method in ("absmax", "search"):
        pf.Q4_METHOD = method
        t0 = time.time()
        pf.encode(fmt, w)  # time one encode
        res[method] = (rmse(w, fmt), time.time() - t0)
    pf.Q4_METHOD = "absmax"
    qa, _ = pf.quant_q4(w, bf16_scales=(fmt == "q4b"), method="absmax")
    qs, _ = pf.quant_q4(w, bf16_scales=(fmt == "q4b"), method="search")
    changed = float((qa != qs).any(-1).mean() if qa.ndim == 2 else 0)
    ea, es = res["absmax"][0], res["search"][0]
    print(f"{name:<34} {w.shape}  rmse absmax {ea:.5f}  search {es:.5f}  "
          f"({(1 - es / ea) * 100:.1f}% less error)  time {res['absmax'][1] * 1e3:.0f} -> {res['search'][1] * 1e3:.0f} ms")
    return res["absmax"][1], res["search"][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors")
    ap.add_argument("--tensor")
    ap.add_argument("--expert", type=int, default=None)
    ap.add_argument("--fmt", default="q4b", choices=["q4", "q4b"])
    a = ap.parse_args()
    if a.safetensors:
        w = read_safetensors_tensor(a.safetensors, a.tensor, a.expert)
        if w.ndim != 2:
            raise SystemExit("pick a 2-D tensor (or a fused one with --expert)")
        run(f"{os.path.basename(a.safetensors)}:{a.tensor}", w, a.fmt)
        return
    tt = []
    for name, w in synthetic().items():
        tt.append(run(name, w, a.fmt))
    ta, ts = np.mean([t[0] for t in tt]), np.mean([t[1] for t in tt])
    mats = 10240 * 3  # Qwen3.6-35B-A3B: 40 layers x 256 experts x 3 matrices (about 1 MB each)
    print(f"\nprojected for the experts of Qwen3.6-35B-A3B ({mats} matrices of this size): "
          f"absmax {ta * mats / 60:.0f} min, search {ts * mats / 60:.0f} min (one core)")


if __name__ == "__main__":
    main()
