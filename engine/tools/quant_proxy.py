"""Does an activation-aware quantizer cut the OUTPUT error of real layers on activations it has not seen?

  python3 quant_proxy.py --model ~/models/Qwen3.6-35B-A3B --acts ../../calib/acts --layers 0,3,10,20 [--fit 0,1,2,3,4,5] [--val 6,7]

For a few real tensors of Qwen3.6 (DeltaNet in/out projections, attention q/k/v/o) it quantizes the original weights W with four rules
(absmax, search, weighted, gptq; see packfmt.py), then measures ||(W - What) x|| / ||W x|| over activations x recorded by the engine
(`--dump-acts`): on the calibration sequences the statistics were fitted on, and on held-out sequences, which is the number that counts.
This takes minutes and decides whether a full conversion and perplexity run are worth hours.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "trace"))
from st_reader import SafeTensors  # noqa: E402

import packfmt as pf  # noqa: E402


def load_acts(acts, seqs, layer, kind):
    arrs = [np.fromfile(os.path.join(acts, f"seq{s}", f"L{layer}.{kind}.f32"), np.float32) for s in seqs]
    x = np.concatenate(arrs)
    return x


def deq(q, d):
    rows, cols = q.shape
    return (q.reshape(rows, cols // 32, 32).astype(np.float32) * d[..., None]).reshape(rows, cols)


def out_err(W, What, X):
    """relative error of W x over the rows of X, in chunks (X is [n, cols])"""
    E = (W - What).astype(np.float32)
    num = den = 0.0
    for i in range(0, len(X), 512):
        xb = X[i:i + 512]
        num += float(np.sum((xb @ E.T) ** 2, dtype=np.float64))
        den += float(np.sum((xb @ W.T.astype(np.float32)) ** 2, dtype=np.float64))
    return (num / den) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--acts", required=True)
    ap.add_argument("--layers", default="0,3,10,20")
    ap.add_argument("--fit", default="0,1,2,3,4,5")
    ap.add_argument("--val", default="6,7")
    ap.add_argument("--methods", default="absmax,search,weighted,gptq")
    a = ap.parse_args()
    fit, val = [int(x) for x in a.fit.split(",")], [int(x) for x in a.val.split(",")]
    cfg = json.load(open(os.path.join(a.model, "config.json")))
    t = cfg.get("text_config", cfg)
    types = t.get("layer_types") or ["full_attention" if (i + 1) % t.get("full_attention_interval", 4) == 0 else "linear_attention"
                                     for i in range(t["num_hidden_layers"])]
    st = SafeTensors(a.model)
    P = "model.language_model." if any(k.startswith("model.language_model.") for k in st.meta) else "model."
    H_ = t["hidden_size"]
    methods = a.methods.split(",")
    print(f"{'tensor':<26}{'method':<10}{'fit err':>9}{'held-out err':>14}{'vs search':>11}{'vs absmax':>11}{'seconds':>9}", flush=True)
    summary = {m: [] for m in methods}
    for l in [int(x) for x in a.layers.split(",")]:
        if types[l] == "linear_attention":
            tensors = [("lqkv", f"{P}layers.{l}.linear_attn.in_proj_qkv.weight", "xn"), ("lz", f"{P}layers.{l}.linear_attn.in_proj_z.weight", "xn"),
                       ("lout", f"{P}layers.{l}.linear_attn.out_proj.weight", "o")]
        else:
            tensors = [("wq", f"{P}layers.{l}.self_attn.q_proj.weight", "xn"), ("wk", f"{P}layers.{l}.self_attn.k_proj.weight", "xn"),
                       ("wv", f"{P}layers.{l}.self_attn.v_proj.weight", "xn"), ("wo", f"{P}layers.{l}.self_attn.o_proj.weight", "o")]
        stats_cache = {}
        for short, name, kind in tensors:
            W = st.get(name).astype(np.float32)
            cols = W.shape[1]
            if kind not in stats_cache:
                Xf = load_acts(a.acts, fit, l, kind).reshape(-1, cols)
                Xv = load_acts(a.acts, val, l, kind).reshape(-1, cols)
                Hf = (Xf.T.astype(np.float64) @ Xf.astype(np.float64)) / len(Xf)
                stats_cache[kind] = (Xf, Xv, Hf)
            Xf, Xv, Hf = stats_cache[kind]
            res = {}
            for m in methods:
                t0 = time.time()
                if m == "absmax":
                    q, d = pf.quant_q4(W, True, "absmax")
                elif m == "search":
                    q, d = pf.quant_q4(W, True, "search")
                elif m == "weighted":
                    q, d = pf.quant_q4(W, True, "weighted", importance=np.diag(Hf))
                else:
                    q, d = pf.quant_q4_gptq(W, Hf, True)
                Wq = deq(q, d)
                res[m] = (out_err(W, Wq, Xf), out_err(W, Wq, Xv), time.time() - t0)
            for m in methods:
                ef, ev, sec = res[m]
                vs_s = f"{(ev / res['search'][1] - 1) * 100:+.1f}%" if "search" in res else ""
                vs_a = f"{(ev / res['absmax'][1] - 1) * 100:+.1f}%" if "absmax" in res else ""
                print(f"L{l}.{short:<23}{m:<10}{ef:>9.4f}{ev:>14.4f}{vs_s:>11}{vs_a:>11}{sec:>9.0f}", flush=True)
                summary[m].append(ev / res["search"][1] if "search" in res else ev)
    if "search" in methods:
        print("\nheld-out output error relative to the current 'search' rule (mean over tensors; below 1.00 is better):")
        for m in methods:
            print(f"  {m:<9}{np.mean(summary[m]):.3f}")


if __name__ == "__main__":
    main()
