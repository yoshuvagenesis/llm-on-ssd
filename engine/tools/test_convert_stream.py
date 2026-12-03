"""The low-memory converter (big tensors in slices of rows, experts one at a time) must write exactly the
same bytes as converting everything in one piece.

  python test_convert_stream.py        # must end with CONVERT STREAM TEST PASSED

Converts tiny random models twice, once normally and once with the slicing forced on (very small
CONVERT_STREAM_ELEMS and CONVERT_CHUNK_ROWS, so every matrix is cut into several slices and the
slice sizes do not divide the row counts), for both architectures, several formats and both scale rules.
"""
import filecmp
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "trace"))
import qwen35_ref  # noqa: E402
import selftest  # noqa: E402

CFG = dict(hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
           num_experts=16, num_experts_per_tok=4, moe_intermediate_size=64, rms_norm_eps=1e-6,
           rope_theta=10000.0, vocab_size=512, norm_topk_prob=True, tie_word_embeddings=False, model_type="qwen3_moe")


def convert(model, out, args, env_extra):
    env = dict(os.environ, **env_extra)
    subprocess.run([sys.executable, os.path.join(HERE, "convert.py"), "--model", model, "--out", out, *args],
                   check=True, stdout=subprocess.DEVNULL, env=env)


def main():
    bad = []
    for arch in ("qwen3", "qwen35"):
        with tempfile.TemporaryDirectory() as d:
            if arch == "qwen35":
                qwen35_ref.build(d, np.random.default_rng(3))
            else:
                selftest.CFG.clear()
                selftest.CFG.update(CFG)
                selftest.build(d, np.random.default_rng(3))
            for args in (["--dense-fmt", "q8"], ["--dense-fmt", "q4b"], ["--expert-fmt", "q4", "--dense-fmt", "q8"],
                         ["--dense-fmt", "q4b", "--quant", "absmax"], ["--dense-fmt", "q4b", "--q8", "head,shared"], ["--preset", "fast"]):
                whole, sliced = os.path.join(d, "whole.moe"), os.path.join(d, "sliced.moe")
                convert(d, whole, args, {"CONVERT_STREAM_ELEMS": str(1 << 60)})
                convert(d, sliced, args, {"CONVERT_STREAM_ELEMS": "1000", "CONVERT_CHUNK_ROWS": "37"})
                same = filecmp.cmp(whole, sliced, shallow=False)
                if "--q8" in args:  # the named groups are 8-bit, everything else dense is 4-bit
                    hdr = open(whole, "rb").read(200000).decode("latin1")
                    fm = {ln.split()[1]: ln.split()[2] for ln in hdr.splitlines() if ln.startswith("t ")}
                    want = {"lm_head": "q8", "L0.wq": "q4b" if arch == "qwen3" else None}
                    same &= fm["lm_head"] == "q8" and (arch == "qwen3" or fm.get("L0.sg") == "q8" and fm.get("L0.lqkv") == "q4b")
                    same &= fm.get("L0.wq", "q4b") == "q4b" or fm.get("L3.wq") == "q4b"
                print(f"   {'OK ' if same else 'FAIL'} {arch} {' '.join(args)}")
                if not same:
                    bad.append(f"{arch} {args}")
    print("CONVERT STREAM TEST PASSED" if not bad else "CONVERT STREAM TEST FAILED: " + "; ".join(bad))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
