"""End-to-end test: tiny random Qwen3-MoE -> convert -> engine -> compare with ref_pack.py.

  python test_engine.py [path/to/moe-engine]

Checks that the engine matches the independent reference (judged over several random models, see
reference_check.py) and that cache sizes (incl. strict mode), thread counts, prefetch settings,
mirror copies, batch sizes and O_DIRECT or buffered reads all give bit-identical results.
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "trace"))
import qwen35_ref  # noqa: E402  (Qwen3.5/3.6 tiny-model builder + independent HF-layout reference)
import selftest  # noqa: E402  (tiny-model builder)

import ref_pack  # noqa: E402
import reference_check  # noqa: E402

ENGINE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "target", "release", "moe-engine")

CFG = dict(hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
           num_experts=16, num_experts_per_tok=4, moe_intermediate_size=64, rms_norm_eps=1e-6,
           rope_theta=10000.0, vocab_size=512, norm_topk_prob=True, tie_word_embeddings=False, model_type="qwen3_moe")

# Cache size, prefetching, read mode, I/O threads, pack copies and compute threads
# must not change a single bit of output.
RUNS = [
    ("big cache, 4 threads", ["--cache-gb", "1", "--threads", "4"]),
    ("1 compute thread", ["--cache-gb", "1", "--threads", "1"]),
    ("strict: no cache", ["--cache-gb", "0", "--threads", "3"]),
    ("tiny cache, 1 io thread", ["--cache-gb", "0.0004", "--io-threads", "1", "--threads", "4"]),
    ("no prefetch", ["--prefetch-width", "0", "--threads", "2"]),
    ("lookahead 3, buffered reads", ["--lookahead", "3", "--buffered", "--threads", "4"]),
    ("reads spread over a mirror copy", ["--mirror", "{mirror}", "--threads", "4"]),
    ("prompt token by token", ["--prefill-batch", "1", "--threads", "4"]),
    ("prompt in batches of 4", ["--prefill-batch", "4", "--threads", "2"]),
    ("lookahead 1, wide guesses", ["--lookahead", "1", "--prefetch-width", "12", "--threads", "4"]),
    ("second prediction (--refine), tiny cache", ["--refine", "--cache-gb", "0.0004", "--threads", "4"]),
    ("second prediction, token by token, 1 io thread", ["--refine", "--prefill-batch", "1", "--io-threads", "1", "--threads", "3"]),
    ("RAM cap and short context", ["--ram-gb", "0.5", "--max-context", "256", "--threads", "4"]),
]


def engine(pack, prompt, d, extra):
    lg, ids = os.path.join(d, "lg.bin"), os.path.join(d, "ids.txt")
    r = subprocess.run([ENGINE, "--pack", pack, "--prompt-ids", prompt, "--max-new", "12",
                        "--dump-logits", lg, "--out-ids", ids, *extra], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit(f"engine failed: {extra}")
    stats = [ln for ln in r.stderr.splitlines() if ln.startswith(("expert blocks", "SSD:"))]
    return np.fromfile(lg, np.float32).reshape(-1, CFG["vocab_size"]), open(ids).read(), stats


def main():
    ok = True
    for fmt, dense in (("q4b", "q8"), ("q4", "q8"), ("q4b", "q4b")):
        print(f"===== Qwen3-MoE: experts {fmt}, attention/output head {dense}")
        ok &= run_format(fmt, dense)
    for fmt, dense in (("q4b", "q8"), ("q4b", "q4b")):
        print(f"===== Qwen3.5/3.6-MoE (DeltaNet + gated attention + shared expert): experts {fmt}, dense {dense}")
        ok &= run_format(fmt, dense, arch="qwen35")
    ok &= check_references()
    print("ENGINE TEST PASSED" if ok else "ENGINE TEST FAILED")
    sys.exit(0 if ok else 1)


def check_references():
    """The pack reference (with the engine's rounding switched off) must compute the same as
    the independent reference that reads the Hugging Face checkpoint directly. A calm random
    model (small weights) keeps float32-vs-float64 differences from being amplified."""
    print("===== independent check: pack reference vs Hugging Face-layout reference (Qwen3.5/3.6)")
    with tempfile.TemporaryDirectory() as d:
        qwen35_ref.build(d, np.random.default_rng(1), scale=0.05)
        pack = os.path.join(d, "tiny.moe")
        subprocess.run([sys.executable, os.path.join(HERE, "convert.py"), "--model", d, "--out", pack],
                       check=True, stdout=subprocess.DEVNULL)
        ref_pack.ROUND = False
        try:
            a, b = ref_pack.Ref(pack), qwen35_ref.HFRef(d, dense_fmt="q8", expert_fmt="q4b")
            ids = np.random.default_rng(5).integers(0, qwen35_ref.TEXT["vocab_size"], 12)
            err = max(float(np.abs(x - y).max() / np.abs(y).max())
                      for x, y in ((a.forward(int(t)), b.forward(int(t))) for t in ids))
        finally:
            ref_pack.ROUND = True
        good = err < 1e-4
        print(f"   {'OK ' if good else 'FAIL'} 12 steps, max difference {err:.1e} (float32 vs float64 rounding only)")
        return good


def run_format(fmt, dense, arch="qwen3"):
    ok = True
    with tempfile.TemporaryDirectory() as d:
        if arch == "qwen35":
            qwen35_ref.build(d, np.random.default_rng(11))
        else:
            selftest.CFG.clear()
            selftest.CFG.update(CFG)
            selftest.build(d, np.random.default_rng(11))
        pack = os.path.join(d, "tiny.moe")
        subprocess.run([sys.executable, os.path.join(HERE, "convert.py"), "--model", d, "--out", pack,
                        "--expert-fmt", fmt, "--dense-fmt", dense], check=True, stdout=subprocess.DEVNULL)
        mirror = os.path.join(d, "tiny_copy.moe")
        shutil.copyfile(pack, mirror)
        prompt = ",".join(str(x) for x in np.random.default_rng(5).integers(0, 512, 9))

        print("1) engine vs independent reference, judged over several random models (see reference_check.py)")
        seeds = int(os.environ.get("TEST_SEEDS", 8 if arch == "qwen35" else 4))
        (good, msg), _ = reference_check.check(ENGINE, arch, fmt, dense, seeds)
        ok &= good
        print(f"   {'OK ' if good else 'FAIL'} {msg}")
        print("   (a tiny random model is chaotic: one int8 rounding flip changes later steps, so the check is on the median)")

        print("2) cache / prefetch / I/O / thread settings must give bit-identical results")
        base = None
        for name, extra in RUNS:
            eng, ids, stats = engine(pack, prompt, d, [a.replace("{mirror}", mirror) for a in extra])
            if base is None:
                base = (eng, ids)
            same = eng.shape == base[0].shape and np.array_equal(eng, base[0]) and ids == base[1]
            ok &= same
            print(f"   {'OK ' if same else 'FAIL'} {name:<30} " + " | ".join(s.split("|")[1].strip() if "|" in s else s for s in stats[:1]))
            for s in stats[1:]:
                print("        " + s)
    return ok


if __name__ == "__main__":
    main()
