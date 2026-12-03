"""Compare the engine's AVX2 kernels with its SSE kernels on tiny random models.

  python compare_simd.py [path/to/moe-engine]

The N5105 (the target machine) has no AVX2, so it always runs the SSE kernels. A
development machine usually has AVX2. This script runs the same pack under both paths
(MOE_SIMD=sse forces SSE) and reports how far apart the logits are at every step:
step 0 must agree to float32 rounding (a real kernel bug would show up there); later
steps may drift apart, because a tiny difference can flip an int8 rounding and then
carries forward.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "trace"))
import qwen35_ref  # noqa: E402
import selftest  # noqa: E402

ENGINE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "target", "release", "moe-engine")
CFG = dict(hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
           num_experts=16, num_experts_per_tok=4, moe_intermediate_size=64, rms_norm_eps=1e-6,
           rope_theta=10000.0, vocab_size=512, norm_topk_prob=True, tie_word_embeddings=False, model_type="qwen3_moe")


def run(pack, prompt, d, simd):
    lg = os.path.join(d, f"lg_{simd or 'default'}.bin")
    env = dict(os.environ)
    env.pop("MOE_SIMD", None)
    if simd:
        env["MOE_SIMD"] = simd
    r = subprocess.run([ENGINE, "--pack", pack, "--prompt-ids", prompt, "--max-new", "12", "--dump-logits", lg,
                        "--threads", "2"], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise SystemExit(r.stderr)
    kernel = [ln for ln in r.stderr.splitlines() if "kernels:" in ln][0].split("kernels:")[1].split("|")[0].strip()
    return np.fromfile(lg, np.float32).reshape(-1, CFG["vocab_size"]), kernel


def main():
    worst0 = 0.0
    for arch in ("qwen3", "qwen35"):
        for fmt, dense in (("q4b", "q8"), ("q4b", "q4b")):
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
                prompt = ",".join(str(x) for x in np.random.default_rng(5).integers(0, 512, 9))
                a, ka = run(pack, prompt, d, "")
                b, kb = run(pack, prompt, d, "sse")
                err = np.abs(a - b).max(1) / np.abs(b).max(1)
                steps = " ".join(f"{e:.0e}" for e in err[:12])
                print(f"{arch} experts {fmt} dense {dense}: {ka} vs {kb}\n   relative difference per step: {steps}")
                worst0 = max(worst0, float(err[0]))
    ok = worst0 < 1e-4
    print(f"step-0 worst difference {worst0:.1e}: " + ("OK" if ok else "FAIL (kernels disagree at the first step)"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
