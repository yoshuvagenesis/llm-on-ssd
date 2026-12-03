"""The engine must not abort when the cache's "is this expert in RAM yet?" answer changes while experts are being ordered.

  python test_ready_sort.py [path/to/moe-engine]        # must end with READY SORT TEST PASSED

Background: experts are computed "ones already in RAM first". The old code sorted them with a key that asked the cache, whose answer
changes whenever a reader thread finishes a read; the sort notices such an inconsistent order (for 20 or more items) and aborts the
process: "user-provided comparison function does not correctly implement a total order". It hit long prompt reads on the real model
(a server died with signal 6). MOE_FUZZ_READY=1 flips every answer at random, so the old code fails at once. Checks, on a tiny
model with enough experts (64) for the sort to notice: with the flipping on, the engine exits normally and produces EXACTLY the
logits it produces without it (the order experts are computed in does not change any number), for several thread counts.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "trace"))
import selftest  # noqa: E402

ENGINE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "target", "release", "moe-engine")
CFG = dict(hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
           num_experts=64, num_experts_per_tok=8, moe_intermediate_size=64, rms_norm_eps=1e-6,
           rope_theta=10000.0, vocab_size=512, norm_topk_prob=True, tie_word_embeddings=False, model_type="qwen3_moe")


def main():
    bad = []
    with tempfile.TemporaryDirectory() as d:
        selftest.CFG.clear()
        selftest.CFG.update(CFG)
        selftest.build(d, np.random.default_rng(5))
        pack = os.path.join(d, "m.moe")
        subprocess.run([sys.executable, os.path.join(HERE, "convert.py"), "--model", d, "--out", pack], check=True, stdout=subprocess.DEVNULL)
        prompt = ",".join(str(x) for x in np.random.default_rng(6).integers(0, 512, 96))
        base = None
        for fuzz in (False, True):
            for threads in ("1", "4"):
                lg = os.path.join(d, f"lg_{fuzz}_{threads}.bin")
                env = dict(os.environ)
                env.pop("MOE_FUZZ_READY", None)
                if fuzz:
                    env["MOE_FUZZ_READY"] = "1"
                r = subprocess.run([ENGINE, "--pack", pack, "--prompt-ids", prompt, "--max-new", "4", "--threads", threads, "--prefill-batch", "96",
                                    "--dump-logits", lg, "--quiet"], capture_output=True, text=True, env=env)
                ok = r.returncode == 0
                data = open(lg, "rb").read() if ok else b""
                if base is None and ok:
                    base = data
                same = ok and data == base
                print(f"   {'OK ' if same else 'FAIL'} flipping answers {'on ' if fuzz else 'off'}, {threads} thread(s): exit {r.returncode}, "
                      f"logits {'identical to the normal run' if same else 'DIFFER or missing'}" + ("" if ok else " | " + r.stderr.strip()[-160:]))
                if not same:
                    bad.append(f"fuzz={fuzz} threads={threads}")
    print("READY SORT TEST PASSED" if not bad else "READY SORT TEST FAILED: " + "; ".join(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
