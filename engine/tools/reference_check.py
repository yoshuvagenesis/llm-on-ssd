"""Engine against the independent reference, judged over many random tiny models.

Why this exists. The old check compared the engine with ref_pack.py on ONE random tiny model and
required the worst logit error to stay under 5e-2. A tiny random model is chaotic: the engine
rounds activations to int8 in float32 and the reference does it in float64, so now and then a
value lands on the other side of a rounding boundary; the difference is then carried forward and
settles at 1e-2 .. 1e-1 (Qwen3.5/3.6's DeltaNet layers amplify it most). Whether one given model
trips that within 20 steps is luck: with the old quantizer, 5 of 10 random Qwen3.5 models broke
the 5e-2 limit on SSE, so the check failed at random and told nothing about the engine.

What is measured instead, per random model ("seed"): the number of steps, from the start, that
agree with the reference to float rounding (error < 1e-5) before the first rounding flip. A real
bug shows from the first step that uses the thing that is wrong (step 0 for the weights,
step 1 for the KV cache, DeltaNet state or RoPE at position > 0), so it makes this number small
in EVERY seed; a rounding flip makes it small in a few. The check therefore looks at the median
over seeds, and also bounds the size of the chaos and requires the next tokens to agree.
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

import ref_pack  # noqa: E402

CFG = dict(hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
           num_experts=16, num_experts_per_tok=4, moe_intermediate_size=64, rms_norm_eps=1e-6,
           rope_theta=10000.0, vocab_size=512, norm_topk_prob=True, tie_word_embeddings=False, model_type="qwen3_moe")

EXACT = 1e-5  # float32 rounding noise; larger means a different int8 rounding or a real difference

# Pass rules, set from the 8-seed sweeps in docs/results/phase1 (sweep_default_scale_8seeds.txt) with a
# margin, and shown to catch deliberate bugs by mutation_check.py. min_prefix: the median over seeds of
# "steps exact before the first flip". max_chaos: the median over seeds of the worst error (the size of the
# flips' effect). min_same: share of identical next-token choices.
RULES = {
    "qwen3": dict(min_prefix=8, max_chaos=5e-2, min_same=0.95),
    "qwen35": dict(min_prefix=3, max_chaos=1e-1, min_same=0.90),
}


def run_seed(engine, arch, fmt, dense, seed, scale=0.15, threads=2, quant="search"):
    """One random tiny model: build, convert, run the engine and the reference. Returns the
    relative logit error at every step (teacher-forced on the engine's own tokens) and the
    share of steps whose top token agrees."""
    with tempfile.TemporaryDirectory() as d:
        if arch == "qwen35":
            qwen35_ref.build(d, np.random.default_rng(seed), scale=scale)
        else:
            selftest.CFG.clear()
            selftest.CFG.update(CFG)
            selftest.build(d, np.random.default_rng(seed), scale=scale)
        pack = os.path.join(d, "tiny.moe")
        subprocess.run([sys.executable, os.path.join(HERE, "convert.py"), "--model", d, "--out", pack,
                        "--expert-fmt", fmt, "--dense-fmt", dense, "--quant", quant], check=True, stdout=subprocess.DEVNULL)
        prompt = ",".join(str(x) for x in np.random.default_rng(seed + 100).integers(0, 512, 9))
        lg, ids = os.path.join(d, "lg.bin"), os.path.join(d, "ids.txt")
        r = subprocess.run([engine, "--pack", pack, "--prompt-ids", prompt, "--max-new", "12", "--dump-logits", lg,
                            "--out-ids", ids, "--threads", str(threads)], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"engine failed: {r.stderr}")
        eng = np.fromfile(lg, np.float32).reshape(-1, CFG["vocab_size"])
        seq = [int(x) for x in open(ids).read().split(",")]
        ref = ref_pack.Ref(pack)
        R = np.stack([ref.forward(t) for t in seq[:-1]]).astype(np.float32)
        n = min(len(eng), len(R))
        err = np.abs(eng[:n] - R[:n]).max(1) / np.abs(R[:n]).max(1)
        return err, float((eng[:n].argmax(1) == R[:n].argmax(1)).mean())


def prefix(err):
    """Steps, from the start, that agree to float rounding."""
    return int(np.argmax(err > EXACT)) if (err > EXACT).any() else len(err)


def judge(arch, results):
    """results: [(err per step, same-token share)] over seeds. Returns (ok, message)."""
    rule = RULES[arch]
    pre = [prefix(e) for e, _ in results]
    worst = [float(e.max()) for e, _ in results]
    same = float(np.mean([s for _, s in results]))
    m_pre, m_worst = float(np.median(pre)), float(np.median(worst))
    problems = []
    if m_pre < rule["min_prefix"]:
        problems.append(f"median exact steps {m_pre:.0f} < {rule['min_prefix']}")
    if m_worst > rule["max_chaos"]:
        problems.append(f"median worst error {m_worst:.0e} > {rule['max_chaos']:.0e}")
    if same < rule["min_same"]:
        problems.append(f"same next token {same * 100:.0f}% < {rule['min_same'] * 100:.0f}%")
    msg = (f"{len(results)} models: exact steps {sorted(pre)} (median {m_pre:.0f}, need >= {rule['min_prefix']}) | "
           f"median worst error {m_worst:.0e} (limit {rule['max_chaos']:.0e}) | same next token {same * 100:.0f}% (need >= {rule['min_same'] * 100:.0f}%)")
    return not problems, msg + ("" if not problems else "  <-- " + "; ".join(problems))


def check(engine, arch, fmt, dense, seeds, scale=0.15, threads=2, quant="search", base_seed=11):
    results = [run_seed(engine, arch, fmt, dense, base_seed + s, scale, threads, quant) for s in range(seeds)]
    return judge(arch, results), results
