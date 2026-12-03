"""Does the engine-against-reference check (reference_check.py) notice deliberate bugs?

  python mutation_check.py [--seeds 8] [--only NAME,NAME] [--arch qwen3,qwen35] [--simd sse]

For each "mutant" (a copy of the engine source with ONE small deliberate bug) this builds the engine
in ../../work/mutants/<name>/ and runs the same multi-seed check test_engine.py uses. A good check
passes the unmodified engine ("control") and fails every mutant. A mutant that still passes shows what
the check cannot see. Takes about two minutes per mutant.
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.abspath(os.path.join(HERE, ".."))
WORK = os.path.abspath(os.path.join(HERE, "..", "..", "work", "mutants"))
sys.path.insert(0, HERE)
import reference_check as rc  # noqa: E402

# name: (file, old text, new text, architectures that contain the code, when the bug first shows)
MUTANTS = {
    "attn_scale_2pct": ("src/model.rs", "let scale = 1.0 / (hd as f32).sqrt();", "let scale = 1.02 / (hd as f32).sqrt();",
                        ("qwen3", "qwen35"), "position > 0 (one key: the softmax hides the scale)"),
    "rope_frequency": ("src/model.rs", "theta.powf((2 * i) as f64 / hd as f64)", "theta.powf((2 * i + 1) as f64 / hd as f64)",
                       ("qwen3", "qwen35"), "position > 0 (angle 0 at position 0)"),
    "kv_cache_truncates": ("src/kernels.rs", "((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16", "(b >> 16) as u16",
                           ("qwen3", "qwen35"), "position > 0 (one bf16 ulp)"),
    "attention_sees_4_keys": ("src/model.rs", "for p in 0..npos {\n                                let s = dot_bf16", "for p in 0..npos.min(4) {\n                                let s = dot_bf16",
                              ("qwen3", "qwen35"), "position >= 4 only"),
    "topk_not_renormalized": ("src/model.rs", "if self.cfg.norm_topk {", "if false {", ("qwen3", "qwen35"), "step 0"),
    "shared_gate_missing": ("src/model.rs", "sh_out.push((sigmoid(gl[0]), y));", "sh_out.push((1.0, y));", ("qwen35",), "step 0"),
    "deltanet_decay_5pct": ("src/model.rs", "decay[hh] = (-li.alog[hh].exp() * softplus(", "decay[hh] = (-1.05 * li.alog[hh].exp() * softplus(",
                            ("qwen35",), "position > 0 (the state is zero at position 0)"),
    "deltanet_conv_not_shifted": ("src/model.rs", "hist.copy_within(cd.., 0);", "// hist.copy_within(cd.., 0);", ("qwen35",), "position >= 2"),
}
FMT = {"qwen3": ("q4b", "q8"), "qwen35": ("q4b", "q8")}


def build(name, spec):
    f, old, new = spec[0], spec[1], spec[2]
    d = os.path.join(WORK, name)
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(os.path.join(ENGINE, "src"), os.path.join(d, "src"))
    for fn in ("Cargo.toml", "Cargo.lock"):
        shutil.copy(os.path.join(ENGINE, fn), d)
    p = os.path.join(d, f)
    s = open(p).read()
    if s.count(old) != 1:
        raise SystemExit(f"{name}: text to change found {s.count(old)} times in {f}, expected once")
    open(p, "w").write(s.replace(old, new))
    r = subprocess.run(["cargo", "build", "--release", "-q"], cwd=d, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{name}: build failed\n{r.stderr[-1500:]}")
    return os.path.join(d, "target", "release", "moe-engine")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--arch", default="qwen3,qwen35")
    a = ap.parse_args()
    archs = a.arch.split(",")
    todo = [("control", None)] + [(n, s) for n, s in MUTANTS.items() if not a.only or n in a.only.split(",")]
    summary = []
    for name, spec in todo:
        engine = os.path.join(ENGINE, "target", "release", "moe-engine") if spec is None else build(name, spec)
        for arch in archs:
            if spec is not None and arch not in spec[3]:
                continue
            fmt, dense = FMT[arch]
            (ok, msg), _ = rc.check(engine, arch, fmt, dense, a.seeds if arch == "qwen35" else max(4, a.seeds // 2))
            verdict = ("pass" if ok else "FAIL")
            expected = "pass" if spec is None else "FAIL"
            summary.append((name, arch, verdict, expected, spec[4] if spec else ""))
            print(f"{name:<26} {arch:<7} check says {verdict:<4} (a good check says {expected}) | {msg}", flush=True)
    print("\n== summary")
    bad = 0
    for name, arch, verdict, expected, when in summary:
        good = verdict == expected
        bad += not good
        print(f"{'ok    ' if good else 'WRONG '} {name:<26} {arch:<7} {'caught' if name != 'control' and verdict == 'FAIL' else verdict:<7} {('first shows at ' + when) if when else ''}")
    print("MUTATION CHECK: all as expected" if not bad else f"MUTATION CHECK: {bad} result(s) not as expected")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
