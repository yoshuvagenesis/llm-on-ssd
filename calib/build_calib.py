"""Build the calibration set for the importance-weighted quantizer: 8 sequences of 1,024 tokens, each run from a fresh
state, taken from texts that are NOT trace/corpus.txt (that file is the evaluation text, so it must not be used here).

  python3 calib/build_calib.py        -> calib/seq0.ids ... seq7.ids (comma-separated token ids) and calib/SOURCES.txt

Mix: the model card (English prose with tables), two technical documents, two Rust sources, a Python source, a README.
Tokenized with the engine's own tokenizer for Qwen3.6, plain text (no chat markup).
"""
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENGINE = os.path.join(ROOT, "engine", "target", "release", "moe-engine")
TOK = os.path.join(ROOT, "models", "Qwen3.6-35B-A3B", "tokenizer.json")
# (file, first token to use)
SOURCES = [
    ("models/Qwen3.6-35B-A3B/README.md", 1500), ("models/Qwen3.6-35B-A3B/README.md", 6500),
    ("docs/HOW_IT_WORKS.md", 0), ("docs/RESULTS.md", 0),
    ("engine/src/server.rs", 600), ("engine/src/model.rs", 1500),
    ("engine/tools/convert.py", 0), ("README.md", 0),
]


def ids_of(path):
    out = subprocess.run([ENGINE, "--tokenizer", TOK, "--tokenize", os.path.join(ROOT, path), "--no-special"],
                         capture_output=True, text=True, check=True).stdout.strip()
    return [int(x) for x in out.split(",") if x]


def main():
    log = []
    for i, (path, start) in enumerate(SOURCES):
        ids = ids_of(path)
        if len(ids) < start + 1024:
            start = max(0, len(ids) - 1024)
        seq = ids[start:start + 1024]
        assert len(seq) == 1024, (path, len(ids))
        open(os.path.join(ROOT, "calib", f"seq{i}.ids"), "w").write(",".join(map(str, seq)))
        log.append(f"seq{i}: {path}, tokens {start}..{start + 1024} of {len(ids)}")
        print(log[-1])
    open(os.path.join(ROOT, "calib", "SOURCES.txt"), "w").write("\n".join(log) + "\nNot used: trace/corpus.txt (evaluation text).\n")


if __name__ == "__main__":
    main()
