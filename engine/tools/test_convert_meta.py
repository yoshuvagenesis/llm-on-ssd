"""Tests for the converter's reading of model metadata (no model needed).

  python test_convert_meta.py        # must end with CONVERT META TEST PASSED
"""
import json
import os
import tempfile

import convert

THINKING = "{% if enable_thinking %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}"
PLAIN = "{{ messages }}<|im_start|>assistant\n"


def model(files):
    d = tempfile.mkdtemp()
    for name, content in files.items():
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            f.write(content if isinstance(content, str) else json.dumps(content))
    return d


def main():
    cases = [
        ("template inside tokenizer_config.json (Qwen3)", {"tokenizer_config.json": {"chat_template": THINKING}}, True),
        ("template inside tokenizer_config.json, no thinking (Coder-Instruct)", {"tokenizer_config.json": {"chat_template": PLAIN}}, False),
        ("template in chat_template.jinja (Qwen3.6)", {"tokenizer_config.json": {"x": 1}, "chat_template.jinja": THINKING}, True),
        ("template in chat_template.jinja, no thinking", {"tokenizer_config.json": {"x": 1}, "chat_template.jinja": PLAIN}, False),
        ("template in chat_template.json", {"chat_template.json": {"chat_template": THINKING}}, True),
        ("list of named templates", {"tokenizer_config.json": {"chat_template": [{"name": "default", "template": THINKING}]}}, True),
        ("tokenizer_config.json names no template and there is no template file: no thinking (as in 0.8)", {"tokenizer_config.json": {"x": 1}}, False),
        ("an empty template entry and no template file: no thinking (as in 0.8)", {"tokenizer_config.json": {"chat_template": ""}}, False),
        ("no tokenizer_config.json and no template file: unknown, thinking is assumed (as in 0.8)", {}, True),
        ("no tokenizer_config.json, a chat_template.json without a template: unknown, thinking is assumed", {"chat_template.json": {"x": 1}}, True),
    ]
    bad = []
    for name, files, want in cases:
        got = convert.supports_thinking(model(files))
        print(f"   {'OK ' if got == want else 'FAIL'} {name}")
        if got != want:
            bad.append(name)
    print("CONVERT META TEST PASSED" if not bad else "CONVERT META TEST FAILED: " + ", ".join(bad))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
