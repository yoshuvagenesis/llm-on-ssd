---
license: apache-2.0
base_model: Qwen/Qwen3.6-35B-A3B
tags: [llm-on-ssd, moe, quantized, cpu, gguf-alternative]
---

# Qwen3.6-35B-A3B, converted for llm-on-ssd

These are packs of [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) for the
[llm-on-ssd](https://github.com/yoshuvagenesis/llm-on-ssd) engine, which runs a 35B-parameter mixture-of-experts model
from an SSD on an ordinary CPU in about 7 GB of RAM, with no GPU needed (an NVIDIA GPU is optional and only speeds up reading prompts). **They only work with llm-on-ssd** (tested with v0.9.1; unchanged in v0.9.2),
not with llama.cpp or Hugging Face transformers.

This is a **converted** (quantized) version of the original model, not a fine-tune. The original model is by the Qwen team,
Alibaba Cloud, under the Apache License 2.0 (copy included: `LICENSE-Qwen3.6-Apache-2.0.txt`); these packs are a derivative
under the same license. Qwen is a trademark of Alibaba; this project is not affiliated with or endorsed by it.

## Files

| File | Size | What it is |
|---|---|---|
| `qwen3.6-35b-a3b-fast.moe` | 20.4 GB | **Fast.** Experts 4.5-bit; attention and DeltaNet projections 4.5-bit, rounded with GPTQ (see below); output head 4.5-bit; the shared experts 8-bit. |
| `qwen3.6-35b-a3b-quality.moe` | 21.4 GB | **Quality.** Experts 4.5-bit; everything else (attention, DeltaNet, shared experts, output head) 8-bit. |
| `tokenizer-qwen3.6.json` | 13 MB | The model's own `tokenizer.json` (Qwen3.6's differs from Qwen3's). |
| `SHA256SUMS` | | Checksums of every file here. Check with `sha256sum -c SHA256SUMS`. |

Changes from the original: weights quantized (4-bit blocks of 32 with a bfloat16 scale, scale chosen per block by least
squared error; 8-bit with a float32 scale); only the text part is converted (the vision tower and the multi-token
prediction head are left out); norm weights stored as `1 + w`. No retraining, no change to the architecture.

In the fast pack the attention and DeltaNet projections are rounded with GPTQ (each rounding error is spread over the weights still to be rounded, using the
inverse covariance of the layer's inputs) instead of plain rounding. The inputs came from 8 sequences of 1,024 tokens (the model card, two documents, three source files and a README
of the llm-on-ssd repository, run through the model from a fresh state); the evaluation text below was not used for this. The format is the same as for plain rounding, so the
engine and its speed are unchanged. The quality pack uses plain 8-bit rounding.

## How to run

```bash
git clone https://github.com/yoshuvagenesis/llm-on-ssd && cd llm-on-ssd/engine && cargo build --release
./target/release/moe-engine --pack qwen3.6-35b-a3b-fast.moe --tokenizer tokenizer-qwen3.6.json --serve
```
Then open `http://<this machine>:8080`. Put the pack on an NVMe SSD (not a hard disk or a network share). Needs an x86-64 Linux
machine (fast kernels are x86-64 only; macOS and ARM work but slowly), 8 GB of RAM or more, and about 21 GB of free SSD space.
Without `--ram-gb` the engine picks its memory cap from the machine's free memory (at most 7 GB).

## What it costs in quality and what it gains in speed

Measured by us, perplexity (lower is better) on two slices of `trace/corpus.txt` in the llm-on-ssd repository (4,095 tokens each;
a small, home-made text, so read these as comparisons between packs, not as benchmark scores). The unquantized model was not
measured (it needs about 70 GB of RAM), so we cannot say how far either pack is from the original.

| Pack | First slice | Second slice |
|---|---|---|
| quality (all dense 8-bit) | 3.068 | 3.238 |
| **fast** (GPTQ 4-bit projections, shared experts 8-bit) | 3.033 (-1.1%) | 3.309 (+2.2%) |
| fast with plain rounding instead of GPTQ, for reference (not published) | 3.169 (+3.3%) | 3.329 (+2.8%) |
| all dense 4-bit with plain rounding, for reference (not published) | 3.260 (+6.3%) | 3.351 (+3.5%) |

GPTQ against plain rounding (paired comparison over the same tokens): -4.3% perplexity on the first slice (95% interval -6.5% to -2.1%), -0.6% on the second (-2.1% to +0.9%, no
clear difference), -2.4% over both (-3.8% to -1.1%). The gain depends on the text, and the first-slice figure beating the 8-bit pack should not be read as "better than 8-bit": it is one small text.

Speed, tokens per second, 512-token prompt then 128 generated tokens, cold cache:

| | Quality pack | Fast pack |
|---|---|---|
| Intel Celeron N5105 NAS, 7 GB cap (**measured**, v0.7) | prompt 3.09, generation 2.39 | **not measured** |
| Same machine, our estimate from a simulation | | generation about 2.9-3.1 |
| Simulated N5105 on another CPU (4 cores, SSE only, SSD limited to 0.89 GB/s, 4.5 GB cap) | prompt 5.95, generation 2.95 | prompt about 7-8, generation 3.7-3.9 |

The simulation is described in `docs/PHASE1.md` of the repository. It imitates the limits, not the N5105's slower cores, so the
absolute numbers differ from a real N5105; only the comparison between the packs carries over, and even that is an estimate until
someone measures it on real hardware. Please send results (see `docs/REPRODUCE.md`).

## Limits

Text only. One answer at a time. Context up to 16,384 tokens by default. The engine is a research prototype; the packs are only as good
as the 4-bit quantization allows, and some loss against the original is certain.

## Publishing these files (for the maintainer)

Nothing has been uploaded. To publish on Hugging Face with your own account: `hf auth login`, then
`hf upload <your-name>/Qwen3.6-35B-A3B-llm-on-ssd release/qwen3.6-35b-a3b .` (the packs are links to the files in `models/packs/`; if your upload tool does not
follow links, copy the real files in first). Keep `LICENSE-Qwen3.6-Apache-2.0.txt` and this card with the files, as the Apache License section 4 asks.
