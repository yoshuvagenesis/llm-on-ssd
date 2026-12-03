# Phase 1 (released in v0.9.1)

Updated in round 2: model download, redesigned reference test, converter fixes (see "Round 2" below).

Scope: items 1, 2 and 4 of the Phase 1 plan. Raw outputs of every run below are in
[results/phase1/](results/phase1/).

## What changed

| Item | Change | Files |
|---|---|---|
| P1-1 | **Presence penalty is now applied once per distinct token.** Before, every occurrence was penalized, which made it a frequency penalty. With Qwen3.6's default of 1.5, words repeated in a long answer were pushed down harder and harder. A `Presence` helper with unit tests (`cargo test`) replaces the loop. | `engine/src/server.rs` |
| P1-2 | **The heat guard also runs between layers while a prompt is being read.** Before, it only ran after a whole 512-token batch (about 170 s on the N5105). New `Model::forward_batch_with(.., between_layers)`; `forward_batch` is unchanged for callers. The hook runs before a layer's timing starts, so a pause is not counted as compute. Used by the server's prompt reading, `--prompt` and `--perplexity`. | `engine/src/model.rs`, `server.rs`, `main.rs` |
| P1-4 (a) | **Converter: per-block scale search for the 4-bit formats** (`--quant search`, now the default; `--quant absmax` is the original rule). For each block of 32 weights it tries six smaller scales, refits each by least squares, and keeps whichever has the least squared error, including the original absmax result, so no block gets worse. The pack format does not change; the header gets an informational `cfg quant` line. | `engine/tools/packfmt.py`, `convert.py` |
| Test support | `MOE_SIMD=sse` (or `scalar`) forces a slower kernel path, so the SSE kernels an N5105 runs can be tested on a CPU that also has AVX2. | `engine/src/kernels.rs` |

New tools: `engine/tools/test_quant.py` (unit tests for the quantizer), `bench_quant.py`
(error and speed on synthetic or real tensors, reading real Qwen3.6 tensors by HTTP byte
range without downloading the model), `compare_simd.py` (AVX2 against SSE),
`sweep_reference.py` (engine against the reference over many random tiny models).

## Measurements

**Quantizer, real Qwen3.6-35B-A3B weights** (nine tensors: experts, attention, DeltaNet,
shared expert; `results/phase1/quant_real_weights_qwen36.txt`): the search lowers the weight
error (RMSE of the stored q4b weights against the original) by **3.7-3.8%** with four
candidate scales; the shipped six give about 4.2% on the one tensor tried. On synthetic data
it is 3.4-4.2%. A finer search (12 candidates) reaches about 4.7%, so about 4-5% is the
ceiling for a scale-only rule in this format.

**Speed:** encoding one real expert matrix takes 39 ms instead of 8 ms. For the experts of
Qwen3.6-35B-A3B (30,720 matrices) that is about 20 minutes instead of 4 on one core of this
machine. The converter runs once, on any machine; the engine is untouched.

**Heat guard:** on a 4-layer random pack with a 75 °C limit, the guard now pauses during the
512-token prompt (2.1 s of pauses; before, one 1.0 s pause after it), and the generated token
ids are identical. It checks once per layer, so it is a soft limit, not a hard cap: on this fast
laptop one layer takes about a second and the CPU still peaked at 95 °C. On the N5105 a layer of
a 512-token batch takes several seconds. Checked for correctness and for pausing; not
tested on an N5105.

## What this does not show (read before relying on it)

- **No perplexity number yet.** 4% lower weight error is a measurement of the weights, not of
  the model. It should recover a little of the +3.2% perplexity that 4-bit experts cost, but I
  have not measured that: it needs the full model converted twice (about 70 GB to download).
- **The scale search is only half of the "better quantizer" plan.** It uses no calibration
  data. The importance-weighted version (weighting each weight by how much the activations
  use it) needs activation statistics from real text, and is still to do (P1-4 b). It is
  likely to matter more.

## Existing problems found while testing (not caused by these changes)

Full tables are in `results/phase1/baseline_*.txt`.

1. **`test_engine.py` is fragile on the Qwen3.5/3.6 tiny model.** The engine-against-reference
   check passes or fails depending on where an int8 rounding lands. Baseline: it fails on the
   AVX2 path (max error 1.6e-1 against a 5e-2 limit) and passes on SSE. With the new quantizer
   it fails on SSE too for the default seed (9.3e-2). `sweep_reference.py` over 10 random
   models on SSE: **5 of 10 exceed the limit with the old quantizer, 3 of 10 with the new
   one**, so this is chaos in a tiny random recurrent model, not a regression. The limit was
   not loosened; the check needs redesigning (for example a median over seeds).
2. **AVX2 and SSE agree to float rounding (about 5e-7) at the first step.** So there is no
   kernel bug (`compare_simd.py`); they only diverge later, when a rounding flips.
3. **`test_server.py`: "later requests see their place in line" fails on this fast machine**
   (the tiny model answers before the next request arrives). It is timing-based; it passes or
   fails at random between the Qwen3 and Qwen3.5 halves.
4. `V0.8/CHANGELOG.md` mentions a `v0.8` branch that is not in the repository, and
   `Cargo.toml` still says 0.7.0.

## How to re-run

```
cd engine && cargo build --release && cargo test --release
cd tools
python3 test_quant.py
python3 compare_simd.py
MOE_SIMD=sse python3 test_engine.py     # the SSE path (N5105)
MOE_SIMD=sse python3 sweep_reference.py --seeds 10
python3 test_server.py
```

## Round 2

### Model downloaded
`models/Qwen3.6-35B-A3B/` (71.9 GB, 26 weight shards plus tokenizer and config; git-ignored), fetched by the
resumable `scripts/download_model.py` and checked against the SHA-256 checksums in
`models/Qwen3.6-35B-A3B.manifest.json`. Re-run it to resume or repair.

### A bug that would have broken the release pack (found because the real files were here)
`convert.py` decides whether a model has a thinking mode by looking for `<think>` in the chat template, but it
only read `tokenizer_config.json`. **Qwen3.6 keeps its template in `chat_template.jinja`**, so the converter
would have marked it `no_think=1`: no `<think>` block in non-thinking chats and `--think` refused. Fixed
(`chat_template_text()` looks in `tokenizer_config.json`, `chat_template.jinja` and `chat_template.json`);
`test_convert_meta.py` covers eight cases and the real Qwen3.6 files now give "supports thinking".

### The reference test, redesigned (`reference_check.py`, used by `test_engine.py`)
Problem: one random tiny model, worst error under 5e-2. Tiny random models are chaotic (see the file's
docstring), so the check passed or failed by luck: over 10 random Qwen3.5 models, 5 broke the limit with the
old quantizer. New rule, per format: build 4 (Qwen3) or 8 (Qwen3.5) random models and take the **median** of
"steps that agree to float rounding before the first rounding flip" (a real bug makes it small in every
model, a flip in only a few), plus a bound on the size of the chaos and on next-token agreement. Thresholds
come from the 8-seed sweeps in `results/phase1/sweep_default_scale_8seeds.txt`.

**Proof that it has teeth** (`mutation_check.py`, `results/phase1/mutation_check_avx2.txt`): the unmodified
engine passes; eight engines with one deliberate bug each all fail the check: attention scale 2% off, wrong
RoPE frequency, KV cache truncated instead of rounded (one bf16 ulp), attention seeing only 4 keys (shows only
from position 4), top-k weights not renormalized, shared-expert gate missing, DeltaNet decay 5% off, DeltaNet
conv history not shifted. Result of the redesigned `test_engine.py`: **PASSED on both the SSE and the AVX2
kernels** (`redesign_test_engine_*.txt`). Limits: a bug that only appears after position 4-5 and only in the
DeltaNet layers could slip through (the median exact prefix is 4-10 steps there); the AVX2 Qwen3 q4b/q4b case
passes with 96% next-token agreement against a 95% limit, so it has little margin.

### Converter now needs little RAM
Converting used to read whole tensors (the 248k x 2048 output head alone is 2 GB as float32; one layer's fused
experts are 1.5 GB), several GB in total. This machine had about 2.5 GB free with its swap full, so the
converter now reads the output head and embeddings in slices of 8,192 rows and the experts one at a time.
`test_convert_stream.py` shows the output is **byte-identical** whether slices are used or not (8 cases), and
identical to the converter from before the change.

### Live dashboard
During development a small local web page showed what was running (commands, downloads, test runs, the plan, machine temperatures). It
is specific to one machine's setup and is not part of this repository.

### Also in round 2
- **`test_server.py` queue check fixed.** "later requests see their place in line" failed on every run here because
  the tiny model answers in milliseconds before a staggered second request arrives. All 8 requests now start at
  the same instant. 6 of 6 runs pass (3 SSE, 3 AVX2); it failed every run before.
- **Download verified.** 40 files, 71.9 GB, 25 minutes; the 27 files with a published SHA-256 (all 26 weight shards
  and the tokenizer) match. `scripts/download_model.py --verify` repeats the check.
- **Real-model A/B** (`scripts/ab_quant_test.sh`): converts the model to two 4-bit packs (`--quant absmax`
  and `--quant search`) in `models/packs/` and measures perplexity on `trace/corpus.txt`. Result (`results/phase1/ab_quant_perplexity.txt`, same
  4,095 tokens of `trace/corpus.txt`, AVX2 kernels, 4-bit experts and 4-bit dense):

  | Scale rule | Perplexity |
  |---|---|
  | `absmax` (original) | 3.286 |
  | `search` (new default) | **3.260** (0.8% lower) |

  Conversion took 5.2 min (absmax) and 20.8 min (search) at 0.2 GB of RAM. Read it carefully: one text, no
  confidence interval, and no full-precision reference (the original model needs about 70 GB of RAM), so I cannot
  say what share of the 4-bit loss this recovers. The direction agrees with the 4% lower weight error; the size
  is small. The packs stay in `models/packs/` (about 20 GB each).

## Simulating the N5105 here (`scripts/simulate_n5105.sh`)

This machine cannot be an N5105, but it can imitate the parts that decide the 8-bit against 4-bit question:
4 efficiency cores (`taskset`), SSE-only kernels (`MOE_SIMD=sse`), 4 threads, a RAM cap. It does not imitate the
N5105's slower cores, memory, 0.89 GB/s SSD link or heat, so read the numbers as ratios, not as N5105 speed.
Raw output: `results/phase1/sim_n5105_*.txt`.

**Method.** Two random-weight packs with the real Qwen3.6 shape but 8 layers (`make_bench_pack.py --layers 8`, 6
DeltaNet + 2 attention, the real 248k-word output head), one with 8-bit and one with 4-bit attention/DeltaNet/head
weights. Per-layer cost is the same as the full model's, so the layer parts scale by 5. Decode time per token,
three runs each (the numbers did not move between runs):

| ms per token | 8-bit dense | 4-bit dense |
|---|---|---|
| attention + DeltaNet (8 layers) | 18.5 | 10.5 |
| routers | 3.4 | 3.4 |
| output head | 27 | 14 |
| **dense side, total** | **48.9** | **27.9 (-43%)** |

**Estimate for the real N5105.** Scaled to 40 layers the 8-bit dense side is 136 ms here; the N5105's own v0.7
log has 281 ms for the same parts (191 + 33 + 57), so the N5105 is about 2.06x slower on this work. Applying the
same factor to 4-bit gives about 172 ms, which saves about 109 ms of the 417 ms per token: **about 3.2 tok/s
instead of 2.39**, before counting the extra 1.1 GB of expert cache that the smaller dense weights free.

**Why to trust that only partly.**
- It is one calibration point, and the simulation is probably the optimistic end. A cross-check on the real
  full-size 4-bit pack (same 4 cores, small 0.27 GB cache, so heavy SSD traffic on the same cores) measured
  attention 77 ms, routers 24 ms and head 16 ms, against 52, 17 and 14 predicted by scaling the 8-layer runs.
  Reading from the SSD takes CPU away from compute here, as it does on the N5105.
- On the real N5105 with Qwen3 the same 8-bit to 4-bit change cut attention time by only 18% (149 to 122 ms) and
  the output head by 38%, less than the 43% above.
- A wider core and a bigger cache make the memory-bound parts (the 2 MB DeltaNet state per layer) cheaper here
  than on an N5105, so the part that does not shrink is larger there.

So plan on **+20% to +35% decode speed, roughly 2.9-3.3 tok/s**, and confirm on a real N5105. (Superseded by the head-to-head on the real model below, which gives +20% in the simulation and about 2.9-3.1 tok/s as the N5105 estimate.) The sim's wall-clock
speed-ups (15.4 to 26.9 tok/s decode) are larger but mixed up with the cache: under the same RAM cap the 4-bit
pack leaves more room for experts (87% against 48% cache hits), which the real 7 GB run would also gain but less.


### Head-to-head on the real model (with the user's Ollama model unloaded to free RAM)
Real Qwen3.6-35B-A3B packs, 8-bit and 4-bit attention/DeltaNet/output head (experts 4.5-bit in both), 4 efficiency
cores, SSE kernels, SSD limited to 0.89 GB/s with a cgroup, RAM cap 4.5 GB (the N5105 test used 7 GB, which this
machine cannot give), same 512-token prompt and 128 generated tokens as the N5105 benchmark, cold cache, two runs
each (identical within 1%). `results/phase1/sim_n5105_real_8bit_vs_4bit.txt`.

| | 8-bit dense | 4-bit dense | change |
|---|---|---|---|
| prompt reading | 5.95 tok/s | 6.99 tok/s | +17% |
| **generation** | **2.95 tok/s** | **3.55 tok/s** | **+20%** |
| attention + DeltaNet, ms per token | 112 | 77.5 | -31% |
| output head | 27 | 16 | -41% |
| routers (same f32 in both) | 21.1 | 22.6 | - |
| experts (waiting for SSD) | 177 (125) | 164 (110) | -7% |
| experts found in cache | 50% | 56% | (cache 1.37 GB against 2.45 GB) |

The dense side (attention + routers + head) falls 160 to 116 ms (-27%), less than the 43% of the 8-layer
simulation, which was the optimistic reading predicted above. **Estimate for the N5105:** its own log splits a
417 ms token into attention 191, experts 136, routers 33, head 57. Applying these measured ratios (attention x0.69,
head x0.59, experts x0.93) gives about 325 ms, **3.1 tok/s (+28%)**; if attention shrinks only as much as it did
on the N5105 for Qwen3 (-18%), about 350 ms, **2.9 tok/s (+20%)**. So **about 2.9-3.1 tok/s instead of 2.39**.
Still a simulation: this CPU's cores are faster and its caches larger than the N5105's, and the 4.5 GB cap gave
the 4-bit pack a relatively bigger cache gain than a 7 GB cap would.

## Round 3

### Automatic RAM cap (P1-3)
Without `--ram-gb` the engine plans with the machine's free memory (`MemAvailable`) or, inside a container, the
container's remaining limit (cgroup v2 and v1, parents included), whichever is smaller, minus 0.8 GB, at most 7 GB.
It prints why (`RAM cap 1.74 GB (automatic: 2.5 GB free memory on this machine minus 0.8 GB for the system)`).
Passing `--ram-gb` works as before. When the pack does not fit, the error now names the automatic cap and suggests a
smaller pack. `engine/src/sysmem.rs`, with unit tests for the parsing and the planning. Tried on this machine: no flag,
a 3 GB container limit (the machine's free memory was lower, so it won), explicit `--ram-gb`, and a 0.9 GB limit.
Docs and `Cargo.toml` (0.8.0), `V0.8/CHANGELOG.md` and the READMEs were brought up to date.

### The quality cost of 4-bit dense weights is bigger than the scale rule's gain
Perplexity on the same 4,095 tokens, 4-bit experts in all rows (`results/phase1/perplexity_dense8_vs_dense4.txt`):

| Attention, DeltaNet, shared experts, output head | Perplexity |
|---|---|
| 8-bit (q8) | **3.068** |
| 4-bit, `--quant search` | 3.260 (+6.3%) |
| 4-bit, `--quant absmax` | 3.286 (+7.1%) |

So the 4-bit dense pack is about 20% faster (simulated N5105) for 6.3% higher perplexity, and the new scale rule
recovers only a small part of that (0.8 of the 7.1 points). On Qwen3 the same change had cost about 2.7%. Whether 4-bit
dense should be the default is therefore a real trade-off, not the free speed-up assumed earlier. Two ways to
shrink the cost: keep the most sensitive tensors at 8-bit (a mixed pack), and quantize the dense weights with a method
that uses real activations (P1-4b), which these numbers now point at.

### Mixed packs: which 4-bit dense tensors cost the quality (`results/phase1/mixed_pack_study.txt`)
4-bit dense weights and experts, except ONE group kept at 8-bit; perplexity on the same 4,095 tokens as before.
Reference points: all 4-bit 3.260, all 8-bit 3.068 (a gap of 0.192). Dense weights in RAM are 1.18 GB all 4-bit, 2.26 GB all 8-bit.

| 8-bit group | Perplexity | Change | Dense RAM | Extra RAM |
|---|---|---|---|---|
| (none, all 4-bit) | 3.260 | - | 1.18 GB | - |
| shared experts | 3.169 | -0.091 (-2.8%) | 1.25 GB | +0.07 GB |
| DeltaNet projections (30 layers) | 3.145 | -0.115 (-3.5%) | 1.75 GB | +0.57 GB |
| output head | 3.248 | -0.012 (-0.4%) | 1.47 GB | +0.29 GB |
| attention q/k/v/o (10 layers) | 3.348 | **+0.088 (worse)** | 1.33 GB | +0.15 GB |
| (all 8-bit) | 3.068 | -0.192 (-5.9%) | 2.26 GB | +1.08 GB |

What this says, and what it does not.
- **The shared experts are the best value:** 0.07 GB more RAM buys most of what the DeltaNet projections do. Every token
  uses them, and they are small. The DeltaNet projections are next (more RAM for more gain). The output head, the part
  a first guess would pick, helps by only 0.4%.
- **The attention result is unexplained.** 8-bit attention with everything else at 4-bit scoring *worse* than all
  4-bit should not happen on average. The pipeline is not at fault as far as I can test: on tiny models every group
  combination matches the independent reference, and all-8-bit (which contains the same 8-bit attention) is the best
  pack. Likely it is a quirk of one text and one noise realization, so it is being re-measured on a different text
  slice (`results/phase1/perplexity_second_text.txt`). Until that is back, do not read the attention row as "attention
  8-bit hurts".
- The gains do not add up (3 helpful groups give 0.218 against a total gap of 0.192): errors in different tensors interact.

### The same packs on a second text (`results/phase1/perplexity_second_text.txt`)
Last 24,000 characters of `trace/corpus.txt`, first 4,095 tokens of that slice (the first text was the start of the file).

| | First text | Second text |
|---|---|---|
| all 8-bit | 3.068 | 3.238 |
| all 4-bit | 3.260 (+6.3%) | 3.351 (+3.5%) |
| 4-bit + shared experts 8-bit | 3.169 (-0.091) | 3.329 (-0.022) |
| 4-bit + DeltaNet projections 8-bit | 3.145 (-0.115) | 3.267 (-0.084) |
| 4-bit + attention 8-bit | 3.348 (+0.088) | 3.319 (-0.032) |
| 4-bit + output head 8-bit | 3.248 (-0.012) | not measured |

- **The attention anomaly was text noise**: on the second text 8-bit attention helps a little, as expected.
- **The cost of 4-bit dense is 3.5% to 6.3% depending on the text**, not a single number.
- **DeltaNet projections are the biggest single gain on both texts** (60% and 74% of the gap) but cost the most RAM (+0.57 GB) and,
  being 30 of the 40 layers' main weights, most of the speed that 4-bit buys. **Shared experts** gain 47% and 19% of the gap
  for +0.07 GB, a smaller and less certain gain that costs almost nothing.
- So the choices are a frontier: all 4-bit (fastest), 4-bit + shared experts 8-bit (about the same speed and RAM, a small gain),
  and all 8-bit (best quality, +1.08 GB RAM, about 20% slower to generate). Which one is the release default is a decision
  between speed and quality for the target users, not something the numbers settle.

### Possible intermittent crash (not understood)
Two long perplexity runs ended with no result: the first DeltaNet-variant run ("Aborted (core dumped)") and the 8-bit pack on the second
text (the batch script hid the message). Re-running each, once with full output kept, finished normally (3.145 and 3.238), and a
short run of the same pack worked. 2 failures in about 13 long runs; cause unknown (not reproduced). Nothing else was running that
should have caused memory pressure. The scripts now keep each run's full output in `logs/` so the next occurrence leaves its message.
Because the chat server uses the same engine, an intermittent abort is worth finding.

## Round 4: the release packs

**Decision (by the project owner):** accept the 4-bit speed/quality trade-off. Release two packs of Qwen3.6-35B-A3B:
- **fast** = 4-bit attention, DeltaNet and output head, shared experts 8-bit (`convert.py --preset fast`);
- **quality** = all dense weights 8-bit (`convert.py --preset quality`, the old default).

**Measured** (`results/phase1/sim_n5105_fast_pack.txt`, same simulated N5105 as before): the fast pack decodes at 3.66 tok/s against
3.56 for plain 4-bit (no measurable cost for the 8-bit shared experts; decode time per token attention 75 ms, experts 158 ms, head 15 ms).
Prompt reading is noisy between sessions (7.7 to 8.5 tok/s for the two packs here, 6.9 to 7.0 for plain 4-bit earlier), so no claim is made about it.
Perplexity (two texts): fast 3.169 / 3.329, quality 3.068 / 3.238 (+3.3% / +2.8% for the fast pack).
**End-to-end check of the fast pack:** answers "The capital of France is Paris."; `--think` produces reasoning; its header has `no_think=0` and `think_open=1`
(the chat-template fix works on the real model).

**Release folder** `release/` (nothing uploaded): `MODEL_CARD.md` (license and conversion notice, what each file is, how to run, the quality and speed
numbers with their caveats), `make_release.sh`, and the staged `release/qwen3.6-35b-a3b/` with the two packs (links), the tokenizer, the Apache-2.0
license copy and `SHA256SUMS` (verified). The N5105 speed of the fast pack is stated as "not measured", with the estimate (2.9-3.1 tok/s) marked as an estimate.

**Crash hunt** (`scripts/stress_engine.sh`): 150 short runs of the engine with random threads, reader threads, cache size (down to none), prompt batch,
`--refine`, buffered reads and SSE/AVX2 kernels: 0 failures. The two long-run aborts are still not reproduced, so the cause is unknown. Ruled out: a memory limit
on the shell (none), the engine settings tried. Still open: something specific to 13-minute runs on the real model. The scripts keep full output now.

## Round 5: the activation-aware quantizer (P1-4b)

**What was built** (all tested; `test_quant.py`, `test_convert_calib.py`):
- `moe-engine --dump-acts DIR` records, per layer and token, the float inputs of the attention / DeltaNet projections (logits are byte-identical
  with it on or off) and `--nll-out FILE` writes each token's negative log-likelihood in `--perplexity` mode.
- `calib/build_calib.py`: 8 sequences of 1,024 tokens, each from a fresh state, from the model card, two docs, two Rust files, a Python file and the
  README. **Not `trace/corpus.txt`**, which is the evaluation text. The activations were recorded through the 8-bit-dense pack (close to the original
  model's dense layers; its experts are 4-bit). `calib/acts/` is 8 GB and git-ignored.
- `packfmt.py`: `quant_q4(..., method="weighted")` (the scale search with each input channel's error weighted by its activations) and
  `quant_q4_gptq` (GPTQ: columns rounded left to right in their natural order, each rounding error spread over the columns still to come using the
  inverse input covariance; each block's scale chosen from the corrected weights; the pack format is unchanged).
- `convert.py --quant weighted|gptq --calib calib/acts [--jobs N]` (only the attention / DeltaNet projections; the output head, shared experts and
  experts keep their rules) and `--reuse-experts PACK` (copy the experts of an existing pack: byte-identical to quantizing them again, saves ~20 min).
- `compare_ppl.py`: paired block-bootstrap comparison from per-token log-likelihoods (a difference of 0.02 in perplexity was noise before).

**The gate (`quant_proxy.py`, `results/phase1/quant_proxy_real_layers.txt`).** Real Qwen3.6 tensors (layers 0, 10, 20: DeltaNet in/gate/out
projections; layer 3: attention q/k/v/o, 13 tensors), original weights, relative output error `||(W - What) x|| / ||W x||` on activations of 2
sequences that were NOT used for fitting (6 fitted, 2 held out). Mean over the 13 tensors, relative to the current `search` rule (below 1 is better):

| Rule | Held-out output error |
|---|---|
| absmax (original rule) | 0.960 |
| search (current default) | 1.000 |
| weighted | 0.756 (-24%) |
| GPTQ | **0.557 (-44%)** |

GPTQ helps every tensor tested (-14% to -79%; the least on layer 20's DeltaNet output projection). Two things to know: (1) GPTQ fits the calibration
sequences much more tightly than held-out ones (for example 0.0088 against 0.0203 on layer 0's in-projection), so its gain is smaller than it looks on the
fitting data, and 8 sequences is a small calibration set; (2) for the DeltaNet in/gate projections the `search` rule has a *larger* output error than
`absmax` (+2% to +22%), because minimizing plain weight error clips the large weights that multiply large activations. This is a proxy for perplexity,
not perplexity.

**Why numpy was slow here:** it used the reference BLAS (7.6 GFLOP/s, one thread). `apt install libopenblas0-pthread` raised it to 332 GFLOP/s.

### The real model (`results/phase1/ppl_pair_gptq.txt`, per-token files in `results/phase1/nll/`)
Real Qwen3.6-35B-A3B, fast pack (4-bit; shared experts 8-bit), the attention and DeltaNet projections (130 tensors) re-quantized with GPTQ on all 8
calibration sequences (about 20 minutes with 3 worker processes; the experts were copied from the existing pack). Compared with the same pack
built with plain rounding, same tokens, paired block bootstrap:

| Text | Plain rounding | GPTQ | Change (95% interval) |
|---|---|---|---|
| first slice (start of corpus.txt) | 3.169 | **3.033** | **-4.3%** (-6.5% to -2.1%): clearly better |
| second slice (last 24,000 characters) | 3.329 | 3.309 | -0.6% (-2.1% to +0.9%): no clear difference |
| both together (8,190 tokens) | | | **-2.4%** (-3.8% to -1.1%) |

Read this carefully. The gain is real overall but depends strongly on the text. On the first slice the GPTQ pack even scores below the all-8-bit pack (3.068); that
is one small text and should not be read as "better than 8-bit": on the second slice it is 2.2% worse than 8-bit (3.309 against 3.238). The calibration
texts were documents and source code, and the evaluation corpus is chats, code and stories, so this is also an out-of-domain test, which is a point in its favor, but
two slices of one 48 KB file are a thin basis. The pack has exactly the same size and layout as before; the simulated N5105 run gives decode 3.89 tok/s
(`sim_n5105_fast_gptq_pack.txt`), the same as the earlier fast pack within noise (3.66; the difference comes with a different cache hit rate, not the format).
It answers questions correctly, with and without `--think`.

**Release.** `release/qwen3.6-35b-a3b/qwen3.6-35b-a3b-fast.moe` is now this GPTQ pack (checksums re-verified); the model card says how it was made, with the
calibration data described, and gives both the paired comparison and the caveat above.

**Not done (and why):** the experts (they need per-expert statistics, which 8 sequences cannot provide), the output head (8-bit bought only 0.4%, and it is the one
tensor that needs the streamed path) and the shared experts (kept at 8-bit). A larger and more varied calibration set (the GPTQ fit is much tighter on the fitting
sequences than on held-out ones) is the obvious next lever. **Measured effort:** the gate and tools took about 4 hours of work, the real conversion 20 minutes of compute and the
evaluation about 1 hour.

## v0.7 against the current work (`results/phase1/compare_v07.txt`)
Measured side by side on this machine: the v0.7 engine built from git commit `a201044`, and a pack made the v0.7 way (8-bit dense, original scale
rule, rebuilt with the current converter, which writes the same bytes). Speed on the simulated N5105 (4 efficiency cores, SSE only, SSD 0.89 GB/s,
4.5 GB RAM cap, 512-token prompt, 128 generated tokens, one run each; run-to-run noise was up to about 10% in prompt reading and in the SSD-wait part of generation).

| | A: v0.7 engine + v0.7-way pack | B: current engine + same pack | C: current engine + release fast pack |
|---|---|---|---|
| prompt reading | 6.44 tok/s | 6.12 (within noise) | **7.40 (+15%)** |
| generation | 2.77 tok/s | 2.77 (identical) | **3.97 (+43%)** |
| attention + DeltaNet, per token | 107 ms | 109 ms | 76 ms |
| output head | 27 ms | 27 ms | 16 ms |
| experts (of which waiting for the SSD) | 205 ms (157) | 203 ms (154) | 137 ms (84) |
| dense weights in RAM / expert cache | 2.26 / 1.37 GB | 2.26 / 1.37 GB | 1.25 / 2.38 GB |

The engine changes alone (B) change nothing measurable: the whole speed-up comes from the pack. Earlier controlled pairs gave +20% to +32% for generation, so the
honest range from the simulation is +20% to +43%; the share of it that comes from the bigger cache is the noisiest part.

Quality, perplexity on two text slices (lower is better; `compare_ppl.py` for the paired intervals):

| Pack | First slice | Second slice |
|---|---|---|
| v0.7 way (8-bit dense, original scale rule) | 3.153 | 3.257 |
| quality pack now (8-bit dense, new scale rule for the experts) | 3.068 (-2.7%) | 3.238 (-0.6%) |
| **fast pack now** (4-bit GPTQ projections, shared experts 8-bit) | 3.033 (-3.8%; 95% -5.3% to -2.1%) | 3.309 (**+1.6%**; 95% +0.8% to +2.6%) |

Pooled over both slices the fast pack is **1.1% better than the v0.7 pack** (95% interval -2.2% to -0.07%), i.e. the 4-bit pack is, on this evidence, as good as v0.7's
8-bit one on average, with a text-dependent spread (better on one, 1.6% worse on the other). All of this is two slices of one small text, no unquantized reference.

A third long perplexity run ended with no result (the v0.7-way pack on the second slice) inside a script that pipes the engine's output; the re-run with the output in a
file worked. Three unexplained silent failures now, all in such scripts, none when the output went to a file, none in 150 short runs, nothing in the kernel log.

## For the next step: measuring on the real N5105
`scripts/n5105_benchmark.sh FOLDER` runs the same benchmark as `docs/RESULTS.md` (512-token prompt, 128 generated tokens, 7 GB cap, cold cache) on both release
packs and writes `n5105_results_<date>.txt` with the machine, drive link and speed lines. FOLDER holds `qwen3.6-35b-a3b-fast.moe`, `qwen3.6-35b-a3b-quality.moe` and
`tokenizer-qwen3.6.json` (the files in `release/qwen3.6-35b-a3b/`). Tested here with a short run on both staged packs. This is the one measurement that turns the
estimates (2.9-3.4 tok/s for the fast pack against 2.39 measured for v0.7) into a result.

### Update: the "unexplained crash" is explained (see docs/PHASE2.md)
The silent failures of long runs were an abort in the engine's sort of experts ("ready ones first"), whose key changed while sorting. Fixed in Phase 2 and covered by `test_ready_sort.py`.
