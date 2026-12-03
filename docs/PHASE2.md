# Phase 2: saved conversations, the crash found on the way, the cache study and the GPU path (saved conversations: v0.9.1; cache study and GPU: v0.9.2)

Raw results: [results/phase2/](results/phase2/). Scripts: `scripts/measure_state.py`, `scripts/stress_engine.sh`.

## Result

Coming back to a conversation of 1,563 tokens after another one has been served, real Qwen3.6-35B-A3B fast pack, real server, 3 runs each
(`results/phase2/state_switching.txt`; this machine, AVX2, 12 threads, RAM cap 4.5 GB; **not an N5105**):

| | Time to the first word | Tokens read again | Notes |
|---|---|---|---|
| without `--state-dir` (v0.7 behaviour) | **207 s** (205, 207, 211) | 1,603 | the whole conversation is read through the model again |
| with `--state-dir` | **3.9 s** (3.4, 3.9, 3.9) | 25 | the saved state loads in 94-141 ms; the rest is reading the 25 new tokens |

- **53 times faster** here. The answers are identical with and without saved state (temperature 0, all 6 runs).
- **Memory:** peak 4,076 MB with, 4,071 MB without (plan cap 4,500 MB): no extra RAM.
- **Disk:** 164 MB per saved conversation of about 1,560 tokens (the DeltaNet state is 2 x 66 MB and does not grow; the KV cache adds about 20 KB per token).
- **N5105 (estimate, not measured):** reading costs about 2 minutes per 500 tokens there, so about 6 minutes for this conversation; loading 164 MB at the drive's 0.89 GB/s is
  about 0.2 s, plus reading the new message. Expect seconds instead of minutes, once measured.

## What it does

`moe-engine --serve ... --state-dir DIR` (off by default). When a request is for a different conversation than the one in memory and would throw away at least half of it
(and at least 64 tokens), the conversation in memory is saved to `DIR`. When a request continues a conversation that is saved, its state is loaded instead of reading it through the
model again. The rules for what can be reused are the same as for the conversation in memory: an attention-only model (Qwen3) can use any common prefix; a DeltaNet model (Qwen3.6)
can use its whole saved state or its snapshot (so "ask the same message again" works too), because a recurrent state cannot be cut back. Details: `docs/HOW_IT_WORKS.md` section 13.

New engine options: `--state-dir`, `--state-max-gb` (default 20; least recently used first), `--save-state` / `--load-state` (one conversation, in `--prompt` mode, plus the test aids
`--snapshot-before-last` and `--truncate-to`). The chat page shows "Picked this conversation up from disk"; `/api/stats` has a `state` block.

## Why to trust it (tests, all passing; results in `results/phase2/`)

1. **`test_state.py`, engine level, byte for byte:** read P1, save, load, read P2: the logits for P2 are identical to reading P1+P2 in one go, for Qwen3 and Qwen3.5/3.6, dense q8 and
   q4b, AVX2 and SSE, different prompt batch sizes, and after going back inside the loaded conversation (to the saved snapshot, or into the middle for an attention model). A damaged byte,
   a truncated file, garbage, a state saved by other kernels and a state saved by **another pack of the same shape and size** are all refused.
2. **`test_state_server.py`, 23 checks per architecture:** A -> B -> A loads the saved state and gives the answer of a server that never left the conversation; the same message again
   after switching away reads one token; a server restart; a damaged file is refused and the conversation read again; another model's files are ignored and left alone; a tiny size limit;
   an unusable folder; nothing is written without the flag.
3. **`test_state_soak.py`:** 31 requests over 5 conversations interleaved at random, with a server restart and a size limit that forces evictions, on both architectures: every answer
   equals the answer the conversation gets alone. Restores actually happened.
4. **Safety design:** a file is used only if its fingerprint (pack size, header **and content**, tokenizer, kernels, model shape) and its checksum verify; any failure leaves the model empty and
   the conversation is read again; writes go to a temporary file, are flushed, then renamed; files 0600, folder 0700.

**A flaw found by these tests and fixed:** the first fingerprint hashed only the pack's size and header, so a second model with the same shape and size (for example our own fast pack
and its GPTQ variant, which are exactly the same size) would have had its conversations loaded into the wrong weights, silently. The fingerprint now includes a hash of the pack's content
(about every 16th byte of the dense weights and the first 4 KB of every expert block; under 3 seconds on the real pack).

**A mistake in my own first test, for the record:** comparing against a freshly started server made the restored answers "differ". They differed without any saved state too: the tiny random
models write bytes that are not valid text, so reading an earlier answer back from its text gives other tokens than were generated. The fair reference is a server that never left the
conversation (it keeps the exact tokens); the byte-exactness against a cold read is proven at the engine level instead.

## The crash, explained and fixed (it hit the first real measurement)

The first real run killed the server (signal 6) while it read the second conversation, every time. Cause: experts are computed "ones already in RAM first", and the order was made by
**sorting with a key that asks the cache whether each expert has arrived yet**. Reader threads change that answer at any moment, so the sort sees an inconsistent order, and Rust's sort
(for 20 or more items, so only during long prompt reads) aborts the process: `user-provided comparison function does not correctly implement a total order`. It is the same abort
as the three "unexplained" silent failures of long perplexity runs in Phase 1. Fix: read the answers once per expert, then sort the stored values (`model.rs`).

Evidence, with its limits:
- **Proven:** with `MOE_FUZZ_READY=1` (a new test switch that flips the cache's answer at random, like concurrent reads do) the old code aborts **3 of 3** times with exactly that message
  at that place, and the fixed code runs clean **3 of 3** and produces logits identical to a run without the switch. `test_ready_sort.py` now checks this permanently (on a tiny model with 64
  experts so the sort notices); it fails on the old code (exit -6) and passes on the fix.
- **After the fix:** the real-model measurement above completed **6 of 6** runs (3 with, 3 without saved state), each of which reads about 4,800 tokens in total, where it had killed the server
  every time before.
- **Not proven:** that this one mechanism caused every real crash. The controlled A/B on the crashing input was inconclusive: the exact old code did not crash on it three times in a row
  later, so the real trigger depends on when disk reads finish (it hit repeatedly in one period and not at others). What is certain: the old code can abort exactly like this, the new code cannot,
  and the real workload has since run clean.
- Also changed (not the cause, but fragile): the expert top-k sort now uses a true total order (it previously treated NaN as equal to everything), and a NaN or infinity in the hidden state
  now stops that one request with a message naming the layer and token instead of producing garbage.

## Costs and limits, plainly

- **It writes to the SSD** (the engine never did before): about 164 MB per saved Qwen3.6 conversation of 1,560 tokens, once per switch. 100 switches a day is about 16 GB a day, a few percent of a consumer drive's
  rated endurance per year. Off by default for that reason.
- **The files contain the chats** (and `answers-<fingerprint>.log` (one per model) the text of answers): private to the user that runs the server (0600/0700) but not encrypted. Delete the folder to forget them.
- The conversation in memory is saved only when the server moves to another conversation, not at shutdown; a conversation that was live when the server stopped is not on disk.
- With DeltaNet models, saving a longer conversation deletes the saved shorter prefix of it (a recurrent state cannot be cut), so asking that earlier message again reads it again instead of loading it. This costs time only, never correctness, and is left as is.
- Going back to an EARLIER turn of a Qwen3.6 conversation after it has moved on cannot be served from disk or memory (a recurrent state cannot be cut), only from the snapshot at the end of the latest prompt.
- Saving and loading are done in 1 MB pieces on the engine thread, so a switch pauses that request for the length of the write (0.12-0.22 s for 164 MB here, measured in the server log) and a load takes 0.09-0.14 s.

## Still open in Phase 2

Batched prompt reading on the CPU (about +25%), output-head candidate pruning, fusing the DeltaNet passes, Windows support, and `--gpu` on the full real model and in `--serve` (see the Phase plan). The expert cache question is answered below: LRU stays. The N5105 numbers above need a real N5105.

## Cache policy: measured, and no change recommended

The expert cache is plain LRU (wrong guesses go first) over whole experts. To judge any alternative on real routing, the engine can now
record it (`--dump-routing FILE`: every token's experts per layer, server requests marked with how much of the conversation they reuse;
output is byte-identical with and without) and `engine/tools/cache_sim.py` replays a trace through other policies. The simulator follows
the engine's own order of events (a layer's cached experts are protected while its misses load; the last tokens' experts are touched after
a prompt) and is checked against the engine (`test_routing.py`: exact on one model, within 0.6 points on the other, where reader threads
make a few eviction decisions timing-dependent). Real trace: 12 requests in 4 interleaved conversations on the real Qwen3.6 fast pack with
`--state-dir` on (`scripts/record_routing.py`; trace and full tables in `results/phase2/`, cache_policy.txt).

| Cache (blocks of 1.77 MB) | LRU (today) | best other policy | SSD MB per generated token, LRU / best |
|---|---|---|---|
| 0.5 GB (282) | 0.0% from cache | per-layer quota 24.7% | 566 / 387 |
| 1 GB (564) | 35.3% | per-layer quota 38.4% | 303 / 291 |
| 2.6 GB (1468, this run's cache) | 52.5% | per-layer quota 55.4% | 181 / 180 |
| 4 GB (2259) | 61.9% | per-layer quota 64.7% | 121 / 127 (worse) |

- **Where it matters, LRU fails completely:** a cache smaller than one token's working set (320 blocks, about 570 MB) never gets a hit, because
  every token walks the layers in order (the classic cyclic-scan case). Per-layer quotas fix that. Machines with 8 GB RAM have 2.5 to 4.5 GB
  of cache, so this is a low-RAM edge, not the target.
- **At realistic sizes nothing helps:** segmented LRU, per-layer quotas (equal or sized from the trace) and frequency admission are within
  about 3 points of LRU overall, and none lowers the SSD bytes per generated token, which is what generation waits for. Frequency admission is clearly worse.
- **Your idea, tested:** a conversation does keep a signature. The 1,468 hottest experts of its own earlier generation cover **49%** of its
  next generation's accesses, against **32%** for the same amount of other conversations' history (random: 14%). But warming the cache with
  that profile when the conversation comes back **costs more SSD traffic than it saves** in every setting tried (+0.2% to +6.3% total bytes at
  2.6 and 4 GB, counting the warm-up reads), because plain LRU relearns the signature within a few tokens. So no profile is stored.
- **Limits of this evidence:** one workload (12 requests, 546 generated tokens); the simulator models demand accesses only (guesses also take
  slots); its finite-cache check was done on synthetic models, not yet on the real one (that needs the real model and about 4.5 GB free RAM).
  Splitting experts into smaller blocks is a different, larger change and was not tried.

Decision: LRU stays. A per-layer quota for caches below roughly 600 MB is the only change the numbers support; not done, since 8 GB machines don't hit it.

## GPU for reading prompts (NVIDIA, CUDA; optional, off by default)

`--gpu` turns it on, leaving the flag out turns it off, and the CPU path is untouched either way (the whole test matrix passes with the flag
absent). `engine/src/gpu.rs` loads the system's CUDA driver (`libcuda`) at run time and runs kernels written as PTX text (generated by
`engine/tools/gen_ptx.py`, committed in `engine/src/gpu_ptx/`): no CUDA toolkit is needed to build or run, and the engine still has zero
dependencies. If there is no NVIDIA driver the engine prints a note and runs on the CPU.

**What runs on the card:** while a prompt is read in chunks (batches of at least `--gpu-min-tokens`, default 16), the attention projections
(q, k, v, output), the DeltaNet projections, the shared expert, and every routed expert, as batched matrix products over all tokens of the
chunk. Everything that is not a big matrix product (RMSNorm, RoPE, attention itself, the DeltaNet state update, silu, routing, quantizing
the activations) stays on the CPU, as does generation, which waits on the SSD and whose one-token products are too small for a card to help.
Dense weights are copied to the card the first time they are needed and stay there (up to `--gpu-mb`, default: free video memory minus
320 MB); a routed expert's block is copied to a reusable slot, used for all its tokens, and replaced by the next one. Anything that does not
fit, or any CUDA error, falls back to the CPU for that product; after an error the card is switched off for the rest of the run, with a note.

**Exact:** the kernel is bit-identical to the scalar CPU kernel (`kernels::matvec_scalar`) for q8 and q4, including shapes that are not
multiples of the 64 x 64 tile. So with `MOE_SIMD=scalar`, a run with `--gpu` gives byte-identical logits to a run without it
(`tools/test_gpu.py`, both architectures, plus `cargo test gpu` and `moe-engine --gpu-selftest`). The AVX2 kernels add blocks in another
order, so with the default kernels a `--gpu` run differs in the last float digits, exactly as AVX2 differs from SSE; the test requires the
GPU to be no further from AVX2 than the scalar kernel is. It also checks that small batches stay on the CPU and that `--gpu-mb 0` still
gives the same output.

**Fast, measured here** (GeForce MX550, 2 GB; i5-1235U, 12 threads; 6 layers at the real Qwen3.6-35B-A3B dimensions with random weights,
cache 1.5 GB, SSD reads direct, 512-token prompt in chunks of 256, two runs each):

| | prefill |
|---|---|
| CPU (AVX2) | 36.4 and 41.0 tok/s |
| `--gpu` | 82.4 and 96.7 tok/s (**about 2.3x**), 74 dense and 9,183 expert products on the card, 0 left to the CPU |

A single 2048 x 2048 product for 512 tokens takes 3.5 ms on the card (about 600 GMAC/s, copies included) against about 35 GMAC/s for the CPU
kernels. A first one-thread-per-output kernel reached only 8 to 11 GMAC/s; tiling in shared memory (64 x 64 outputs per block, 4 x 4 per
thread) made it 50 times faster and still bit-exact.

**Limits, stated plainly:** NVIDIA only, one card. The benchmark pack has random weights and a quarter of the real model's depth, so its
routing is more random than a real model's and the absolute speed of a full model is not measured; the 2.3x is for this arrangement
(prompt reading, 256-token chunks). Gains shrink when the SSD is the limit (a cold cache, a slow drive) because the card then waits for blocks;
they also need chunks of 16 or more tokens, so short prompts and generation are unchanged. The per-token attention and DeltaNet recurrences are
still CPU-bound and are the next thing the profile will show. Not yet measured on the real 35B model (needs about 4.5 GB of free RAM).

## Housekeeping (2026-12-01)
Deleted to free 132 GB: the six `d4-*` study packs (their results are in docs/results/phase1/), `models/sim` (the 8-layer stress-test packs; `scripts/stress_engine.sh` needs them rebuilt from the original model), `calib/acts` (activation dumps; rebuild with `calib/build_calib.py` and `--dump-acts`), and the scratch `work/` tooling (Playwright, virtualenv, copies of the v0.7 engine). Kept: the two release packs, `v07-equivalent` (baseline for the Phase 2 old-versus-new comparison), the original Qwen3.6-35B-A3B download, and the small inputs in `work/` and `calib/` (`compare_v07.sh` needs a v0.7 engine build again in `work/v07`).
