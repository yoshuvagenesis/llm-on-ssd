# Phase 2: saved conversations, and the crash found on the way (released in v0.9.1)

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

Batched prompt reading (about +25%), output-head candidate pruning, fusing the DeltaNet passes, a smarter expert cache, Windows support (see the Phase plan). The N5105 numbers above need a real N5105.

## Housekeeping (2026-12-01)
Deleted to free 132 GB: the six `d4-*` study packs (their results are in docs/results/phase1/), `models/sim` (the 8-layer stress-test packs; `scripts/stress_engine.sh` needs them rebuilt from the original model), `calib/acts` (activation dumps; rebuild with `calib/build_calib.py` and `--dump-acts`), and the scratch `work/` tooling (Playwright, virtualenv, copies of the v0.7 engine). Kept: the two release packs, `v07-equivalent` (baseline for the Phase 2 old-versus-new comparison), the original Qwen3.6-35B-A3B download, and the small inputs in `work/` and `calib/` (`compare_v07.sh` needs a v0.7 engine build again in `work/v07`).
