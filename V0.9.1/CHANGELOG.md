# V0.9.1 — changes beyond the v0.8 release

Three things in one release: **a faster, smaller model pack** (4-bit weights chosen with GPTQ), **saved conversations** (coming
back to a chat takes seconds instead of minutes), and a round of correctness fixes found on the way. Measurements, with the
exact commands and raw outputs, are in [../docs/PHASE1.md](../docs/PHASE1.md) and [../docs/PHASE2.md](../docs/PHASE2.md);
[../docs/results/](../docs/results/) has the raw files.

**Read this first: nothing here has been measured on a real Intel N5105.** Every speed number below was measured on a laptop
(AVX2, 12 threads), or on that laptop made to behave like an N5105 (`scripts/simulate_n5105.sh`). The N5105 numbers are
estimates (about 2.9 to 3.4 tokens/s for the fast pack, against 2.39 measured for v0.7). `docker/n5105-test/` is a ready kit to
measure them on a real NAS.

## New

- **Saved conversations (`--state-dir DIR`).** When the server moves from one conversation to another, the conversation it
  leaves is saved to the SSD and loaded again when you come back. On a 1,563-token chat with the real Qwen3.6-35B-A3B, coming
  back took **3.9 s instead of 207 s** (53 times faster), with identical answers and no extra RAM. Cost: about 164 MB of SSD
  per saved conversation, **off by default** because it is the first thing the engine writes to your drive. `--state-max-gb`
  limits the disk used (default 20). The files are private (0600/0700) but not encrypted; they contain your chats. Also
  `--save-state` / `--load-state` for one-shot runs. Details and limits: [../docs/PHASE2.md](../docs/PHASE2.md).
- **Two release packs for Qwen3.6-35B-A3B**: *fast* (`convert.py --preset fast`: 4-bit attention, DeltaNet and output head,
  8-bit shared experts) and *quality* (all 8-bit). Fast pack against a pack made the v0.7 way, same engine, N5105 simulated:
  generation 2.77 to 3.97 tokens/s (+43%), prompt reading 6.44 to 7.40; perplexity pooled over two texts 1.1% better
  (95% interval 2.2% better to 0.07% better).
- **GPTQ quantizer** (`convert.py --quant gptq --calib DIR`, calibration activations recorded with the engine's
  `--dump-acts`): the 4-bit dense weights are rounded so that the layer's *output* on real inputs stays close, instead of each
  weight on its own. Held-out output error 44% lower on 13 real tensors; perplexity 2.4% lower than plain rounding (pooled,
  95% interval 3.8% to 1.1%).
- **Better default 4-bit scale rule** (`--quant search`): each block's scale by least squared error, never worse than the old
  rule. The converter reads big tensors in slices and needs well under 1 GB of RAM (byte-identical output).
- **Automatic RAM cap**: without `--ram-gb`, the cap is the machine's free memory (or the container's limit, not counting
  reclaimable file cache) minus 0.8 GB, at most 7 GB. The old fixed 7 GB meant swapping on an 8 GB machine.
- **`docker/n5105-test/`**: fetch, verify and benchmark the release packs on a real NAS through Portainer.

## Fixed

- **A crash that had no explanation.** The expert cache sorted experts by a key (`store.is_ready`) that other threads change
  while sorting; Rust's sort aborts when it notices (signal 6). Found with the first real-model measurements, fixed, with a
  test (`test_ready_sort.py`) that fails on the old code.
- **Presence penalty** was applied per occurrence of a token (a frequency penalty); now once per distinct token.
- **Heat guard** also runs between layers while a prompt is read (it only ran after a whole 512-token batch).
- **The converter did not read `chat_template.jinja`**, where Qwen3.6 keeps its template, so Qwen3.6 would have been marked
  `no_think=1`. A `tokenizer_config.json` with no template and no template file still means "no thinking", as in v0.8.
- **Saved states are tied to the exact pack**: the fingerprint includes a hash of the pack's content, so a pack of the same size
  made another way can no longer load someone else's state.
- **A cut-short or failed read could leave a half-written DeltaNet state behind** (found in review). `Model::reset` now clears
  everything itself, and error paths and failed state loads call it; before, a fresh conversation that failed in its first chunk,
  or a state file that ended early, left a corrupt state for the next conversation, which then failed or answered wrongly until
  the server restarted.
- **A stale DeltaNet snapshot could outlive its conversation** (found in review): after a cancelled or failed read, a later
  message could restore the previous conversation's recurrent state next to the wrong KV rows (silently wrong output, and it
  could be saved with `--state-dir`). Starting over now drops the snapshot.
- **The answers log is per model.** `answers.log` (the exact tokens of earlier answers, so a history re-renders the same) was
  shared by every pack in one `--state-dir`; it is now `answers-<fingerprint>.log`, so another model's tokens are never used.
  An old `answers.log` is simply ignored and can be deleted.
- **Automatic RAM cap in containers** no longer counts reclaimable page cache as used (after verifying 42 GB of packs the cap
  could come out near zero).
- **`--load-state`** counts the loaded conversation against `--max-context` (it only counted the prompt).
- **GPTQ no longer throws away the weights of an input channel that was silent on the calibration text.** They are kept and
  rounded like the others, without error correction. Output is byte-identical for matrices without such a channel.
  *The released fast pack was built before this fix; it is unaffected unless one of its tensors had an exactly silent channel,
  which cannot be re-checked without rebuilding the calibration data.*
- Test kit: `docker/n5105-test/run.sh` recovers from a damaged download (the bad file is deleted; before, every later run
  stopped at HTTP 416) and refuses a `SHA256SUMS` that lacks a file's line.

## Tests

The fixes found in review each come with a regression test. For the half-written state, the stale snapshot, the `--load-state` limit,
the per-model answers log and the `run.sh` recovery, the new tests were run against the old code and failed there. New or rewritten: `test_state.py`,
`test_state_server.py`, `test_state_soak.py` (saved conversations, damaged and foreign files, restarts), `test_ready_sort.py`,
`test_quant.py`, `test_convert_calib.py`, `test_convert_meta.py`, `test_convert_stream.py`, `reference_check.py` (the engine against
a reference implementation, judged by the median of several random models and proven by deliberate bugs in
`mutation_check.py`), `scripts/test_n5105_run.sh`, and Rust unit tests for the state files and the RAM plan.
`MOE_SIMD=sse` forces the SSE kernels so the N5105 path can be tested on a CPU with AVX2.

## Not done in v0.9.1 (later work: [../V0.9.2/CHANGELOG.md](../V0.9.2/CHANGELOG.md); see the Phase plan in [../docs/PHASE2.md](../docs/PHASE2.md))

Batched prompt reading (about +25%), output-head candidate pruning, fusing the DeltaNet passes, a smarter expert cache, Windows
support, and a measurement on a real N5105.
