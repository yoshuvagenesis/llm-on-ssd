#!/bin/bash
# Hunt for rare engine crashes: run the engine many times on the small 8-layer packs (models/sim/) with random
# settings (threads, reader threads, cache size down to none, prompt batch, --refine, kernels) and keep the full
# output of any run that does not exit cleanly. Two long perplexity runs on the real model once ended with
# "Aborted (core dumped)" and could not be reproduced; short runs with many different settings try to provoke the
# same fault faster.
#
#   bash scripts/stress_engine.sh [runs]            (about 5 seconds per run)
# Failures: logs/stress_fail_<n>.log; summary line at the end.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/logs"   # full logs of every run (git-ignored)
RUNS=${1:-200}
ENGINE="$ROOT/engine/target/release/moe-engine"
PACKS=("$ROOT/models/sim/q36_8layers_q8.moe" "$ROOT/models/sim/q36_8layers_q4b.moe")
PROMPT="$ROOT/work/prompt24.ids"
fails=0
for i in $(seq 1 "$RUNS"); do
  pack=${PACKS[$((RANDOM % 2))]}
  threads=$((1 + RANDOM % 12)); io=$((1 + RANDOM % 4))
  caches=(0 0.05 0.3 0.8); cache=${caches[$((RANDOM % 4))]}
  batches=(1 4 64 512); batch=${batches[$((RANDOM % 4))]}
  extra=(); [ $((RANDOM % 3)) = 0 ] && extra+=(--refine); [ $((RANDOM % 4)) = 0 ] && extra+=(--buffered)
  simd=""; [ $((RANDOM % 3)) = 0 ] && simd=sse
  args=(--pack "$pack" --prompt-file "$PROMPT" --max-new 12 --threads "$threads" --io-threads "$io" --cache-gb "$cache" --prefill-batch "$batch" --ram-gb 2.2 "${extra[@]}")
  out=$(MOE_SIMD=$simd timeout 180 "$ENGINE" "${args[@]}" 2>&1 >/dev/null); code=$?
  if [ $code -ne 0 ] || echo "$out" | grep -qiE "panicked|fatal|abort"; then
    fails=$((fails + 1))
    { echo "run $i exit $code MOE_SIMD=$simd args: ${args[*]}"; echo "$out"; } > "$ROOT/logs/stress_fail_$i.log"
  fi
  echo "run $i/$RUNS threads=$threads io=$io cache=$cache batch=$batch simd=${simd:-avx2} ${extra[*]:-} -> exit $code" >> "$ROOT/logs/stress.log"
done
echo "stress finished: $RUNS runs, $fails failed (see logs/stress_fail_*.log)" | tee -a "$ROOT/logs/stress.log"
