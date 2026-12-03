#!/bin/sh
# Benchmark the two release packs on a real machine (the N5105 NAS) and write one text file to send back.
#
#   sh scripts/n5105_benchmark.sh /path/to/folder-with-the-packs [path/to/moe-engine]
#
# The folder needs qwen3.6-35b-a3b-fast.moe, qwen3.6-35b-a3b-quality.moe and tokenizer-qwen3.6.json (the release files).
# Run it from the repository folder (it reads trace/corpus.txt), as root if you can (it then empties the OS file cache before each
# run so every run starts cold, as in docs/RESULTS.md), and keep the machine otherwise idle. About 10 minutes per pack on an N5105.
# Same method as docs/RESULTS.md: a 512-token prompt, then 128 generated tokens, RAM cap 7 GB. Output: n5105_results_<date>.txt
# BENCH_TOKENS and NEW_TOKENS can be lowered for a quick test of the script itself.
set -u
DIR=${1:?usage: sh scripts/n5105_benchmark.sh /folder/with/the/packs [engine]}
ENGINE=${2:-engine/target/release/moe-engine}
BENCH=${BENCH_TOKENS:-512}; NEW=${NEW_TOKENS:-128}; RAM=${RAM_GB:-7}
OUT="n5105_results_$(date +%Y%m%d_%H%M%S).txt"
[ -x "$ENGINE" ] || { echo "engine not found at $ENGINE (build it: cd engine && cargo build --release)"; exit 1; }
for f in qwen3.6-35b-a3b-fast.moe qwen3.6-35b-a3b-quality.moe tokenizer-qwen3.6.json; do
  [ -f "$DIR/$f" ] || { echo "missing $DIR/$f"; exit 1; }
done
{
  echo "== machine"
  grep -m1 "model name" /proc/cpuinfo || true
  echo "cores: $(nproc)   RAM: $(awk '/MemTotal/ {printf "%.1f GB", $2/1e6}' /proc/meminfo) total, $(awk '/MemAvailable/ {printf "%.1f GB", $2/1e6}' /proc/meminfo) available"
  echo "kernel: $(uname -r)   engine: $ENGINE ($(ls -l "$ENGINE" | awk '{print $5}') bytes)"
  for d in /sys/class/nvme/nvme*; do
    [ -e "$d" ] || continue
    echo "$(basename "$d"): $(cat "$d/model" 2>/dev/null | xargs) | link $(cat "$d/device/current_link_speed" 2>/dev/null) x$(cat "$d/device/current_link_width" 2>/dev/null)"
  done
  echo "pack folder is on: $(df -T "$DIR" | tail -1 | awk '{print $2, $1}')"
  echo "settings: prompt $BENCH tokens, $NEW generated tokens, --ram-gb $RAM, 4 threads unless the machine has fewer cores"
} | tee "$OUT"
for pack in fast quality; do
  echo "" | tee -a "$OUT"; echo "== $pack pack" | tee -a "$OUT"
  sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || echo "(could not empty the file cache: not root; the first read of each file may be faster than a cold start)" | tee -a "$OUT"
  "$ENGINE" --pack "$DIR/qwen3.6-35b-a3b-$pack.moe" --tokenizer "$DIR/tokenizer-qwen3.6.json" \
    --bench-prompt "$BENCH" --bench-text trace/corpus.txt --max-new "$NEW" --ram-gb "$RAM" 2>&1 \
    | grep -E "^(model|RAM|prefill|decode|expert blocks|heat|SSD:|error|note)" | cut -c1-260 | tee -a "$OUT"
done
echo "" | tee -a "$OUT"; echo "Send $OUT back (it contains no personal data: CPU model, RAM size, drive model and the speed lines)." | tee -a "$OUT"
