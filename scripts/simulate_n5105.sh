#!/bin/sh
# Run the engine the way an Intel N5105 would be limited, as far as another CPU can imitate it:
#   - 4 cores (taskset; on a hybrid CPU pick 4 efficiency cores, see lscpu -e), 4 threads
#   - SSE-only kernels (MOE_SIMD=sse): the N5105 has no AVX2
#   - the engine's RAM cap, plus a hard memory limit of the same size (cgroup MemoryMax) like `docker --memory`
#   - optionally the SSD link speed: SSD_MBPS=890 limits reads to 0.89 GB/s, what the N5105's NVMe slots get
#     (PCIe 3.0 x1); needs root and systemd (cgroup v2 io controller)
#
#   sh scripts/simulate_n5105.sh PACK [extra engine options...]
#   CORES=4-7 RAM_GB=4.5 SSD_MBPS=890 NEW=128 sh scripts/simulate_n5105.sh models/packs/x.moe --tokenizer tok.json --bench-prompt 512 --bench-text trace/corpus.txt
#
# The heat guard is switched off (a laptop pausing at 90 C would hide the numbers; pass --max-cpu-temp 90 to turn it on).
# What it does NOT imitate: the N5105's slower cores (a Gracemont E-core is faster per clock than its Tremont
# core), its memory speed and its heat. Compare configurations with each other (for example 8-bit against
# 4-bit dense) and calibrate with known N5105 numbers; do not read the absolute tokens per second as N5105 speed.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PACK=$1; shift
CORES=${CORES:-4-7}
RAM_GB=${RAM_GB:-1.9}
PROMPT=${PROMPT:-$ROOT/work/prompt128.ids}
NEW=${NEW:-40}
DEV=${SSD_DEV:-$(lsblk -no PKNAME "$(df --output=source "$ROOT" | tail -1)" 2>/dev/null | head -1)}
ENGINE="${ENGINE_BIN:-$ROOT/engine/target/release/moe-engine}"
if [ -n "${SSD_MBPS:-}" ]; then
  MEM_MB=$(awk "BEGIN{printf \"%d\", ($RAM_GB+0.4)*1024}")
  systemd-run --scope -q -p "IOReadBandwidthMax=/dev/${DEV:-nvme0n1} ${SSD_MBPS}M" -p "MemoryMax=${MEM_MB}M" -p MemorySwapMax=0 \
    taskset -c "$CORES" env MOE_SIMD=sse "$ENGINE" --pack "$PACK" --prompt-file "$PROMPT" --max-new "$NEW" \
    --threads 4 --ram-gb "$RAM_GB" --max-cpu-temp 0 --max-ssd-temp 0 "$@" 2>&1
else
  taskset -c "$CORES" env MOE_SIMD=sse "$ENGINE" --pack "$PACK" --prompt-file "$PROMPT" --max-new "$NEW" \
    --threads 4 --ram-gb "$RAM_GB" --max-cpu-temp 0 --max-ssd-temp 0 "$@" 2>&1
fi | grep -E "^(RAM|prefill|decode time|decode per|expert blocks|heat|error|note|Killed)" | cut -c1-250
