#!/bin/sh
# Runs inside the test container: get the packs (once), check them, run the benchmark, print everything.
#   PACK_SERVER  http://<machine with the packs>:8000   (empty = the packs are already in /data)
#   DATA         where the packs live (the volume), default /data
#   BENCH_TOKENS / NEW_TOKENS / RAM_GB   as in scripts/n5105_benchmark.sh (defaults: 512, 128, 7)
#   NO_BENCH=1   only fetch and verify
set -u
DATA=${DATA:-/data}
SERVER=${PACK_SERVER:-}
ENGINE=${ENGINE:-/usr/local/bin/moe-engine}
KIT=${KIT:-/kit}          # where trace/corpus.txt and the benchmark script are (for testing this script outside the container)
BENCH_SCRIPT=${BENCH_SCRIPT:-$KIT/n5105_benchmark.sh}
FILES="qwen3.6-35b-a3b-fast.moe qwen3.6-35b-a3b-quality.moe tokenizer-qwen3.6.json"
mkdir -p "$DATA"
echo "== container: memory limit $(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null), $(nproc) cores, free space in $DATA: $(df -h "$DATA" | tail -1 | awk '{print $4}')"

verify() {
  [ -f "$DATA/SHA256SUMS" ] || return 1
  for f in $FILES; do
    [ -f "$DATA/$f" ] || return 1
    # SHA256SUMS must say what to expect for every file: a missing line must not count as "checked"
    grep -qE "^[0-9a-f]{64} [ *]$f\$" "$DATA/SHA256SUMS" || { echo "SHA256SUMS has no line for $f" > "$DATA/.verify.log"; return 1; }
  done
  ( cd "$DATA" && for f in $FILES; do grep -E "^[0-9a-f]{64} [ *]$f\$" SHA256SUMS; done | sha256sum -c - ) > "$DATA/.verify.log" 2>&1
}

if verify; then
  echo "== packs already in $DATA and their checksums match"
else
  [ -n "$SERVER" ] || {
    if [ -s "$DATA/.verify.log" ]; then cat "$DATA/.verify.log"; echo "ERROR: the packs in $DATA do not match their checksums (or lack one) and PACK_SERVER is empty: nothing to fetch from"
    else echo "ERROR: the packs are not in $DATA and PACK_SERVER is empty"; fi
    exit 1
  }
  rm -f "$DATA/SHA256SUMS"   # always the current list: a leftover copy would be "resumed", not replaced
  for f in SHA256SUMS $FILES; do
    echo "== fetching $f from $SERVER (resumes by itself if interrupted)"
    n=0
    until curl -fL -C - --retry 3 --retry-delay 5 -o "$DATA/$f" "$SERVER/$f"; do
      n=$((n + 1)); [ $n -ge 20 ] && { echo "ERROR: could not fetch $f"; exit 1; }
      echo "   retrying ($n)"; sleep 10
    done
  done
  echo "== checking checksums (reads 42 GB, a minute or two)"
  verify || {
    cat "$DATA/.verify.log"
    # a file that fails its checksum is removed, so that the next run fetches it again (curl cannot "resume" a file that is
    # already complete: the server answers 416 and the script used to give up after 20 retries, leaving the volume stuck)
    for f in $FILES; do
      if grep -qF "$f: FAILED" "$DATA/.verify.log"; then rm -f "$DATA/$f"; echo "   removed the damaged $f"; fi
    done
    echo "ERROR: checksum mismatch or missing checksum, nothing was benchmarked (damaged files were removed: run again to fetch them)"
    exit 1
  }
  cat "$DATA/.verify.log"
fi
[ "${NO_BENCH:-}" = 1 ] && { echo "== NO_BENCH set: done"; exit 0; }

cd "$KIT" && sh "$BENCH_SCRIPT" "$DATA" "$ENGINE"
mkdir -p "$DATA/results" && cp n5105_results_*.txt "$DATA/results/" 2>/dev/null
echo
echo "== DONE. Copy the text above (Portainer: Containers > moe-n5105-test > Logs) and send it back."
echo "== To remove everything without a trace, follow the 'Clean up' part of docker/n5105-test/README.md"
