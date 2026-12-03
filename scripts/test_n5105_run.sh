#!/bin/sh
# Tests docker/n5105-test/run.sh (the fetch-and-verify part) with small fake packs served over local HTTP. No engine needed.
#   sh scripts/test_n5105_run.sh        # ends with "N5105 RUN.SH TEST PASSED"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
RUN=${RUN_SH:-$ROOT/docker/n5105-test/run.sh}
T=$(mktemp -d); SRV=$T/server; DATA=$T/data; PORT=${PORT:-18931}; FAILS=0
mkdir -p "$SRV"
cleanup() { [ -n "${HTTP_PID:-}" ] && kill "$HTTP_PID" 2>/dev/null; rm -rf "$T"; }
trap cleanup EXIT
check() { if [ "$2" = 0 ]; then echo "   OK   $1"; else echo "   FAIL $1"; FAILS=$((FAILS + 1)); fi; }

for f in qwen3.6-35b-a3b-fast.moe qwen3.6-35b-a3b-quality.moe tokenizer-qwen3.6.json; do head -c 200000 /dev/urandom > "$SRV/$f"; done
( cd "$SRV" && sha256sum qwen3.6-35b-a3b-fast.moe qwen3.6-35b-a3b-quality.moe tokenizer-qwen3.6.json > SHA256SUMS )
cp "$SRV/qwen3.6-35b-a3b-quality.moe" "$T/good-quality.moe"
python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$SRV" > /dev/null 2>&1 &
HTTP_PID=$!
sleep 1
run() { DATA=$DATA PACK_SERVER=http://127.0.0.1:$PORT NO_BENCH=1 sh "$RUN" > "$T/out.txt" 2>&1; }

# 1. a clean fetch passes
run; check "a clean download is verified" $?

# 2. a damaged download (the server serves a file that does not match SHA256SUMS): refused, the damaged file removed ...
rm -rf "$DATA"
head -c 200000 /dev/urandom > "$SRV/qwen3.6-35b-a3b-quality.moe"
run; check "a download that fails its checksum is refused" $([ $? -ne 0 ] && grep -q "checksum mismatch" "$T/out.txt" && echo 0 || echo 1)
[ ! -e "$DATA/qwen3.6-35b-a3b-quality.moe" ]; check "...and the damaged file is removed (so it can be fetched again)" $?
[ -e "$DATA/qwen3.6-35b-a3b-fast.moe" ]; check "...while the good files are kept" $?
# ... and once the server serves the right file the next run recovers by itself (it used to stop at HTTP 416 after 20 retries)
cp "$T/good-quality.moe" "$SRV/qwen3.6-35b-a3b-quality.moe"
run; check "the next run fetches the removed file again and verifies everything" $?

# 3. SHA256SUMS without a line for one of the files is not "verified"
rm -rf "$DATA"
grep -v "tokenizer" "$SRV/SHA256SUMS" > "$T/sums.tmp" && cp "$T/sums.tmp" "$SRV/SHA256SUMS"
run; check "a SHA256SUMS that lacks a file's line is refused" $([ $? -ne 0 ] && echo 0 || echo 1)

[ "$FAILS" = 0 ] && echo "N5105 RUN.SH TEST PASSED" || { echo "N5105 RUN.SH TEST FAILED ($FAILS)"; exit 1; }
