#!/bin/sh
# A/B test of the converter's scale rule on the real model: convert Qwen3.6-35B-A3B twice (4-bit experts
# and 4-bit attention/output head, once with --quant absmax and once with --quant search), then measure
# perplexity of each pack on trace/corpus.txt. Lower perplexity = closer to the original model.
#
#   sh scripts/ab_quant_test.sh [max-tokens] [ram-gb]      (needs about 45 GB of free disk; hours of CPU)
#
# Results: docs/results/phase1/ab_quant_perplexity.txt. Existing packs are reused, so it can be re-run.
# Uses the 4-bit dense format (q4b) because the 8-bit one needs more RAM than a small machine has free.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODEL="$ROOT/models/Qwen3.6-35B-A3B"
PACKS="$ROOT/models/packs"
TOKENS=${1:-4096}
RAM=${2:-2.2}
OUT="$ROOT/docs/results/phase1/ab_quant_perplexity.txt"
mkdir -p "$PACKS"
ENGINE="$ROOT/engine/target/release/moe-engine"
[ -x "$ENGINE" ] || (cd "$ROOT/engine" && cargo build --release)
{
  echo "A/B of --quant on Qwen3.6-35B-A3B, 4-bit experts + 4-bit dense (q4b), $(date)"
  echo "perplexity on trace/corpus.txt, first $TOKENS tokens, engine kernels: ${MOE_SIMD:-default}"
} > "$OUT"
for q in absmax search; do
  pack="$PACKS/qwen3.6-35b-a3b-d4-$q.moe"
  if [ ! -f "$pack.done" ]; then
    echo "== converting ($q) $(date)"
    rm -f "$pack"
    nice -n 10 python3 "$ROOT/engine/tools/convert.py" --model "$MODEL" --out "$pack" --dense-fmt q4b --quant "$q"
    touch "$pack.done"
  fi
done
for q in absmax search; do
  pack="$PACKS/qwen3.6-35b-a3b-d4-$q.moe"
  echo "== perplexity ($q) $(date)"
  line=$("$ENGINE" --pack "$pack" --tokenizer "$MODEL/tokenizer.json" --perplexity "$ROOT/trace/corpus.txt" \
        --max-tokens "$TOKENS" --max-context "$TOKENS" --ram-gb "$RAM" 2>&1 | grep -E "^perplexity|error" || true)
  echo "$q: $line" | tee -a "$OUT"
done
echo "done $(date)" >> "$OUT"
