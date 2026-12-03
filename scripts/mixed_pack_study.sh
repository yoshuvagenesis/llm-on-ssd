#!/bin/sh
# Which dense tensors make the 4-bit pack lose quality? Convert Qwen3.6-35B-A3B with 4-bit dense weights except
# ONE group kept at 8-bit (output head / attention / DeltaNet projections / shared experts) and measure
# perplexity of each pack on trace/corpus.txt. Compare with all-4-bit (3.260) and all-8-bit (3.068).
#
#   sh scripts/mixed_pack_study.sh [max-tokens] [ram-gb]          (about 20 minutes per variant, 20 GB disk each)
# Results: docs/results/phase1/mixed_pack_study.txt. Packs are kept in models/packs/ (delete them to free space).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/logs"   # full logs of every run (git-ignored)
MODEL="$ROOT/models/Qwen3.6-35B-A3B"; PACKS="$ROOT/models/packs"
TOKENS=${1:-4096}; RAM=${2:-3.0}
OUT="$ROOT/docs/results/phase1/mixed_pack_study.txt"
ENGINE="$ROOT/engine/target/release/moe-engine"
{
  echo "4-bit dense weights except one group at 8-bit; 4-bit experts (scale rule: search); perplexity on trace/corpus.txt, $TOKENS tokens"
  echo "reference rows: all 4-bit 3.260, all 8-bit 3.068 (perplexity_dense8_vs_dense4.txt)"
} > "$OUT"
for g in head shared attn delta; do
  pack="$PACKS/qwen3.6-35b-a3b-d4-q8$g.moe"
  if [ ! -f "$pack.done" ]; then
    rm -f "$pack"
    nice -n 10 python3 "$ROOT/engine/tools/convert.py" --model "$MODEL" --out "$pack" --dense-fmt q4b --q8 "$g" --quant search > "$ROOT/logs/convert_q8$g.log" 2>&1
    touch "$pack.done"
  fi
  res=$("$ENGINE" --pack "$pack" --tokenizer "$MODEL/tokenizer.json" --perplexity "$ROOT/trace/corpus.txt" --max-tokens "$TOKENS" \
        --max-context "$TOKENS" --ram-gb "$RAM" 2>&1 | tee "$ROOT/logs/ppl_$(basename "$pack" .moe).full.log" | grep -E "^RAM \(|^perplexity|^error" | sed -E 's/ \+ expert cache.*//' || true)
  echo "8-bit group: $g | $res" | tee -a "$OUT"
done
echo "done $(date)" >> "$OUT"
