#!/bin/sh
# Re-measure perplexity of the real packs on a DIFFERENT slice of text (the last 24,000 characters of
# trace/corpus.txt, which the first measurement did not use), to see whether a ranking holds up or was luck.
#   sh scripts/ppl_second_text.sh        -> docs/results/phase1/perplexity_second_text.txt
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/logs"   # full logs of every run (git-ignored)
MODEL="$ROOT/models/Qwen3.6-35B-A3B"; PACKS="$ROOT/models/packs"
OUT="$ROOT/docs/results/phase1/perplexity_second_text.txt"
python3 -c "t=open('$ROOT/trace/corpus.txt',encoding='utf-8').read(); open('$ROOT/work/corpus_tail.txt','w',encoding='utf-8').write(t[-24000:])"
echo "Perplexity on the last 24,000 characters of trace/corpus.txt (first 4096 tokens of that slice), AVX2 kernels, $(date)" > "$OUT"
for p in d4-search d4-q8attn d4-q8shared d4-q8delta d8-search; do
  res=$("$ROOT/engine/target/release/moe-engine" --pack "$PACKS/qwen3.6-35b-a3b-$p.moe" --tokenizer "$MODEL/tokenizer.json" \
        --perplexity "$ROOT/work/corpus_tail.txt" --max-tokens 4096 --max-context 4096 --ram-gb 3.0 2>&1 | tee "$ROOT/logs/ppl_$p.full.log" | grep -E "^perplexity|^error" || echo "no result")
  echo "$p: $res" | tee -a "$OUT"
done
echo "done $(date)" >> "$OUT"
