#!/bin/sh
# Measure two packs on the same two texts with per-token log-likelihoods, then compare them with a paired bootstrap.
#   sh scripts/ppl_pair.sh BASE.moe NEW.moe [label]       -> docs/results/phase1/ppl_pair_<label>.txt and nll/*.nll
# Texts: the start of trace/corpus.txt (4,096 tokens) and the last 24,000 characters of it (work/corpus_tail.txt).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/logs"   # full logs of every run (git-ignored)
BASE=$1; NEW=$2; LABEL=${3:-pair}
MODEL="$ROOT/models/Qwen3.6-35B-A3B"; ENGINE="$ROOT/engine/target/release/moe-engine"
OUT="$ROOT/docs/results/phase1/ppl_pair_$LABEL.txt"; NLL="$ROOT/docs/results/phase1/nll"
mkdir -p "$NLL"
python3 -c "t=open('$ROOT/trace/corpus.txt',encoding='utf-8').read(); open('$ROOT/work/corpus_tail.txt','w',encoding='utf-8').write(t[-24000:])"
echo "Paired perplexity comparison '$LABEL': base $(basename "$BASE") against new $(basename "$NEW"), 4,095 tokens per text, AVX2 kernels, $(date)" > "$OUT"
for text in first second; do
  file="$ROOT/trace/corpus.txt"; [ $text = second ] && file="$ROOT/work/corpus_tail.txt"
  for which in base new; do
    pack=$BASE; [ $which = new ] && pack=$NEW
    "$ENGINE" --pack "$pack" --tokenizer "$MODEL/tokenizer.json" --perplexity "$file" --max-tokens 4096 --max-context 4096 \
      --ram-gb 3.0 --nll-out "$NLL/${LABEL}_${text}_$which.nll" > "$ROOT/logs/ppl_pair_${LABEL}_${text}_$which.log" 2>&1 || echo "run failed: $text $which (see logs/)" >> "$OUT"
  done
  echo "" >> "$OUT"; echo "== $text text" >> "$OUT"
  python3 "$ROOT/engine/tools/compare_ppl.py" "$NLL/${LABEL}_${text}_base.nll" "$NLL/${LABEL}_${text}_new.nll" >> "$OUT" 2>&1 || true
done
echo "done $(date)" >> "$OUT"
cat "$OUT"
