#!/bin/sh
# v0.7 against the current work, measured the same way on this machine.
#   A  v0.7 engine (built from git commit a201044) + a pack made the v0.7 way (8-bit dense, original scale rule)
#   B  current engine + the same pack            (what the engine changes alone do)
#   C  current engine + the release 'fast' pack  (engine + new quantizer + 4-bit dense)
# Speed: simulated N5105 (scripts/simulate_n5105.sh: 4 efficiency cores, SSE only, SSD 890 MB/s, RAM cap 4.5 GB), 512-token prompt, 128 new tokens.
# Quality: perplexity of the v0.7-way pack on the two text slices, with per-token files for a paired comparison with the fast pack.
#   sh scripts/compare_v07.sh      -> docs/results/phase1/compare_v07.txt
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="$ROOT/docs/results/phase1/compare_v07.txt"; NLL="$ROOT/docs/results/phase1/nll"
V07="$ROOT/work/v07/engine/target/release/moe-engine"; NOW="$ROOT/engine/target/release/moe-engine"
OLD="$ROOT/models/packs/qwen3.6-35b-a3b-v07-equivalent.moe"; FAST="$ROOT/release/qwen3.6-35b-a3b/qwen3.6-35b-a3b-fast.moe"
MODEL="$ROOT/models/Qwen3.6-35B-A3B"
echo "v0.7 against the current work, $(date)" > "$OUT"
run() { # label engine pack
  echo "" >> "$OUT"; echo "== $1" >> "$OUT"
  ENGINE_BIN=$2 SSD_MBPS=890 RAM_GB=4.5 NEW=128 sh "$ROOT/scripts/simulate_n5105.sh" "$3" --tokenizer "$MODEL/tokenizer.json" \
    --bench-prompt 512 --bench-text "$ROOT/trace/corpus.txt" 2>&1 | grep -E "^(RAM \(|prefill|decode time)" | cut -c1-210 >> "$OUT"
}
run "A: v0.7 engine, v0.7-way pack (8-bit dense)" "$V07" "$OLD"
run "B: current engine, the same pack" "$NOW" "$OLD"
run "C: current engine, release fast pack" "$NOW" "$FAST"
mkdir -p "$NLL"
python3 -c "t=open('$ROOT/trace/corpus.txt',encoding='utf-8').read(); open('$ROOT/work/corpus_tail.txt','w',encoding='utf-8').write(t[-24000:])"
for text in first second; do
  file="$ROOT/trace/corpus.txt"; [ $text = second ] && file="$ROOT/work/corpus_tail.txt"
  "$NOW" --pack "$OLD" --tokenizer "$MODEL/tokenizer.json" --perplexity "$file" --max-tokens 4096 --max-context 4096 --ram-gb 3.6 \
    --nll-out "$NLL/v07pack_${text}.nll" 2>&1 | grep -E "^perplexity" | sed "s/^/v0.7-way pack, $text text: /" >> "$OUT" || true
done
echo "" >> "$OUT"
for text in first second; do
  echo "== paired: v0.7-way pack (A) against release fast pack (B), $text text" >> "$OUT"
  python3 "$ROOT/engine/tools/compare_ppl.py" "$NLL/v07pack_${text}.nll" "$NLL/gptq_${text}_new.nll" >> "$OUT"
done
echo "done $(date)" >> "$OUT"
