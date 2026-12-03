#!/bin/sh
# Stage the Qwen3.6-35B-A3B release files in release/qwen3.6-35b-a3b/ and write SHA256SUMS.
#   sh release/make_release.sh
# Uses symbolic links for the two big packs (no 40 GB copy), copies the small files, then checksums everything
# (this reads about 42 GB, a few minutes). Nothing is uploaded; see the end of MODEL_CARD.md for how to publish.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="$ROOT/release/qwen3.6-35b-a3b"
mkdir -p "$OUT"
ln -sfn "$ROOT/models/packs/qwen3.6-35b-a3b-fast-gptq.moe" "$OUT/qwen3.6-35b-a3b-fast.moe"
ln -sfn "$ROOT/models/packs/qwen3.6-35b-a3b-d8-search.moe" "$OUT/qwen3.6-35b-a3b-quality.moe"
cp "$ROOT/models/Qwen3.6-35B-A3B/tokenizer.json" "$OUT/tokenizer-qwen3.6.json"
cp "$ROOT/models/Qwen3.6-35B-A3B/LICENSE" "$OUT/LICENSE-Qwen3.6-Apache-2.0.txt"
cp "$ROOT/release/MODEL_CARD.md" "$OUT/README.md"
( cd "$OUT" && sha256sum qwen3.6-35b-a3b-fast.moe qwen3.6-35b-a3b-quality.moe tokenizer-qwen3.6.json LICENSE-Qwen3.6-Apache-2.0.txt README.md > SHA256SUMS )
echo "staged in $OUT:"; ls -lL "$OUT" | awk '{print $5, $9}'; cat "$OUT/SHA256SUMS"
