#!/bin/sh
# Make the small build bundle to upload to Portainer (Images > Build a new image > Upload): release/n5105-test-bundle.tar.gz
#   sh scripts/make_n5105_test_bundle.sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="$ROOT/release/n5105-test-bundle.tar.gz"
mkdir -p "$ROOT/release"
tmp=$(mktemp -d)
mkdir -p "$tmp/engine" "$tmp/trace" "$tmp/scripts" "$tmp/docker/n5105-test"
cp "$ROOT/engine/Cargo.toml" "$ROOT/engine/Cargo.lock" "$tmp/engine/"
cp -r "$ROOT/engine/src" "$tmp/engine/src"
cp "$ROOT/trace/corpus.txt" "$tmp/trace/"
cp "$ROOT/scripts/n5105_benchmark.sh" "$tmp/scripts/"
cp "$ROOT/docker/n5105-test/run.sh" "$tmp/docker/n5105-test/"
cp "$ROOT/docker/n5105-test/Dockerfile" "$tmp/Dockerfile"
tar -czf "$OUT" -C "$tmp" .
rm -rf "$tmp"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"; tar -tzf "$OUT" | head -20
