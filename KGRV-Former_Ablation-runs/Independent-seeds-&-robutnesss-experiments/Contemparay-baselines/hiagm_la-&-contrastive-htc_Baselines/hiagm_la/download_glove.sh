#!/usr/bin/env bash
set -euo pipefail
DEST="${1:-resources}"
mkdir -p "$DEST"
ZIP="$DEST/glove.6B.zip"
TARGET="$DEST/glove.6B.300d.txt"
if [[ -s "$TARGET" ]]; then
  echo "Found $TARGET; skipping download."
  exit 0
fi
if [[ ! -s "$ZIP" ]]; then
  echo "Downloading Stanford GloVe 6B vectors (~822 MB)..."
  wget -c "https://nlp.stanford.edu/data/glove.6B.zip" -O "$ZIP"
fi
unzip -o "$ZIP" "glove.6B.300d.txt" -d "$DEST"
test -s "$TARGET"
echo "Ready: $TARGET"
