#!/bin/bash
# Build the synthetic word-stream corpus (words.zarr) from Kaikki/Wiktextract and
# upload it. Reads the text corpus for word statistics, so run prepare_text.sh first.
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$REPO_ROOT"

OUT_DIR=${OUT_DIR:-$BUILD/multilingual_words}
TEXT_DATA_DIR=${TEXT_DATA_DIR:-$BUILD/multilingual_data}
TOTAL_BYTES=${TOTAL_BYTES:-2000000000}

$PY scripts/prepare_words_zarr.py \
  --text-data-dir "$TEXT_DATA_DIR" \
  --output-dir "$OUT_DIR" \
  --total-bytes "$TOTAL_BYTES" \
  "$@"

gcloud storage rsync -r "$OUT_DIR" "$GCS_ROOT/storage/multilingual_words"
echo "uploaded $OUT_DIR -> $GCS_ROOT/storage/multilingual_words"
