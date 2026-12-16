#!/bin/bash
# Build the multilingual text corpus (text.zarr; 20 GB raw: 300 FineWeb-2 languages
# at alpha=0.3, 20% FineWeb-HQ English, 10% the-stack code) and upload it.
# The final row shuffle holds the whole store in RAM (~20 GB).
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$REPO_ROOT"

OUT_DIR=${OUT_DIR:-$BUILD/multilingual_data}
TOTAL_BYTES=${TOTAL_BYTES:-20000000000}

$PY scripts/prepare_text_zarr.py \
  --total-bytes "$TOTAL_BYTES" \
  --output-dir "$OUT_DIR" \
  "$@"

gcloud storage rsync -r "$OUT_DIR" "$GCS_ROOT/storage/multilingual_data"
echo "uploaded $OUT_DIR -> $GCS_ROOT/storage/multilingual_data"
