#!/bin/bash
# Stage the vocab/tokfun build inputs from GCS into /dev/shm: the text + words
# zarrs and the HF cache (builds run with HF_DATASETS_OFFLINE=1).
set -euo pipefail
source "$(dirname "$0")/common.sh"

mkdir -p "$STAGE"
gcloud storage rsync -r "$GCS_ROOT/storage/multilingual_data/text.zarr" "$STAGE/multilingual_data/text.zarr"
gcloud storage rsync -r "$GCS_ROOT/storage/multilingual_words/words.zarr" "$STAGE/multilingual_words/words.zarr"
gcloud storage rsync -r "$GCS_ROOT/hf_cache" "$STAGE/hf_cache"
echo "staged into $STAGE:"
du -sh "$STAGE"/* 2>/dev/null
