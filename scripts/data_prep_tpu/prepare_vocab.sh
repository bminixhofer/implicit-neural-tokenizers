#!/bin/bash
# Build vocab.zarr for one tokenizer-count case and upload it.
#
#   ./prepare_vocab.sh 100            # train split, top-100 tokenizers
#   SPLIT=test ./prepare_vocab.sh 100 # held-out probe vocab (test ids start at 1000)
#
# The subset is the first n rows of the likes-sorted dataset; --num-tokenizers must
# match the tokfun build.
set -euo pipefail
source "$(dirname "$0")/common.sh"
case_params "${1:?usage: $0 10|100|1000}"
cd "$REPO_ROOT"

export HF_HOME=$STAGE/hf_cache HF_DATASETS_OFFLINE=1
OUT=$BUILD/vocab_tok$NUM_TOK
rm -rf "$OUT"; mkdir -p "$OUT"
echo "[$(date +%H:%M:%S)] vocab split=$SPLIT tok=$NUM_TOK -> $DEST/vocab"

$PY scripts/prepare_vocab_zarr.py \
  --tokenizers-dataset=$DATASET \
  --tokenizers-split="$SPLIT" \
  --num-tokenizers=$NUM_TOK \
  --output-dir="$OUT" \
  --workers=240

[ -d "$OUT/vocab.zarr" ] || { echo "VOCAB BUILD FAILED"; exit 1; }
echo "[$(date +%H:%M:%S)] built: $(du -sh "$OUT" | cut -f1)"
gcloud storage rsync -r "$OUT" "$DEST/vocab"
rm -rf "$OUT"
echo "[$(date +%H:%M:%S)] VOCAB_DONE $DEST/vocab"
