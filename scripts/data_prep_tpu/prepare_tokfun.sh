#!/bin/bash
# Build tokfun shards for one tokenizer-count case: build -> upload -> delete the
# local copy, one shard at a time. Shards are independent, so nodes can split them.
#
#   ./prepare_tokfun.sh 100 0 1 2 3       # all four 100-case shards, one node
#   ./prepare_tokfun.sh 1000 4 5 6 7      # this node's slice of the 1000 case
#   SPLIT=test ./prepare_tokfun.sh 100 0  # held-out store (10k ex, 1 shard)
#
# Stage inputs first (./stage_inputs.sh). The 10 case has only 10 tokenizer
# groups; use WORKERS_PER_GROUP=10 there.
set -uo pipefail
source "$(dirname "$0")/common.sh"
case_params "${1:?usage: $0 10|100|1000 <shard-index...>}"
shift
[ $# -ge 1 ] || { echo "need at least one shard index (0..$((NUM_SHARDS-1)))" >&2; exit 1; }
cd "$REPO_ROOT"

export HF_HOME=$STAGE/hf_cache HF_DATASETS_OFFLINE=1
LOG_DIR=$BUILD/logs; mkdir -p "$LOG_DIR"

for SHARD in "$@"; do
  OUT=$BUILD/tokfun_tok${NUM_TOK}_shard$SHARD
  rm -rf "$OUT"
  echo "[$(date +%H:%M:%S)] shard $SHARD/$NUM_SHARDS split=$SPLIT tok=$NUM_TOK ex=$NUM_EX -> $DEST"

  $PY scripts/prepare_tokfun_zarr.py \
    --output-dir="$OUT" \
    --tokenizers-dataset=$DATASET \
    --tokenizers-split="$SPLIT" \
    --num-tokenizers=$NUM_TOK \
    --text_data_dirs "$TEXT_ZARR" "$WORDS_ZARR" \
    --text_data_mix 0.5 0.5 \
    --num-examples=$NUM_EX --num-shards=$NUM_SHARDS --shard-index=$SHARD \
    --texts-per-example=1536 --texts-per-region=16 --languages-per-example=16 \
    --coupling-temperature=0.5 \
    --cand-rows=8192 --cand-row-bytes=128 --gold-len=512 --band-size=128 \
    --num-groups=100 --workers-per-group=${WORKERS_PER_GROUP:-1} \
    --prefetch-examples=384 --result-batch=256 \
    --write-block=64 --log-interval=2000 --overwrite \
    2>&1 | tee "$LOG_DIR/tokfun_tok${NUM_TOK}_shard$SHARD.log"
  rc=${PIPESTATUS[0]}
  gcloud storage cp "$LOG_DIR/tokfun_tok${NUM_TOK}_shard$SHARD.log" "$DEST/build_logs/"
  if [ "$rc" -ne 0 ] || [ ! -d "$OUT/tokfun.zarr" ]; then
    echo "[$(date +%H:%M:%S)] BUILD FAILED shard $SHARD (rc=$rc)"; exit 1
  fi
  echo "[$(date +%H:%M:%S)] built shard $SHARD: $(du -sh "$OUT" | cut -f1)"

  gcloud storage rsync -r "$OUT" "$DEST/tokfun_shard$SHARD" || {
    echo "[$(date +%H:%M:%S)] UPLOAD FAILED shard $SHARD -- keeping local copy at $OUT"; exit 1; }
  rm -rf "$OUT"
  echo "[$(date +%H:%M:%S)] SHARD_${SHARD}_DONE"
done
echo "[$(date +%H:%M:%S)] NODE_ALL_DONE"
