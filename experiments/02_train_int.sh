#!/usr/bin/env bash
# Pretrain an Implicit Neural Tokenizer (INT) on 10, 100, or 1,000 reference tokenizers
# (Table "hparams_int" and Table "reference_f1" in the paper).
#
# Usage:
#   ./experiments/02_train_int.sh [10|100|1000]
#
# Environment overrides:
#   DATA_ROOT          Directory written by 01_prepare_int_data.sh (default: ./data/int_pretrain)
#   CHECKPOINT_DIR     Output checkpoint directory (default: ./checkpoints/int_<N>)
#   TOKENIZERS_DATASET HF dataset matching the prepared stores (default: benjamin/tokenizers_top1000_dedup_v2)
#   DATA_SIZE          Data-parallel degree (default: 16 for 1000, 4 for 10/100)
set -euo pipefail

NUM_TOK=${1:-1000}
PY=${PY:-python3}
DATA_ROOT=${DATA_ROOT:-./data/int_pretrain}
TOKENIZERS_DATASET=${TOKENIZERS_DATASET:-benjamin/tokenizers_top1000_dedup_v2}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-./checkpoints/int_${NUM_TOK}}
CASE_DIR="$DATA_ROOT/tok${NUM_TOK}"

case "$NUM_TOK" in
  10)
    NUM_SHARDS=1
    EXTRA_ARGS=(
      --vocab.hidden-size=192 --vocab.ffn-dim=512
      --num-steps=4000 --warmup-steps=200 --eval-interval=4000 --checkpoint-interval=1000
      --data-size="${DATA_SIZE:-4}"
    )
    ;;
  100)
    NUM_SHARDS=4
    EXTRA_ARGS=(
      --vocab.hidden-size=384 --vocab.ffn-dim=1024
      --num-steps=40000 --warmup-steps=2000 --eval-interval=40000 --checkpoint-interval=5000
      --data-size="${DATA_SIZE:-4}"
    )
    ;;
  1000)
    NUM_SHARDS=16
    EXTRA_ARGS=(
      --data-size="${DATA_SIZE:-16}"
    )
    ;;
  *)
    echo "Usage: $0 [10|100|1000]" >&2
    exit 1
    ;;
esac

TOKFUN_SHARDS=""
for ((i = 0; i < NUM_SHARDS; i++)); do
  [ -n "$TOKFUN_SHARDS" ] && TOKFUN_SHARDS+=","
  TOKFUN_SHARDS+="$CASE_DIR/tokfun_shard${i}"
done

"$PY" scripts/train.py \
  --config configs/int_1000.yaml \
  --tokenizers-dataset="$TOKENIZERS_DATASET" \
  --vocab-data-dir="$CASE_DIR/vocab" \
  --tokfun-data-dir="$TOKFUN_SHARDS" \
  --checkpoint-dir="$CHECKPOINT_DIR" \
  --name="int_${NUM_TOK}" \
  "${EXTRA_ARGS[@]}"
