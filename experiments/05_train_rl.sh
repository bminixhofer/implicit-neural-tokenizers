#!/usr/bin/env bash
# Run end-to-end LLM + tokenizer training (Section 4.1, Table 1 of the paper).
#
# Usage:
#   ./experiments/05_train_rl.sh <cute|gsm_arith|oolong|code_fim> <qwen3|llama> [learned|fixed|no_reward|policy_grad] [seed]
#
# Example (all 3 paper seeds for CUTE on Qwen3-1.7B):
#   for seed in 1234 1235 1236; do
#     ./experiments/05_train_rl.sh cute qwen3 learned "$seed"
#   done
set -euo pipefail

TASK=${1:?usage: $0 <cute|gsm_arith|oolong|code_fim> <qwen3|llama> [learned|fixed|no_reward|policy_grad] [seed]}
MODEL=${2:?usage: $0 <cute|gsm_arith|oolong|code_fim> <qwen3|llama> [learned|fixed|no_reward|policy_grad] [seed]}
ARM=${3:-learned}
SEED=${4:-1234}

PY=${PY:-python3}
STORAGE_DIR=${STORAGE_DIR:-/mnt/disks/persist}
INT_CHECKPOINT=${INT_CHECKPOINT:-benjamin/int-1000}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-./checkpoints/rl}

case "$MODEL" in
  qwen3)
    MODEL_CFG=()
    MODEL_TAG=qwen
    FIXED_TOK_DIR="$STORAGE_DIR/code_tokenizers/qwen3"
    ;;
  llama)
    MODEL_CFG=(--config configs/rl_llama.yaml)
    MODEL_TAG=llama
    FIXED_TOK_DIR="$STORAGE_DIR/code_tokenizers/llama3"
    ;;
  *)
    echo "Unknown model: $MODEL (want qwen3|llama)" >&2
    exit 1
    ;;
esac

EXTRA_ARGS=()
case "$TASK" in
  cute)
    TASK_CFG=configs/rl_cute.yaml
    TEXT_DIR="$STORAGE_DIR/bolmo_cute_style_character"
    INIT_COV="configs/es_init_cov/cute_${MODEL_TAG}_32k_r8_l001_hamming.npz"
    ;;
  gsm_arith)
    TASK_CFG=configs/rl_gsm_arith.yaml
    TEXT_DIR="$STORAGE_DIR/gsm_arith/train"
    INIT_COV="configs/es_init_cov/gsm_arith_${MODEL_TAG}_32k_r8_l001_hamming.npz"
    ;;
  oolong)
    TASK_CFG=configs/rl_oolong.yaml
    TEXT_DIR="$STORAGE_DIR/oolong_v2_tha2048_n8_q10_mix10_64kb_sft/train"
    INIT_COV="configs/es_init_cov/oolong_mix10_${MODEL_TAG}_32k_r8_l001_hamming.npz"
    ;;
  code_fim)
    TASK_CFG=configs/rl_code_fim.yaml
    TEXT_DIR="$STORAGE_DIR/code_python/train"
    INIT_COV="configs/es_init_cov/codeopc4k_${MODEL_TAG}_32k_r8_l001_hamming.npz"
    if [ "$MODEL" = "llama" ]; then
      FIXED_TOK_DIR="$STORAGE_DIR/code_tokenizers/llama3_fim"
      # Preserve Llama's EOS plus the three FIM markers after rl_llama.yaml.
      EXTRA_ARGS+=(
        --int-special-tokens "<|end_of_text|>" "<|fim_prefix|>" "<|fim_suffix|>" "<|fim_middle|>"
      )
    fi
    ;;
  *)
    echo "Unknown task: $TASK (want cute|gsm_arith|oolong|code_fim)" >&2
    exit 1
    ;;
esac

ARM_ARGS=()
case "$ARM" in
  learned)
    : "${INT_CHECKPOINT:?Set INT_CHECKPOINT for learned runs}"
    ARM_ARGS=(
      --int-checkpoint="$INT_CHECKPOINT"
      --es-init-cov="$INIT_COV"
    )
    ;;
  fixed)
    ARM_ARGS=(
      --hypernet.int-embedding-kind=none
      --es-sampling-mode=none
      --rl-fixed-tokenizer="$FIXED_TOK_DIR"
    )
    ;;
  no_reward)
    : "${INT_CHECKPOINT:?Set INT_CHECKPOINT for no_reward runs}"
    ARM_ARGS=(
      --int-checkpoint="$INT_CHECKPOINT"
      --es-init-cov="$INIT_COV"
      --nes-lr-mean=0.0
      --nes-lr-sigma=0.0
      --nes-lr-b=0.0
    )
    ;;
  policy_grad)
    : "${INT_CHECKPOINT:?Set INT_CHECKPOINT for policy_grad ablation runs}"
    ARM_ARGS=(
      --int-checkpoint="$INT_CHECKPOINT"
      --es-init-cov="$INIT_COV"
      --rl-mode=policy_grad
      --int-temperature=1.0
      --tok-temperature=1.0
    )
    ;;
  *)
    echo "Unknown arm: $ARM (want learned|fixed|no_reward|policy_grad)" >&2
    exit 1
    ;;
esac

RUN_NAME="${TASK}_${MODEL}_${ARM}_s${SEED}"

"$PY" scripts/train_rl.py \
  --config configs/rl_base.yaml \
  --config "$TASK_CFG" \
  "${MODEL_CFG[@]}" \
  --text-data-dir="$TEXT_DIR" \
  --checkpoint-dir="$CHECKPOINT_ROOT/$RUN_NAME" \
  --name="$RUN_NAME" \
  --seed="$SEED" \
  "${EXTRA_ARGS[@]}" \
  "${ARM_ARGS[@]}"
