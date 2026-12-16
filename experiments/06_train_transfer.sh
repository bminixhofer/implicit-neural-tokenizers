#!/usr/bin/env bash
# Cross-lingual tokenizer transfer on Qwen3-1.7B (Section 4.2, Figure 3 of the paper).
# Compares end-to-end INT training (ALM self-distillation + LoRA r=64 + compression reward lambda=2)
# against manual transfer to a purpose-trained 128k BPE tokenizer.
#
# Usage:
#   ./experiments/06_train_transfer.sh <ell_Grek|kor_Hang|tur_Latn|heb_Hebr> [learned|manual] [seed]
set -euo pipefail

LANG_CODE=${1:?usage: $0 <ell_Grek|kor_Hang|tur_Latn|heb_Hebr> [learned|manual] [seed]}
ARM=${2:-learned}
SEED=${3:-1234}

PY=${PY:-python3}
STORAGE_DIR=${STORAGE_DIR:-/mnt/disks/persist}
TRANSFER_DIR=${TRANSFER_DIR:-$STORAGE_DIR/transfer_data_v2}
INT_CHECKPOINT=${INT_CHECKPOINT:-benjamin/int-1000}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-./checkpoints/transfer}

case "$LANG_CODE" in
  ell_Grek) ISO2=el ;;
  kor_Hang) ISO2=ko ;;
  tur_Latn) ISO2=tr ;;
  heb_Hebr) ISO2=he ;;
  *) echo "Unknown language: $LANG_CODE (want ell_Grek|kor_Hang|tur_Latn|heb_Hebr)" >&2; exit 1 ;;
esac

EVAL_TASKS=("belebele_${LANG_CODE}" "global_mmlu_s1000_${ISO2}" "indomain_ppl_${LANG_CODE}")
INIT_COV=${INIT_COV:-configs/es_init_cov/transfer_${LANG_CODE}_qwen_32k_r8_l001_hamming.npz}

ARM_ARGS=()
case "$ARM" in
  learned)
    : "${INT_CHECKPOINT:?Set INT_CHECKPOINT for learned transfer runs}"
    ARM_ARGS=(
      --int-checkpoint="$INT_CHECKPOINT"
    )
    if [ -f "$INIT_COV" ]; then
      ARM_ARGS+=(--es-init-cov="$INIT_COV")
    fi
    ;;
  manual)
    FIXED_BPE="${FIXED_BPE:-$TRANSFER_DIR/tokenizers/${LANG_CODE}_131072}"
    ARM_ARGS=(
      --hypernet.int-embedding-kind=none
      --es-sampling-mode=none
      --rl-fixed-tokenizer="$FIXED_BPE"
    )
    ;;
  *)
    echo "Unknown arm: $ARM (want learned|manual)" >&2
    exit 1
    ;;
esac

RUN_NAME="transfer_${LANG_CODE}_qwen3_${ARM}_s${SEED}"

"$PY" scripts/train_rl.py \
  --config configs/rl_base.yaml \
  --config configs/rl_transfer.yaml \
  --rl-language="$LANG_CODE" \
  --text-data-dir="$TRANSFER_DIR" \
  --eval-tasks "${EVAL_TASKS[@]}" \
  --checkpoint-dir="$CHECKPOINT_ROOT/$RUN_NAME" \
  --name="$RUN_NAME" \
  --seed="$SEED" \
  "${ARM_ARGS[@]}"
