#!/usr/bin/env bash
# Fit the task-specific initial covariance Sigma_0 for tokenizer search (Appendix G):
#   Step 1: Sample 32 KB of task texts and normalize with the reference tokenizer's normalizer.
#   Step 2: BFS-decode every reference row in the INT table and record per-byte boundary bitmaps.
#   Step 3: Fit ridge regression (alpha=30) from embedding offsets within radius 8 of the reference
#           tokenizer to boundary-bitmap offsets, then write Sigma_0 = sigma * (J^T J + 0.01 * a_1 * I).
#
# Precomputed matrices for all 4 tasks x 2 models are already checked into configs/es_init_cov/.
# Run this script when fitting a covariance for a new task, corpus, or INT checkpoint.
#
# Usage:
#   ./experiments/04_build_init_cov.sh <cute|gsm_arith|oolong|code_fim|transfer> <qwen3|llama> [lang]
#   INT_CHECKPOINT=./checkpoints/int_1000 ./experiments/04_build_init_cov.sh cute qwen3
set -euo pipefail

TASK=${1:?usage: $0 <cute|gsm_arith|oolong|code_fim|transfer> <qwen3|llama> [lang]}
MODEL=${2:?usage: $0 <cute|gsm_arith|oolong|code_fim|transfer> <qwen3|llama> [lang]}
LANG_CODE=${3:-}

PY=${PY:-python3}
STORAGE_DIR=${STORAGE_DIR:-/mnt/disks/persist}
INT_CHECKPOINT=${INT_CHECKPOINT:-benjamin/int-1000}
WORK_DIR=${WORK_DIR:-./artifacts/init_cov_${TASK}_${MODEL}}

case "$MODEL" in
  qwen3) MODEL_CFG=(); REF_ID=16; MODEL_TAG=qwen ;;
  llama) MODEL_CFG=(--config configs/rl_llama.yaml); REF_ID=1; MODEL_TAG=llama ;;
  *) echo "Unknown model: $MODEL (want qwen3|llama)" >&2; exit 1 ;;
esac

case "$TASK" in
  cute)
    TASK_CFG=configs/rl_cute.yaml
    TEXT_DIR="$STORAGE_DIR/bolmo_cute_style_character"
    NUM_TEXTS=32; TEXT_BYTES=1024
    OUT_NPZ="configs/es_init_cov/cute_${MODEL_TAG}_32k_r8_l001_hamming.npz"
    EXTRA_FLAGS=()
    ;;
  gsm_arith)
    TASK_CFG=configs/rl_gsm_arith.yaml
    TEXT_DIR="$STORAGE_DIR/gsm_arith/train"
    NUM_TEXTS=32; TEXT_BYTES=1024
    OUT_NPZ="configs/es_init_cov/gsm_arith_${MODEL_TAG}_32k_r8_l001_hamming.npz"
    EXTRA_FLAGS=()
    ;;
  oolong)
    TASK_CFG=configs/rl_oolong.yaml
    TEXT_DIR="$STORAGE_DIR/oolong_v2_tha2048_n8_q10_mix10_64kb_sft/train"
    NUM_TEXTS=8; TEXT_BYTES=4096
    OUT_NPZ="configs/es_init_cov/oolong_mix10_${MODEL_TAG}_32k_r8_l001_hamming.npz"
    EXTRA_FLAGS=()
    ;;
  code_fim)
    TASK_CFG=configs/rl_code_fim.yaml
    TEXT_DIR="$STORAGE_DIR/code_python/train"
    NUM_TEXTS=16; TEXT_BYTES=2048
    OUT_NPZ="configs/es_init_cov/codeopc4k_${MODEL_TAG}_32k_r8_l001_hamming.npz"
    EXTRA_FLAGS=()
    if [ "$MODEL" = "llama" ]; then
      EXTRA_FLAGS+=(
        --int-special-tokens "<|end_of_text|>" "<|fim_prefix|>" "<|fim_suffix|>" "<|fim_middle|>"
      )
    fi
    ;;
  transfer)
    : "${LANG_CODE:?For transfer, pass a language code: ell_Grek|kor_Hang|tur_Latn|heb_Hebr}"
    TASK_CFG=configs/rl_transfer.yaml
    TEXT_DIR="$STORAGE_DIR/transfer_data_v2"
    NUM_TEXTS=8; TEXT_BYTES=4096
    OUT_NPZ="configs/es_init_cov/transfer_${LANG_CODE}_${MODEL_TAG}_32k_r8_l001_hamming.npz"
    EXTRA_FLAGS=(--rl-language="$LANG_CODE")
    ;;
  *)
    echo "Unknown task: $TASK" >&2
    exit 1
    ;;
esac

mkdir -p "$WORK_DIR"

# Step 1: sample 32 KB task text fingerprint + INT embedding table
"$PY" scripts/prepare_chord_archive.py \
  --config configs/rl_base.yaml \
  --config "$TASK_CFG" \
  "${MODEL_CFG[@]}" \
  --int-checkpoint="$INT_CHECKPOINT" \
  --text-data-dir="$TEXT_DIR" \
  --rl-reference-int-id="$REF_ID" \
  --num-texts="$NUM_TEXTS" \
  --text-bytes="$TEXT_BYTES" \
  --out="$WORK_DIR/archive.npz" \
  "${EXTRA_FLAGS[@]}"

# Step 2: compute token-boundary bitmaps for all 1,000 reference tokenizers on the sample
"$PY" scripts/cache_pool_bitmaps.py \
  --config configs/rl_base.yaml \
  --config "$TASK_CFG" \
  "${MODEL_CFG[@]}" \
  --int-checkpoint="$INT_CHECKPOINT" \
  --archive="$WORK_DIR/archive.npz" \
  --out="$WORK_DIR/rows_sampler.npz" \
  "${EXTRA_FLAGS[@]}"

# Step 3: fit ridge Jacobian and save trace-normalized initial covariance Sigma_0
"$PY" scripts/make_init_cov.py \
  --bitmaps="$WORK_DIR/rows_sampler.npz" \
  --out="$OUT_NPZ" \
  --radius=8.0 \
  --ridge=30.0 \
  --lam=0.01
