#!/usr/bin/env bash
# Prepare training Zarr stores, exported lm-eval benchmarks, and fixed-tokenizer baselines
# for all main-paper downstream tasks and cross-lingual tokenizer transfer.
#
# Usage:
#   ./experiments/03_prepare_task_data.sh [all|cute|gsm_arith|oolong|code_fim|transfer|tokenizers]
#
# Environment overrides:
#   STORAGE_DIR   Root directory for task stores (default: /mnt/disks/persist)
set -euo pipefail

TARGET=${1:-all}
PY=${PY:-python3}
STORAGE_DIR=${STORAGE_DIR:-/mnt/disks/persist}

prep_tokenizers() {
  "$PY" scripts/prepare_code_tokenizers.py \
    --out-dir "$STORAGE_DIR/code_tokenizers" \
    --overwrite
}

prep_cute() {
  "$PY" scripts/prepare_bolmo_cute_style_character_zarr.py \
    --output-dir "$STORAGE_DIR/bolmo_cute_style_character" \
    --overwrite
  "$PY" scripts/export_cute_eval.py \
    --out-dir "$STORAGE_DIR/cute_eval" \
    --overwrite
}

prep_gsm_arith() {
  "$PY" scripts/prepare_gsm_arith_zarr.py \
    --output-dir "$STORAGE_DIR/gsm_arith" \
    --overwrite
  "$PY" scripts/export_gsm_hard_eval.py \
    --out-dir "$STORAGE_DIR/gsm_arith_eval" \
    --overwrite
}

prep_oolong() {
  # Training store: 10-dataset mix, 10 Q/A pairs per 64 KB row
  "$PY" scripts/prepare_oolong_v2_zarr.py \
    --output-dir "$STORAGE_DIR/oolong_v2_tha2048_n8_q10_mix10_64kb_sft" \
    --context-bytes 65536 \
    --distractor-bytes 2048 \
    --distractor-chunks 8 \
    --questions-per-row 10 \
    --datasets spam trec_coarse imdb agnews negation yahoo formality multinli metaphors app_reviews \
    --num-eval 0 \
    --overwrite
  # In-loop eval (spam + trec_coarse, 200 rows per dataset via eval_limit)
  "$PY" scripts/prepare_oolong_v2_zarr.py \
    --output-dir "$STORAGE_DIR/oolong_v2_tha2048_n8_64kb_sft" \
    --context-bytes 65536 \
    --distractor-bytes 2048 \
    --distractor-chunks 8 \
    --num-train 0 \
    --num-eval 2000 \
    --overwrite
  "$PY" scripts/export_oolong_v2_eval.py \
    --data-dir "$STORAGE_DIR/oolong_v2_tha2048_n8_64kb_sft" \
    --out-dir "$STORAGE_DIR/oolong_v2_eval" \
    --context-bytes 65536 \
    --distractor-bytes 2048 \
    --distractor-chunks 8 \
    --overwrite
  # Full final eval (2,000 rows per dataset = 4,000 total)
  "$PY" scripts/prepare_oolong_v2_zarr.py \
    --output-dir "$STORAGE_DIR/oolong_v2_tha2048_n8_s2k_64kb_sft" \
    --context-bytes 65536 \
    --distractor-bytes 2048 \
    --distractor-chunks 8 \
    --eval-tag s2k \
    --num-train 0 \
    --num-eval 4000 \
    --overwrite
  "$PY" scripts/export_oolong_v2_eval.py \
    --data-dir "$STORAGE_DIR/oolong_v2_tha2048_n8_s2k_64kb_sft" \
    --out-dir "$STORAGE_DIR/oolong_v2_eval" \
    --context-bytes 65536 \
    --distractor-bytes 2048 \
    --distractor-chunks 8 \
    --eval-tag s2k \
    --overwrite
}

prep_code_fim() {
  "$PY" scripts/prepare_opc_edu_zarr.py \
    --output-dir "$STORAGE_DIR/code_python" \
    --overwrite
  ALLOW_CODE_EVAL=1 "$PY" scripts/export_code_fim_eval.py \
    --out-dir "$STORAGE_DIR/code_eval" \
    --overwrite
}

prep_transfer() {
  local TRANSFER_DIR="$STORAGE_DIR/transfer_data_v2"
  "$PY" scripts/prepare_text_zarr.py \
    --fw2-langs ell_Grek kor_Hang tur_Latn heb_Hebr \
    --english-proportion 0.0 \
    --code-proportion 0.0 \
    --output-dir "$TRANSFER_DIR" \
    --yes
  "$PY" scripts/export_indomain_eval.py \
    --data-dir "$TRANSFER_DIR" \
    --languages ell_Grek kor_Hang tur_Latn heb_Hebr \
    --per-lang-limit 1000 \
    --overwrite
  # Train 128k purpose-built BPE baselines for manual tokenizer transfer
  "$PY" scripts/train_transfer_tokenizers.py \
    --data-dir "$TRANSFER_DIR" \
    --vocab-sizes 131072 \
    --overwrite
}

case "$TARGET" in
  all)
    prep_tokenizers
    prep_cute
    prep_gsm_arith
    prep_oolong
    prep_code_fim
    prep_transfer
    ;;
  tokenizers) prep_tokenizers ;;
  cute)       prep_cute ;;
  gsm_arith)  prep_gsm_arith ;;
  oolong)     prep_oolong ;;
  code_fim)   prep_code_fim ;;
  transfer)   prep_transfer ;;
  *) echo "Usage: $0 [all|cute|gsm_arith|oolong|code_fim|transfer|tokenizers]" >&2; exit 1 ;;
esac
