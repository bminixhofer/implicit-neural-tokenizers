#!/usr/bin/env bash
# Build the INT pretraining data stores (Appendix C of the paper):
#   1. Multilingual text corpus (text.zarr: FineWeb-HQ English + 300 FineWeb-2 + 50 code langs)
#   2. Synthetic word-stream corpus (words.zarr: Kaikki/Wiktextract)
#   3. Deduplicated Hugging Face tokenizer suite (772 top-liked + 228 Goldfish = 1,000 train)
#   4. Vocabulary trie store (vocab.zarr) and tokenization-function shards (tokfun_shard*.zarr)
#
# Usage:
#   ./experiments/01_prepare_int_data.sh [10|100|1000]
#
# Environment overrides:
#   DATA_ROOT          Base directory for prepared stores (default: ./data/int_pretrain)
#   TOKENIZERS_DATASET HF dataset name or local path (default: benjamin/tokenizers_top1000_dedup_v2)
#   BUILD_TOKENIZERS   Set to 1 to crawl & build the tokenizer suite from scratch (default: 0)
#   WORKERS            CPU workers for vocab prep (default: 64)
set -euo pipefail

NUM_TOK=${1:-1000}
case "$NUM_TOK" in
  10)   NUM_EX=4000;   NUM_SHARDS=1  ;;
  100)  NUM_EX=40000;  NUM_SHARDS=4  ;;
  1000) NUM_EX=400000; NUM_SHARDS=16 ;;
  *) echo "Usage: $0 [10|100|1000]" >&2; exit 1 ;;
esac

PY=${PY:-python3}
DATA_ROOT=${DATA_ROOT:-./data/int_pretrain}
TOKENIZERS_DATASET=${TOKENIZERS_DATASET:-benjamin/tokenizers_top1000_dedup_v2}
BUILD_TOKENIZERS=${BUILD_TOKENIZERS:-0}
WORKERS=${WORKERS:-64}

TEXT_DIR="$DATA_ROOT/multilingual_data"
WORDS_DIR="$DATA_ROOT/multilingual_words"
CASE_DIR="$DATA_ROOT/tok${NUM_TOK}"

mkdir -p "$DATA_ROOT" "$CASE_DIR"

# 1. Multilingual text corpus (20 GB raw bytes: 20% FineWeb-HQ, 70% FineWeb-2, 10% the-stack-dedup)
if [ ! -d "$TEXT_DIR/text.zarr" ]; then
  "$PY" scripts/prepare_text_zarr.py \
    --total-bytes 20000000000 \
    --output-dir "$TEXT_DIR" \
    --yes
fi

# 2. Synthetic word-stream corpus (2 GB raw bytes from Kaikki/Wiktextract)
if [ ! -d "$WORDS_DIR/words.zarr" ]; then
  "$PY" scripts/prepare_words_zarr.py \
    --text-data-dir "$TEXT_DIR" \
    --total-bytes 2000000000 \
    --output-dir "$WORDS_DIR"
fi

# 3. Optional: crawl, filter, deduplicate, and push the 1,000 training + held-out HF tokenizers
if [ "$BUILD_TOKENIZERS" = "1" ]; then
  "$PY" scripts/upload_top_tokenizers.py \
    --top-n 1000 \
    --eval-n 100 \
    --text-data-dir "$TEXT_DIR" \
    --cache-dir "$DATA_ROOT/tokenizer_crawl" \
    --repo-name "$TOKENIZERS_DATASET" \
    --push
fi

# 4. Vocabulary trie store (first NUM_TOK rows of the likes-sorted tokenizer suite)
if [ ! -d "$CASE_DIR/vocab/vocab.zarr" ]; then
  "$PY" scripts/prepare_vocab_zarr.py \
    --tokenizers-dataset "$TOKENIZERS_DATASET" \
    --tokenizers-split train \
    --num-tokenizers "$NUM_TOK" \
    --output-dir "$CASE_DIR/vocab" \
    --workers "$WORKERS"
fi

# 5. Tokenization-function shards (50/50 mix of natural text and word streams)
# Each shard holds one full trie set in RAM; run shards sequentially or split across nodes.
for ((SHARD = 0; SHARD < NUM_SHARDS; SHARD++)); do
  SHARD_DIR="$CASE_DIR/tokfun_shard${SHARD}"
  if [ -d "$SHARD_DIR" ]; then
    continue
  fi
  "$PY" scripts/prepare_tokfun_zarr.py \
    --output-dir "$SHARD_DIR" \
    --tokenizers-dataset "$TOKENIZERS_DATASET" \
    --tokenizers-split train \
    --num-tokenizers "$NUM_TOK" \
    --text-data-dirs "$TEXT_DIR/text.zarr" "$WORDS_DIR/words.zarr" \
    --text-data-mix 0.5 0.5 \
    --num-examples "$NUM_EX" \
    --num-shards "$NUM_SHARDS" \
    --shard-index "$SHARD" \
    --texts-per-example 1536 \
    --texts-per-region 16 \
    --languages-per-example 16 \
    --coupling-temperature 0.5 \
    --cand-rows 8192 \
    --cand-row-bytes 128 \
    --gold-len 512 \
    --band-size 128 \
    --overwrite
done
