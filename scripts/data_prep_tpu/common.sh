# Shared config for the data-prep scripts. Source this, don't run it.

PY=${PY:-python3}
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DATASET=${DATASET:-benjamin/tokenizers_top1000_dedup_v2}

GCS_ROOT=${GCS_ROOT:?Set GCS_ROOT to a gs://... prefix for staging and uploading stores}
STAGE=${STAGE:-/dev/shm/stage}      # staged inputs (text/words zarrs, HF cache)
BUILD=${BUILD:-/dev/shm/build}      # local outputs before upload

TEXT_ZARR=${TEXT_ZARR:-$STAGE/multilingual_data/text.zarr}
WORDS_ZARR=${WORDS_ZARR:-$STAGE/multilingual_words/words.zarr}

export TOKENIZERS_PARALLELISM=false

# Set NUM_TOK / NUM_EX / NUM_SHARDS / SPLIT / DEST for a tokenizer-count case.
# Examples scale with the tokenizer count; SPLIT=test builds the held-out store.
case_params() {
  NUM_TOK=${1:?usage: case_params 10|100|1000}
  SPLIT=${SPLIT:-train}
  case "$NUM_TOK" in
    10)   NUM_EX=4000;   NUM_SHARDS=1  ;;
    100)  NUM_EX=40000;  NUM_SHARDS=4  ;;
    1000) NUM_EX=400000; NUM_SHARDS=16 ;;
    *) echo "unknown case: $NUM_TOK (want 10|100|1000)" >&2; exit 1 ;;
  esac
  if [ "$SPLIT" = test ]; then
    NUM_EX=10000; NUM_SHARDS=1
  fi
  NUM_EX=${NUM_EXAMPLES:-$NUM_EX}
  suffix=""
  [ "$SPLIT" = test ] && suffix=_eval
  DEST=${DEST:-$GCS_ROOT/prep_tok${NUM_TOK}${suffix}}
}
