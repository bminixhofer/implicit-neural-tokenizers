#!/usr/bin/env bash
# Offline evaluation of a trained RL checkpoint (scripts/eval.py).
#
# Usage:
#   ./experiments/07_eval.sh <rl_checkpoint_dir> <step> <task1> [task2 ...]
#
# Examples:
#   # Full 4,000-row OOLONG evaluation at step 2000:
#   ./experiments/07_eval.sh ./checkpoints/rl/oolong_qwen3_learned_s1234 2000 oolong_v2_tha2048_n8_s2k_64kb
#
#   # Transfer evaluation on INCLUDE (0-shot):
#   ./experiments/07_eval.sh ./checkpoints/transfer/transfer_ell_Grek_qwen3_learned_s1234 2000 include_base_44_greek
#
#   # Swap-back evaluation (restore the original Qwen3 tokenizer on a trained transfer checkpoint):
#   SWAP_TOKENIZER=Qwen/Qwen3-1.7B-Base \
#     ./experiments/07_eval.sh ./checkpoints/transfer/transfer_ell_Grek_qwen3_learned_s1234 2000 \
#     belebele_ell_Grek global_mmlu_s1000_el include_base_44_greek
set -euo pipefail

RL_CKPT=${1:?usage: $0 <rl_checkpoint_dir> <step> <task1> [task2 ...]}
RL_STEP=${2:?usage: $0 <rl_checkpoint_dir> <step> <task1> [task2 ...]}
shift 2
[ $# -ge 1 ] || { echo "Provide at least one lm-eval task name" >&2; exit 1; }

PY=${PY:-python3}
SWAP_TOKENIZER=${SWAP_TOKENIZER:-}

EXTRA_ARGS=()
if [ -n "$SWAP_TOKENIZER" ]; then
  EXTRA_ARGS+=(--tokenizer-kind=hf --tokenizer-hf-name="$SWAP_TOKENIZER")
fi

"$PY" scripts/eval.py \
  --rl-checkpoint="$RL_CKPT" \
  --rl-step="$RL_STEP" \
  --tasks "$@" \
  "${EXTRA_ARGS[@]}"
