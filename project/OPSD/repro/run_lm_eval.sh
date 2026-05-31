#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=eval_common.sh
source "$SCRIPT_DIR/eval_common.sh"
activate_env
use_local_proxy_if_requested

TASKS="${TASKS:-mmlu,mmlu_pro}"
MODEL_BACKEND="${MODEL_BACKEND:-vllm}"
DEFAULT_MODEL_ARGS="pretrained=$MODEL_PATH,dtype=bfloat16,tensor_parallel_size=$NUM_GPUS,gpu_memory_utilization=0.75,trust_remote_code=True"
if [[ -n "${LORA_PATH:-}" ]]; then
  DEFAULT_MODEL_ARGS="${DEFAULT_MODEL_ARGS},lora_local_path=$LORA_PATH,max_lora_rank=${MAX_LORA_RANK:-64}"
fi
MODEL_ARGS="${MODEL_ARGS:-$DEFAULT_MODEL_ARGS}"
BATCH_SIZE="${BATCH_SIZE:-auto}"
LIMIT_ARG=()
if [[ -n "${LIMIT:-}" ]]; then
  LIMIT_ARG=(--limit "$LIMIT")
fi

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="$EVAL_SUITE_ROOT/results/${RUN_ID}_${TASKS//,/_}"
mkdir -p "$OUT_DIR"

echo "tasks=$TASKS"
echo "model=$MODEL_PATH"
echo "lora=${LORA_PATH:-none}"
echo "backend=$MODEL_BACKEND"
echo "output=$OUT_DIR"

lm_eval \
  --model "$MODEL_BACKEND" \
  --model_args "$MODEL_ARGS" \
  --tasks "$TASKS" \
  --batch_size "$BATCH_SIZE" \
  --output_path "$OUT_DIR" \
  --log_samples \
  "${LIMIT_ARG[@]}"
