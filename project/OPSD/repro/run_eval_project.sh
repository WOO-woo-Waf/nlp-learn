#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash repro/run_eval_project.sh {base|opsd|grpo|sft} [checkpoint-step-or-final]" >&2
  exit 2
fi

TARGET="$1"
STEP="${2:-final}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
activate_env

cd "$CODE_DIR/eval"

EVAL_DATASETS="${EVAL_DATASETS:-math500,aime24,aime25,hmmt25}"
VAL_N="${VAL_N:-4}"
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-4096}"
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-1.0}"
RUN_NAME="${RUN_NAME:-qwen3_1p7b_${TARGET}_steps${MAX_STEPS}_gen${MAX_COMPLETION_LENGTH}}"
RESULT_ROOT="${OUT_ROOT}/eval/${TARGET}_${STEP}_$(timestamp)"
mkdir -p "$RESULT_ROOT"

CHECKPOINT_ARGS=()
if [[ "$TARGET" != "base" ]]; then
  CKPT_ROOT="$(final_checkpoint_root "$TARGET" "$RUN_NAME")"
  if [[ "$STEP" == "final" ]]; then
    CHECKPOINT_ARGS=(--checkpoint_dir "$CKPT_ROOT")
  else
    CHECKPOINT_ARGS=(--checkpoint_dir "$CKPT_ROOT/checkpoint-$STEP")
  fi
fi

echo "target=$TARGET step=$STEP result_root=$RESULT_ROOT"
echo "local_eval_root=$OPSD_EVAL_DATA_ROOT"

IFS=',' read -ra DATASETS <<< "$EVAL_DATASETS"
for dataset in "${DATASETS[@]}"; do
  dataset="$(echo "$dataset" | xargs)"
  [[ -z "$dataset" ]] && continue
  out_file="$RESULT_ROOT/${dataset}.json"
  log_file="$RESULT_ROOT/${dataset}.log"
  echo "Evaluating $dataset -> $out_file"
  python evaluate_math.py \
    --base_model "$MODEL_PATH" \
    --dataset "$dataset" \
    --val_n "$VAL_N" \
    --temperature "$EVAL_TEMPERATURE" \
    --max_new_tokens "$EVAL_MAX_NEW_TOKENS" \
    --tensor_parallel_size "$NUM_GPUS" \
    --output_file "$out_file" \
    "${CHECKPOINT_ARGS[@]}" 2>&1 | tee "$log_file"
done
