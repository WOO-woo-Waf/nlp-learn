#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash repro/run_opsd4b_math_eval.sh {base|grpo}" >&2
  exit 2
fi

TARGET="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CONDA_ENV="${CONDA_ENV:-/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf}"
export MODEL_PATH="${MODEL_PATH:-/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/models/Qwen3-4B}"

# shellcheck source=eval_common.sh
source "$SCRIPT_DIR/eval_common.sh"
# shellcheck source=opsd4b_paths.sh
source "$SCRIPT_DIR/opsd4b_paths.sh"
activate_env

cd "$CODE_DIR/eval"

MATH_DATASETS="${MATH_DATASETS:-math500,aime24,aime25,hmmt25}"
VAL_N="${VAL_N:-4}"
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-4096}"
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-1.0}"
EVAL_GPU_MEMORY_UTILIZATION="${EVAL_GPU_MEMORY_UTILIZATION:-0.45}"
EVAL_MAX_MODEL_LEN="${EVAL_MAX_MODEL_LEN:-8192}"
RUN_ID="${RUN_ID:-${TARGET}_math_qwen3_4b_$(date +%Y%m%d_%H%M%S)}"
RESULT_ROOT="${OUT_ROOT}/eval_math/${RUN_ID}"
mkdir -p "$RESULT_ROOT"

CHECKPOINT_ARGS=()
case "$TARGET" in
  base)
    ;;
  grpo)
    check_lora_checkpoint "$GRPO4B_CKPT" || { echo "Missing GRPO checkpoint: $GRPO4B_CKPT" >&2; exit 1; }
    CHECKPOINT_ARGS=(--checkpoint_dir "$GRPO4B_CKPT")
    ;;
  *)
    echo "Unknown target: $TARGET" >&2
    exit 2
    ;;
esac

echo "target=$TARGET"
echo "base_model=$MODEL_PATH"
echo "checkpoint=${CHECKPOINT_ARGS[*]:-none}"
echo "result_root=$RESULT_ROOT"
echo "gpu_memory_utilization=$EVAL_GPU_MEMORY_UTILIZATION"
echo "max_model_len=$EVAL_MAX_MODEL_LEN"

IFS=',' read -ra DATASETS <<< "$MATH_DATASETS"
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
    --gpu_memory_utilization "$EVAL_GPU_MEMORY_UTILIZATION" \
    --max_model_len "$EVAL_MAX_MODEL_LEN" \
    --output_file "$out_file" \
    "${CHECKPOINT_ARGS[@]}" 2>&1 | tee "$log_file"
done
