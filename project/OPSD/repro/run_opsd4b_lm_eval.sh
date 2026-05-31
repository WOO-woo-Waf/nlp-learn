#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash repro/run_opsd4b_lm_eval.sh {base|grpo}" >&2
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

case "$TARGET" in
  base)
    unset LORA_PATH
    ;;
  grpo)
    check_lora_checkpoint "$GRPO4B_CKPT" || { echo "Missing GRPO checkpoint: $GRPO4B_CKPT" >&2; exit 1; }
    export LORA_PATH="$GRPO4B_CKPT"
    ;;
  *)
    echo "Unknown target: $TARGET" >&2
    exit 2
    ;;
esac

export RUN_ID="${RUN_ID:-${TARGET}_qwen3_4b_$(date +%Y%m%d_%H%M%S)}"
export TASKS="${TASKS:-mmlu,mmlu_pro}"
export MAX_LORA_RANK="${MAX_LORA_RANK:-64}"

bash "$SCRIPT_DIR/run_lm_eval.sh"
