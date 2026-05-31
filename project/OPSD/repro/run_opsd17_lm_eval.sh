#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash repro/run_opsd17_lm_eval.sh {base|opsd|grpo}" >&2
  exit 2
fi

TARGET="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=eval_common.sh
source "$SCRIPT_DIR/eval_common.sh"
# shellcheck source=opsd17_paths.sh
source "$SCRIPT_DIR/opsd17_paths.sh"

case "$TARGET" in
  base)
    unset LORA_PATH
    ;;
  opsd)
    check_lora_checkpoint "$OPSD17_CKPT" || { echo "Missing OPSD checkpoint: $OPSD17_CKPT" >&2; exit 1; }
    export LORA_PATH="$OPSD17_CKPT"
    ;;
  grpo)
    check_lora_checkpoint "$GRPO17_CKPT" || { echo "Missing GRPO checkpoint: $GRPO17_CKPT" >&2; exit 1; }
    export LORA_PATH="$GRPO17_CKPT"
    ;;
  *)
    echo "Unknown target: $TARGET" >&2
    exit 2
    ;;
esac

export RUN_ID="${RUN_ID:-${TARGET}_qwen3_1p7b_$(date +%Y%m%d_%H%M%S)}"
export TASKS="${TASKS:-mmlu,mmlu_pro}"
export MAX_LORA_RANK="${MAX_LORA_RANK:-64}"

bash "$SCRIPT_DIR/run_lm_eval.sh"
