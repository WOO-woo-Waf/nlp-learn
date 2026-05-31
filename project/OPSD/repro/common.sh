#!/usr/bin/env bash
set -euo pipefail

# Shared defaults for the CS310 OPSD/GRPO/SFT reproduction.
# Override any of these when launching, e.g.:
#   CUDA_VISIBLE_DEVICES=1,2,3,4 MAX_STEPS=100 bash repro/run_train.sh opsd

export PROJECT_ROOT="${PROJECT_ROOT:-/home/data/nas_hdd/jinglong/waf/nlp_project_opsd}"
export CODE_DIR="${CODE_DIR:-$PROJECT_ROOT/OPSD}"
export CONDA_ENV="${CONDA_ENV:-/home/data/nas_hdd/jinglong/waf/conda-envs/nlp_waf}"
export MODEL_PATH="${MODEL_PATH:-$PROJECT_ROOT/models/Qwen3-1.7B}"
export OPSD_DATASET_PATH="${OPSD_DATASET_PATH:-$PROJECT_ROOT/data/openthoughts_math_30k_opsd/hf_dataset}"
export OPSD_EVAL_DATA_ROOT="${OPSD_EVAL_DATA_ROOT:-$PROJECT_ROOT/data/eval}"

export OUT_ROOT="${OUT_ROOT:-$PROJECT_ROOT/outputs}"
export LOG_ROOT="${LOG_ROOT:-$PROJECT_ROOT/logs}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$PROJECT_ROOT/cache/modelscope}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export WANDB_DIR="${WANDB_DIR:-$PROJECT_ROOT/wandb}"
export WANDB_MODE="${WANDB_MODE:-offline}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
if [[ -z "${NUM_GPUS:-}" ]]; then
  IFS=',' read -r -a _visible_gpus <<< "$CUDA_VISIBLE_DEVICES"
  export NUM_GPUS="${#_visible_gpus[@]}"
fi

export MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29571}"
export MAX_STEPS="${MAX_STEPS:-100}"
export SAVE_STEPS="${SAVE_STEPS:-25}"
export LOGGING_STEPS="${LOGGING_STEPS:-2}"
export LEARNING_RATE="${LEARNING_RATE:-5e-6}"
export MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-1024}"
export MAX_LENGTH="${MAX_LENGTH:-20000}"
export WANDB_PROJECT="${WANDB_PROJECT:-CS310_OPSD_REPRO}"

mkdir -p "$OUT_ROOT" "$LOG_ROOT" "$HF_HOME" "$MODELSCOPE_CACHE" "$WANDB_DIR"

activate_env() {
  if [[ -f "$CONDA_ENV/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$CONDA_ENV/bin/activate"
  else
    export PATH="$CONDA_ENV/bin:$PATH"
    export VIRTUAL_ENV="$CONDA_ENV"
  fi
}

timestamp() {
  date +"%Y%m%d_%H%M%S"
}

method_output_dir() {
  local method="$1"
  local run_name="$2"
  case "$method" in
    sft) echo "$OUT_ROOT/train/sft/$run_name" ;;
    opsd|grpo) echo "$OUT_ROOT/train/$method" ;;
    *) echo "Unknown method: $method" >&2; return 1 ;;
  esac
}

final_checkpoint_root() {
  local method="$1"
  local run_name="$2"
  case "$method" in
    sft) echo "$OUT_ROOT/train/sft/$run_name" ;;
    opsd|grpo) echo "$OUT_ROOT/train/$method/$run_name" ;;
    *) echo "Unknown method: $method" >&2; return 1 ;;
  esac
}
