#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/home/data/nas_hdd/jinglong/waf/nlp_project_opsd
CODE_DIR="$PROJECT_ROOT/OPSD"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export NUM_GPUS="${NUM_GPUS:-1}"
export CONDA_ENV="${CONDA_ENV:-/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf}"
export TASKS="${TASKS:-gsm8k,arc_challenge,hellaswag,truthfulqa_mc2}"
export MAX_LORA_RANK="${MAX_LORA_RANK:-64}"

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/opsd4b_extra_eval_${RUN_STAMP}.log"

{
  echo "started_at=$(date -Is)"
  echo "cuda_visible_devices=$CUDA_VISIBLE_DEVICES"
  echo "tasks=$TASKS"
  cd "$CODE_DIR"

  RUN_ID="qwen3_4b_extra_${RUN_STAMP}_base" bash repro/run_opsd4b_lm_eval.sh base
  RUN_ID="qwen3_4b_extra_${RUN_STAMP}_grpo" bash repro/run_opsd4b_lm_eval.sh grpo

  echo "finished_at=$(date -Is)"
} > "$LOG_FILE" 2>&1
