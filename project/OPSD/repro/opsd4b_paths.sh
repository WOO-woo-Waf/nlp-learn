#!/usr/bin/env bash
set -euo pipefail

export QWEN3_4B_MODEL="${QWEN3_4B_MODEL:-/home/data/nas_hdd/jinglong/waf/nlp_project_opsd/models/Qwen3-4B}"
export GRPO4B_RUN="${GRPO4B_RUN:-/home/data/nas_hdd/cbx/AR+RL/OPSD/output/Qwen34b-GRPO/qwen4b-2epoch}"
export GRPO4B_STEP="${GRPO4B_STEP:-150}"
export GRPO4B_CKPT="${GRPO4B_CKPT:-$GRPO4B_RUN/checkpoint-$GRPO4B_STEP}"

check_lora_checkpoint() {
  local path="$1"
  [[ -f "$path/adapter_config.json" ]] && [[ -f "$path/adapter_model.safetensors" ]]
}
