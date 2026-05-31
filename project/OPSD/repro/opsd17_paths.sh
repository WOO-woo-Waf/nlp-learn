#!/usr/bin/env bash
set -euo pipefail

export CBX_OUTPUT17_ROOT="${CBX_OUTPUT17_ROOT:-/home/data/nas_hdd/cbx/AR+RL/OPSD/output1.7}"
export OPSD17_RUN="${OPSD17_RUN:-$CBX_OUTPUT17_ROOT/opsd1.7/qwen31b_gen1024_fixteacher_temp11_forwardbeta0_clip005}"
export GRPO17_RUN="${GRPO17_RUN:-$CBX_OUTPUT17_ROOT/GRPO_1_7/qwen1.7b-2epoch}"
export OPSD17_STEP="${OPSD17_STEP:-125}"
export GRPO17_STEP="${GRPO17_STEP:-125}"
export OPSD17_CKPT="${OPSD17_CKPT:-$OPSD17_RUN/checkpoint-$OPSD17_STEP}"
export GRPO17_CKPT="${GRPO17_CKPT:-$GRPO17_RUN/checkpoint-$GRPO17_STEP}"

check_lora_checkpoint() {
  local path="$1"
  [[ -f "$path/adapter_config.json" ]] && [[ -f "$path/adapter_model.safetensors" ]]
}
