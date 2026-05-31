#!/usr/bin/env bash
set -euo pipefail

cd /home/data/nas_hdd/jinglong/waf/nlp_lab11

PYTHON=/home/data/nas_hdd/jinglong/waf/conda-envs/nlp_waf/bin/python

MODEL="${1:-qwen3}"
MODE="${2:-cot}"
MAX_NEW_TOKENS="${3:-256}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
"$PYTHON" t1_run.py \
  --model "$MODEL" \
  --mode "$MODE" \
  --max-new-tokens "$MAX_NEW_TOKENS"
