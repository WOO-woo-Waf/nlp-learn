#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/home/data/nas_hdd/jinglong/waf/nlp_project_opsd
ENV_PY=/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf/bin/python

mkdir -p \
  "$PROJECT_ROOT/models/Qwen3-4B" \
  "$PROJECT_ROOT/logs" \
  "$PROJECT_ROOT/cache/modelscope" \
  "$PROJECT_ROOT/cache/huggingface" \
  "$PROJECT_ROOT/cache/tmp"

export MODELSCOPE_CACHE="$PROJECT_ROOT/cache/modelscope"
export HF_HOME="$PROJECT_ROOT/cache/huggingface"
export TRANSFORMERS_CACHE="$PROJECT_ROOT/cache/huggingface/transformers"
export TMPDIR="$PROJECT_ROOT/cache/tmp"

nohup "$ENV_PY" "$PROJECT_ROOT/OPSD/scripts/download_qwen3_4b.py" \
  > "$PROJECT_ROOT/logs/download_qwen3_4b_modelscope.log" 2>&1 &

echo "$!" > "$PROJECT_ROOT/logs/download_qwen3_4b_modelscope.pid"
echo "started_pid=$(cat "$PROJECT_ROOT/logs/download_qwen3_4b_modelscope.pid")"
sleep 2
tail -30 "$PROJECT_ROOT/logs/download_qwen3_4b_modelscope.log"
