#!/usr/bin/env bash
set -euo pipefail

cd /home/data/nas_hdd/jinglong/waf/a5_dpo

while kill -0 "$(cat generate.pid)" 2>/dev/null; do
  sleep 60
done

if [[ ! -s model_outputs.json ]]; then
  echo "model_outputs.json missing or empty"
  exit 1
fi

OPENAI_CLIENT_CONFIG_PATH=/home/data/nas_hdd/jinglong/waf/a5_dpo/openai_configs.yaml \
HF_ENDPOINT=https://huggingface.co \
/home/data/nas_hdd/jinglong/waf/conda-envs/nlp_waf/bin/alpaca_eval evaluate \
  --model_outputs /home/data/nas_hdd/jinglong/waf/a5_dpo/model_outputs.json \
  --reference_outputs /home/data/nas_hdd/jinglong/waf/a5_dpo/reference_outputs.json \
  --annotators_config /home/data/nas_hdd/jinglong/waf/a5_dpo/qwen_judge
