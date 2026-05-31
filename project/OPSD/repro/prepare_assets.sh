#!/usr/bin/env bash
set -euo pipefail

# Prepare all reusable assets under PROJECT_ROOT.
# This script does not start training.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"
activate_env

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_HUB_DISABLE_SYMLINKS_WARNING="${HF_HUB_DISABLE_SYMLINKS_WARNING:-1}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-1.7B}"
SOURCE_MODEL_DIR="${SOURCE_MODEL_DIR:-/home/data/nas_hdd/jinglong/waf/nlp_lab11/Qwen3-1.7B}"

mkdir -p "$PROJECT_ROOT/models" "$PROJECT_ROOT/data" "$MODELSCOPE_CACHE" "$HF_DATASETS_CACHE"

model_ready() {
  [[ -f "$MODEL_PATH/config.json" ]] &&
  [[ -f "$MODEL_PATH/tokenizer.json" ]] &&
  compgen -G "$MODEL_PATH/*.safetensors" >/dev/null
}

if model_ready; then
  echo "Model already prepared: $MODEL_PATH"
elif [[ -d "$SOURCE_MODEL_DIR" ]] && [[ -f "$SOURCE_MODEL_DIR/config.json" ]]; then
  echo "Copying existing ModelScope model into project folder:"
  echo "  from: $SOURCE_MODEL_DIR"
  echo "  to:   $MODEL_PATH"
  mkdir -p "$MODEL_PATH"
  rsync -a "$SOURCE_MODEL_DIR/" "$MODEL_PATH/"
elif python -c "import modelscope" >/dev/null 2>&1; then
  echo "Downloading model from ModelScope: $MODEL_ID"
  python - <<PY
from modelscope.hub.snapshot_download import snapshot_download
snapshot_download(
    model_id="${MODEL_ID}",
    cache_dir="${MODELSCOPE_CACHE}",
    local_dir="${MODEL_PATH}",
)
PY
else
  echo "modelscope is not installed in $CONDA_ENV" >&2
  echo "Install it first: $CONDA_ENV/bin/pip install modelscope" >&2
  exit 1
fi

python "$SCRIPT_DIR/prepare_datasets.py"

cat > "$PROJECT_ROOT/ASSETS_READY.txt" <<EOF
Prepared at: $(date -Iseconds)
Project root: $PROJECT_ROOT
Model path: $MODEL_PATH
Training dataset: $OPSD_DATASET_PATH
Eval data root: $OPSD_EVAL_DATA_ROOT
HF endpoint: $HF_ENDPOINT
HF cache: $HF_HOME
ModelScope cache: $MODELSCOPE_CACHE
EOF

echo
echo "Assets are ready under $PROJECT_ROOT"
cat "$PROJECT_ROOT/ASSETS_READY.txt"
