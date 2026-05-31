#!/usr/bin/env bash
set -euo pipefail

# Build an isolated OPSD environment without mutating the shared nlp_waf env.
# This can take a while because torch/vLLM/flash-attn are large.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-/home/data/nas_hdd/jinglong/waf/nlp_project_opsd}"
OPSD_ENV="${OPSD_ENV:-/home/data/nas_hdd/jinglong/waf/conda-envs/opsd_waf}"
PYTHON_BIN="${PYTHON_BIN:-/home/data/nas_hdd/jinglong/waf/conda-envs/nlp_waf/bin/python}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PROJECT_ROOT/cache/pip}"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/cache/tmp}"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export PIP_EXTRA_INDEX_URL="${PIP_EXTRA_INDEX_URL:-https://pypi.org/simple}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$PROJECT_ROOT/cache/modelscope}"

mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" "$HF_HOME" "$MODELSCOPE_CACHE"

if [[ -x "$OPSD_ENV/bin/python" ]]; then
  echo "Environment already exists: $OPSD_ENV"
else
  if command -v conda >/dev/null 2>&1; then
    conda create -y -p "$OPSD_ENV" python=3.10 pip
  else
    "$PYTHON_BIN" -m venv "$OPSD_ENV"
  fi
fi

# shellcheck disable=SC1091
source "$OPSD_ENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel packaging ninja
python -m pip install -r "$SCRIPT_DIR/requirements_opsd.txt"

if [[ "${SKIP_FLASH_ATTN:-0}" != "1" ]]; then
  python -m pip install flash-attn==2.8.3 --no-build-isolation
else
  echo "Skipping flash-attn because SKIP_FLASH_ATTN=1"
fi

echo
echo "Done. Use this env with:"
echo "  CONDA_ENV=$OPSD_ENV bash repro/check_env.sh"
echo "  CONDA_ENV=$OPSD_ENV bash repro/run_train.sh opsd"
