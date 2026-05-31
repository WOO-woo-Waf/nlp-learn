#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

echo "Project root: $PROJECT_ROOT"
echo "Code dir:     $CODE_DIR"
echo "Conda env:    $CONDA_ENV"
echo "Model path:   $MODEL_PATH"
echo "Train data:   $OPSD_DATASET_PATH"
echo "Eval data:    $OPSD_EVAL_DATA_ROOT"
echo "GPUs:         $CUDA_VISIBLE_DEVICES"
echo

if [[ ! -x "$CONDA_ENV/bin/python" ]]; then
  echo "Missing python executable in CONDA_ENV: $CONDA_ENV/bin/python" >&2
  exit 1
fi

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "MODEL_PATH does not exist: $MODEL_PATH" >&2
  echo "Run: bash repro/prepare_assets.sh" >&2
fi

if [[ ! -d "$OPSD_DATASET_PATH" ]]; then
  echo "OPSD_DATASET_PATH does not exist: $OPSD_DATASET_PATH" >&2
  echo "Run: bash repro/prepare_assets.sh" >&2
fi

"$CONDA_ENV/bin/python" -V
"$CONDA_ENV/bin/python" - <<'PY'
import importlib.metadata as md

required = {
    "torch": "2.8.0",
    "accelerate": "1.11.0",
    "transformers": "4.57.1",
    "trl": "0.26.0",
    "datasets": "3.6.0",
    "deepspeed": "0.18.2",
    "peft": "0.17.1",
    "vllm": "0.11.0",
    "math-verify": "0.8.0",
}

missing = []
for pkg, expected in required.items():
    try:
        installed = md.version(pkg)
    except md.PackageNotFoundError:
        installed = None
        missing.append(pkg)
    status = "OK" if installed == expected else "CHECK"
    print(f"{pkg:14} installed={installed or 'MISSING':12} expected={expected:8} {status}")

if missing:
    print("\nMissing packages:", ", ".join(missing))
    print("Install with: pip install -r repro/requirements_opsd.txt")
PY

echo
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader || true
