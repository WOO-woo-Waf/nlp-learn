#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=eval_common.sh
source "$SCRIPT_DIR/eval_common.sh"
activate_env
use_local_proxy_if_requested

export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PROJECT_ROOT/cache/pip}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export PIP_EXTRA_INDEX_URL="${PIP_EXTRA_INDEX_URL:-https://pypi.org/simple}"

python -m pip install -r "$SCRIPT_DIR/requirements_eval.txt"
python - <<'PY'
import importlib.metadata as md
for pkg in ["lm_eval", "modelscope", "vllm", "transformers", "datasets"]:
    try:
        print(pkg, md.version(pkg.replace("_", "-")))
    except Exception as exc:
        print(pkg, "CHECK", exc)
PY
