#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

export EVAL_SUITE_ROOT="${EVAL_SUITE_ROOT:-$PROJECT_ROOT/eval_suite}"
export OPSD_EVAL_DATA_ROOT="${OPSD_EVAL_DATA_ROOT:-$PROJECT_ROOT/data/eval}"
export LM_EVAL_CACHE="${LM_EVAL_CACHE:-$PROJECT_ROOT/cache/lm_eval}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PROJECT_ROOT/cache/xdg}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$PROJECT_ROOT/cache/vllm}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_HUB_DISABLE_SYMLINKS_WARNING="${HF_HUB_DISABLE_SYMLINKS_WARNING:-1}"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/cache/tmp}"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"

mkdir -p "$EVAL_SUITE_ROOT" "$OPSD_EVAL_DATA_ROOT" "$LM_EVAL_CACHE" "$XDG_CACHE_HOME" "$VLLM_CACHE_ROOT" "$HF_HOME" "$HF_DATASETS_CACHE" "$TMPDIR"

use_local_proxy_if_requested() {
  if [[ "${USE_LOCAL_7897_PROXY:-0}" == "1" ]]; then
    export http_proxy="${http_proxy:-http://127.0.0.1:${REMOTE_PROXY_PORT:-17897}}"
    export https_proxy="${https_proxy:-$http_proxy}"
    export HTTP_PROXY="$http_proxy"
    export HTTPS_PROXY="$https_proxy"
  fi
}
