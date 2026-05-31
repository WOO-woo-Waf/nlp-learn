#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

export EVAL_SUITE_ROOT="${EVAL_SUITE_ROOT:-$PROJECT_ROOT/eval_suite}"
export LM_EVAL_CACHE="${LM_EVAL_CACHE:-$PROJECT_ROOT/cache/lm_eval}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_TELEMETRY="${HF_HUB_DISABLE_TELEMETRY:-1}"
export HF_HUB_DISABLE_SYMLINKS_WARNING="${HF_HUB_DISABLE_SYMLINKS_WARNING:-1}"
export TMPDIR="${TMPDIR:-$PROJECT_ROOT/cache/tmp}"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"

mkdir -p "$EVAL_SUITE_ROOT" "$LM_EVAL_CACHE" "$HF_HOME" "$HF_DATASETS_CACHE" "$TMPDIR"

use_local_proxy_if_requested() {
  if [[ "${USE_LOCAL_7897_PROXY:-0}" == "1" ]]; then
    export http_proxy="${http_proxy:-http://127.0.0.1:${REMOTE_PROXY_PORT:-17897}}"
    export https_proxy="${https_proxy:-$http_proxy}"
    export HTTP_PROXY="$http_proxy"
    export HTTPS_PROXY="$https_proxy"
  fi
}
