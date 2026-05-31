#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=eval_common.sh
source "$SCRIPT_DIR/eval_common.sh"
activate_env
use_local_proxy_if_requested

python "$SCRIPT_DIR/prepare_eval_suite.py"
