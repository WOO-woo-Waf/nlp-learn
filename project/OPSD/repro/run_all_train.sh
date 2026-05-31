#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for method in sft grpo opsd; do
  echo "===== Training $method ====="
  bash "$SCRIPT_DIR/run_train.sh" "$method"
done
