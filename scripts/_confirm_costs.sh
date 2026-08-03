#!/usr/bin/env bash
set -euo pipefail

if [[ "${CONFIRM_API_COSTS:-}" != "1" ]]; then
  echo "This script launches a large paid-API sweep. Re-run with CONFIRM_API_COSTS=1 after reviewing it."
  exit 2
fi
