#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/scripts/_confirm_costs.sh"
cd "$ROOT_DIR"

GROUPS=(
  "gpt-4.1-nano-2025-04-14,gpt-4.1-nano-2025-04-14,gpt-4.1-nano-2025-04-14"
  "Meta-Llama-3.1-405B-Instruct-Turbo,Meta-Llama-3.1-405B-Instruct-Turbo,Meta-Llama-3.1-405B-Instruct-Turbo"
  "deepseek-v3-0324,deepseek-v3-0324,deepseek-v3-0324"
  "gpt-4.1-nano-2025-04-14,gpt-4.1-nano-2025-04-14,Meta-Llama-3.1-405B-Instruct-Turbo"
  "Meta-Llama-3.1-405B-Instruct-Turbo,Meta-Llama-3.1-405B-Instruct-Turbo,gpt-4.1-nano-2025-04-14"
  "deepseek-v3-0324,deepseek-v3-0324,gpt-4.1-nano-2025-04-14"
)

for bias in $(seq 0 2 42); do
  for models in "${GROUPS[@]}"; do
    python experiments/synthetic/generate.py \
      --task synthetic --models "$models" --rounds 4 \
      --temperature 12 --h "$bias" --agents 3 --option O \
      --memory 1 --cot 0 --topp 10 --iter 20 --sparse 100 --conf 0 --syc 0 --reason 0
  done
done
