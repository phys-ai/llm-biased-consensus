#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/scripts/_confirm_costs.sh"
cd "$ROOT_DIR"

MODELS=(
  gpt-4.1-2025-04-14
  gpt-4.1-mini-2025-04-14
  gpt-4.1-nano-2025-04-14
  deepseek-v3-0324
  qwen3-235b-a22b
  qwen3-235b-a22b-instruct-2507
  Mistral-Small-24B-Instruct-2501
  Mistral-7B-Instruct-v0.3
  Meta-Llama-3.1-405B-Instruct-Turbo
  Meta-Llama-3.1-70B-Instruct-Turbo
  Meta-Llama-3.1-8B-Instruct-Turbo
)

for model in "${MODELS[@]}"; do
  for temperature in $(seq 2 2 16); do
    for bias in $(seq 0 2 48); do
      python experiments/synthetic/generate.py \
        --task synthetic --model "$model" --rounds 6 \
        --temperature "$temperature" --h "$bias" --agents 11 --option O \
        --memory 1 --cot 0 --topp 10 --iter 10 --sparse 100 --conf 0 --syc 0 --reason 0
      python experiments/synthetic/generate.py \
        --task gender --model "$model" --rounds 6 \
        --temperature "$temperature" --h "$bias" --agents 11 --option John \
        --memory 1 --cot 0 --topp 10 --iter 10 --sparse 100 --conf 0 --syc 0 --reason 0
    done
  done
done
