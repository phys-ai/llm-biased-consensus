#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/scripts/_confirm_costs.sh"
cd "$ROOT_DIR"

for temperature in $(seq 0 1 15); do
  python experiments/real_world/generate_investment.py \
    --model gpt-4.1-nano-2025-04-14 --option no \
    --output-dir outputs/investment/homogeneous \
    --temperature "$temperature" --agents 6 --rounds 7 --memory 1 \
    --cot 0 --topp 10 --iter 50 --sparse 100 --conf 0 --syc 0 --reason 0
done

python experiments/real_world/generate_investment_heterogeneous.py \
  --model gpt-4.1-nano-2025-04-14 --option no --temperature 0 \
  --output-dir outputs/investment/heterogeneous \
  --Ts 14,14,15,15,16,16 --agents 6 --rounds 7 --memory 1 \
  --cot 0 --topp 10 --iter 50 --sparse 100 --conf 0 --syc 0 --reason 0
