#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/scripts/_confirm_costs.sh"
cd "$ROOT_DIR"

for temperature in $(seq 0 1 15); do
  python experiments/real_world/generate_judge.py \
    --model gpt-3.5-turbo-1106 --answer_file MT-Bench \
    --output-dir outputs/judge/homogeneous \
    --temperature "$temperature" --agents 10 --rounds 7 --memory 1 \
    --cot 0 --topp 10 --sparse 100 --conf 0 --syc 0 --reason 0
done

python experiments/real_world/generate_judge_heterogeneous.py \
  --model gpt-3.5-turbo-1106 --answer_file MT-Bench --temperature 0 \
  --output-dir outputs/judge/heterogeneous \
  --Ts 17,17,16,16,15,15,14,14,13,13 --agents 10 --rounds 7 --memory 1 \
  --cot 0 --topp 10 --sparse 100 --conf 0 --syc 0 --reason 0
