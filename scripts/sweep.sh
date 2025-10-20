#!/usr/bin/env bash
# Run the full grid: 3 models x 5 schemes.
# Skips combinations that already have a fresh eval.json under results/runs/.
set -euo pipefail

MODELS=("configs/llama3-8b.yaml" "configs/qwen2-7b.yaml" "configs/mistral-7b.yaml")
SCHEMES=("fp16" "gptq" "awq" "bnb-8bit" "bnb-4bit")

for cfg in "${MODELS[@]}"; do
    for sc in "${SCHEMES[@]}"; do
        echo "=========================================="
        echo "  $cfg :: $sc"
        echo "=========================================="
        bash scripts/run_full_pipeline.sh "$cfg" "$sc" || {
            echo "WARN: run failed for $cfg / $sc"
        }
    done
done

python -m src.visualize
echo "sweep complete; see results/matrix.md"
