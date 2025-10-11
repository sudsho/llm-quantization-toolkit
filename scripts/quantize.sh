#!/usr/bin/env bash
# Quantize a model with one of the supported schemes.
#
# Usage:
#   bash scripts/quantize.sh configs/llama3-8b.yaml gptq
#   bash scripts/quantize.sh configs/qwen2-7b.yaml awq
#   bash scripts/quantize.sh configs/mistral-7b.yaml bnb-4bit
set -euo pipefail

CFG="${1:-configs/llama3-8b.yaml}"
SCHEME="${2:-gptq}"

if [ ! -f "$CFG" ]; then
    echo "config not found: $CFG" >&2
    exit 1
fi

case "$SCHEME" in
    gptq|awq|bnb-8bit|bnb-4bit) ;;
    *) echo "unknown scheme: $SCHEME (gptq|awq|bnb-8bit|bnb-4bit)" >&2; exit 1 ;;
esac

python -m src.quantize_cli --config "$CFG" --scheme "$SCHEME"
