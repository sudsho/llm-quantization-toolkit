#!/usr/bin/env bash
# Run perplexity + lm-eval-harness on a model.
#
# Usage:
#   bash scripts/eval.sh configs/llama3-8b.yaml gptq results/quantized/llama3-8b/gptq
#   bash scripts/eval.sh configs/qwen2-7b.yaml fp16 Qwen/Qwen2.5-7B-Instruct
set -euo pipefail

CFG="${1:?config yaml}"
SCHEME="${2:?scheme}"
PATH_OR_ID="${3:?model path or hf id}"
LIMIT="${LIMIT:-}"

EXTRA=""
if [ -n "$LIMIT" ]; then
    EXTRA="--limit $LIMIT"
fi

python -m src.eval --config "$CFG" --scheme "$SCHEME" --model-path "$PATH_OR_ID" $EXTRA
