#!/usr/bin/env bash
# Launch vLLM OpenAI-compatible server with the right --quantization flag.
#
# Usage:
#   bash scripts/serve.sh <model_path_or_id> <scheme> [<port>]
#
# Examples:
#   bash scripts/serve.sh results/quantized/llama3-8b/gptq gptq 8000
#   bash scripts/serve.sh meta-llama/Llama-3.2-8B-Instruct bnb-4bit 8000
set -euo pipefail

MODEL="${1:?model path or hf id}"
SCHEME="${2:-fp16}"
PORT="${3:-8000}"

QUANT_ARG=""
case "$SCHEME" in
    gptq)      QUANT_ARG="--quantization gptq_marlin" ;;
    awq)       QUANT_ARG="--quantization awq_marlin" ;;
    bnb-8bit|bnb-4bit) QUANT_ARG="--quantization bitsandbytes" ;;
    fp16|bf16|auto) QUANT_ARG="" ;;
    *) echo "unknown scheme: $SCHEME" >&2; exit 1 ;;
esac

exec python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --port "$PORT" \
    --dtype auto \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs 64 \
    $QUANT_ARG
