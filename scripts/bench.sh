#!/usr/bin/env bash
# Run latency / throughput benchmark against a running vLLM server.
#
# Usage:
#   bash scripts/bench.sh configs/llama3-8b.yaml gptq http://127.0.0.1:8000
set -euo pipefail

CFG="${1:?config yaml}"
SCHEME="${2:?scheme}"
URL="${3:-http://127.0.0.1:8000}"

python -m src.benchmark --config "$CFG" --scheme "$SCHEME" --base-url "$URL"
