#!/usr/bin/env bash
# End-to-end: quantize -> serve -> bench -> eval -> visualize for one (model, scheme).
#
# Usage:
#   bash scripts/run_full_pipeline.sh configs/llama3-8b.yaml gptq
#
# Notes:
# - Spawns vLLM in the background, waits for /health, runs bench + eval, then SIGTERMs vLLM.
# - For bnb schemes we skip the quantize step (BnB does load-time quant) and serve the
#   HF id directly.
set -euo pipefail

CFG="${1:?config yaml}"
SCHEME="${2:?scheme}"
PORT="${PORT:-8000}"
URL="http://127.0.0.1:${PORT}"

MODEL_NAME=$(python -c "import yaml,sys;print(yaml.safe_load(open('$CFG'))['model']['name'])")
MODEL_SHORT=$(python -c "import yaml,sys;print(yaml.safe_load(open('$CFG'))['model']['short'])")

case "$SCHEME" in
    gptq|awq)
        OUT_DIR="results/quantized/${MODEL_SHORT}/${SCHEME}"
        if [ ! -f "${OUT_DIR}/quant_summary.json" ]; then
            echo "[1/4] quantize"
            bash scripts/quantize.sh "$CFG" "$SCHEME"
        else
            echo "[1/4] quantize (skipped, already exists)"
        fi
        SERVE_PATH="$OUT_DIR"
        ;;
    bnb-8bit|bnb-4bit)
        echo "[1/4] quantize (bnb does load-time quant; skipping save step)"
        SERVE_PATH="$MODEL_NAME"
        ;;
    fp16)
        echo "[1/4] quantize (fp16 baseline; no-op)"
        SERVE_PATH="$MODEL_NAME"
        ;;
    *)
        echo "unknown scheme: $SCHEME" >&2
        exit 1
        ;;
esac

echo "[2/4] serve in background"
LOG=results/runs/${MODEL_SHORT}/${SCHEME}/vllm.log
mkdir -p "$(dirname "$LOG")"
bash scripts/serve.sh "$SERVE_PATH" "$SCHEME" "$PORT" > "$LOG" 2>&1 &
VLLM_PID=$!
trap 'kill -TERM '"$VLLM_PID"' 2>/dev/null || true' EXIT

echo "waiting for $URL/health (timeout 600s)..."
for _ in $(seq 1 120); do
    if curl -sf "${URL}/health" >/dev/null; then break; fi
    sleep 5
done

echo "[3/4] bench"
bash scripts/bench.sh "$CFG" "$SCHEME" "$URL"

echo "[4/4] eval"
bash scripts/eval.sh "$CFG" "$SCHEME" "$SERVE_PATH"

echo "rolling up matrix..."
python -m src.visualize
echo "done."
