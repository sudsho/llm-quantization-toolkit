#!/usr/bin/env bash
# Run GPTQ + AWQ + bnb-4bit + bnb-8bit for one config.
set -euo pipefail

CFG="${1:?config yaml}"

for SC in gptq awq bnb-8bit bnb-4bit; do
    echo "=== $CFG :: $SC"
    python -m src.quantize_cli --config "$CFG" --scheme "$SC" || {
        echo "WARN: $SC failed for $CFG; continuing"
    }
done
