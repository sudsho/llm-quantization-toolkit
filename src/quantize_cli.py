"""CLI entrypoint to run a quantization scheme on a model config.

Usage:
    python -m src.quantize_cli --config configs/llama3-8b.yaml --scheme gptq
    python -m src.quantize_cli --config configs/qwen2-7b.yaml --scheme bnb-4bit
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config, model_short
from .quantize.base import get_quantizer
from .utils import RESULTS, dump_json, get_logger

log = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser("quantize-cli")
    p.add_argument("--config", required=True, help="path to model yaml")
    p.add_argument(
        "--scheme",
        required=True,
        choices=["gptq", "awq", "bnb-8bit", "bnb-4bit"],
        help="quantization scheme",
    )
    p.add_argument("--out", default=None, help="override output dir")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    short = model_short(cfg)
    scheme = args.scheme

    out = Path(args.out) if args.out else RESULTS / "quantized" / short / scheme
    out.mkdir(parents=True, exist_ok=True)

    if scheme.startswith("bnb"):
        cfg["_scheme"] = "load_in_8bit" if scheme.endswith("8bit") else "load_in_4bit"

    q = get_quantizer(scheme)
    log.info("scheme=%s model=%s out=%s", scheme, short, out)
    res = q.quantize(cfg, out)

    summary_path = out / "quant_summary.json"
    dump_json(res.to_dict(), summary_path)
    log.info("wrote summary -> %s", summary_path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
