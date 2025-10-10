"""Eval driver: lm-eval-harness wrapper + perplexity.

Runs `lm_eval.simple_evaluate` for tasks listed in the model config and
combines its output with our perplexity number, then writes a JSON to
results/runs/<model>/<scheme>/<stamp>/eval.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from .config import load_config, model_short
from .utils import dump_json, get_logger, run_dir

log = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser("eval-driver")
    p.add_argument("--config", required=True)
    p.add_argument("--scheme", required=True,
                   choices=["fp16", "gptq", "awq", "bnb-8bit", "bnb-4bit"])
    p.add_argument("--model-path", required=True,
                   help="HF id or local path to the (possibly quantized) model")
    p.add_argument("--ppl-only", action="store_true", help="skip lm-eval tasks")
    p.add_argument("--limit", type=int, default=None,
                   help="lm-eval --limit (debug)")
    p.add_argument("--out", default=None, help="override output dir")
    return p.parse_args(argv)


def _load_for_eval(model_path: str, scheme: str):
    """Load a HF model for offline eval (not via vLLM)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if scheme == "bnb-8bit":
        from transformers import BitsAndBytesConfig
        qc = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, quantization_config=qc, device_map="auto"
        )
    elif scheme == "bnb-4bit":
        from transformers import BitsAndBytesConfig
        qc = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path, quantization_config=qc, device_map="auto"
        )
    else:
        # gptq / awq saved dirs and fp16 all load through transformers
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map="auto"
        )
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    return model, tok


def run_lm_eval(
    model_path: str,
    tasks: list[str],
    num_fewshot: dict[str, int],
    limit: int | None = None,
) -> dict[str, Any]:
    """Run lm-evaluation-harness on the given (HF) model path."""
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    log.info("running lm-eval tasks=%s", tasks)
    lm = HFLM(pretrained=model_path, dtype="float16")
    out = simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=None,        # per-task overrides via task_args below
        limit=limit,
        task_manager=None,
    )
    # lm-eval returns nested dicts; we keep the "results" subtree.
    return {"results": out.get("results", {}), "n_fewshot": num_fewshot}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    short = model_short(cfg)

    out = Path(args.out) if args.out else run_dir(short, args.scheme)
    summary: dict[str, Any] = {"model_short": short, "scheme": args.scheme,
                               "model_path": args.model_path}

    log.info("loading model for ppl: %s", args.model_path)
    model, tok = _load_for_eval(args.model_path, args.scheme)
    from .perplexity import wikitext_perplexity
    ppl = wikitext_perplexity(
        model, tok,
        seq_len=int(cfg["calibration"]["seq_len"]),
        dataset_name=cfg["eval"]["perplexity_dataset"],
        subset=cfg["eval"]["perplexity_subset"],
    )
    summary["perplexity"] = ppl

    if not args.ppl_only:
        summary["lm_eval"] = run_lm_eval(
            args.model_path,
            tasks=list(cfg["eval"]["lm_eval_tasks"]),
            num_fewshot=dict(cfg["eval"]["num_fewshot"]),
            limit=args.limit,
        )

    dump_json(summary, out / "eval.json")
    log.info("wrote %s", out / "eval.json")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
