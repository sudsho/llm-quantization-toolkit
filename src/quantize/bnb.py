"""bitsandbytes wrapper.

Unlike GPTQ / AWQ, bitsandbytes does on-the-fly quantization at load time
through `BitsAndBytesConfig`. There is no separate `.save_quantized()`
step; instead we save a small marker file with the BnB config so that
downstream eval / bench scripts know how to reload the model.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from ..utils import dump_json, get_logger
from .base import QuantizationResult

log = get_logger(__name__)


class BnBQuantizer:
    name = "bnb"

    def quantize(self, model_cfg: dict[str, Any], out_dir: str | Path) -> QuantizationResult:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        model_name = model_cfg["model"]["name"]
        short = model_cfg["model"]["short"]
        bnb = model_cfg["quantize"]["bnb"]
        # the caller decides which scheme; we accept "load_in_8bit" / "load_in_4bit"
        scheme = model_cfg.get("_scheme", bnb["schemes"][0])

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        if scheme == "load_in_8bit":
            qcfg = BitsAndBytesConfig(
                load_in_8bit=True, llm_int8_threshold=6.0, llm_int8_has_fp16_weight=False
            )
            bits = 8
        elif scheme == "load_in_4bit":
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=bnb.get("bnb_4bit_quant_type", "nf4"),
                bnb_4bit_use_double_quant=bnb.get("bnb_4bit_use_double_quant", True),
                bnb_4bit_compute_dtype=getattr(
                    torch, bnb.get("bnb_4bit_compute_dtype", "bfloat16")
                ),
            )
            bits = 4
        else:
            raise ValueError(f"unknown bnb scheme: {scheme}")

        log.info("loading %s with %s", model_name, scheme)
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=qcfg, device_map="auto", torch_dtype=torch.float16
        )
        elapsed = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        log.info("model loaded (%s) in %.1fs", scheme, elapsed)

        # Save tokenizer + a marker so we can reload via eval/bench scripts.
        tok.save_pretrained(str(out))
        marker = {
            "scheme": scheme,
            "model_name": model_name,
            "quantization_config": json.loads(qcfg.to_json_string()),
        }
        dump_json(marker, out / "bnb_config.json")

        return QuantizationResult(
            scheme=f"bnb-{bits}bit",
            model_short=short,
            out_dir=str(out),
            bits=bits,
            group_size=None,
            elapsed_sec=elapsed,
            peak_gpu_mem_bytes=peak,
            notes=f"scheme={scheme}",
            extra={"marker": marker},
        )
