"""GPTQ wrapper around auto-gptq 0.8.x.

GPTQ runs per-layer second-order weight rounding with a Hessian estimated
from a calibration set. It is offline; you save the quantized weights and
load them later.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from ..calibration import build_calibration, to_gptq_examples
from ..utils import get_logger
from .base import QuantizationResult

log = get_logger(__name__)


class GPTQQuantizer:
    name = "gptq"

    def quantize(self, model_cfg: dict[str, Any], out_dir: str | Path) -> QuantizationResult:
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
        from transformers import AutoTokenizer

        model_name = model_cfg["model"]["name"]
        short = model_cfg["model"]["short"]
        gq = model_cfg["quantize"]["gptq"]

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        log.info("loading tokenizer for %s", model_name)
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)

        log.info("building calibration: %d x %d", model_cfg["calibration"]["n_samples"],
                 model_cfg["calibration"]["seq_len"])
        samples = build_calibration(
            tokenizer=tok,
            n_samples=model_cfg["calibration"]["n_samples"],
            seq_len=model_cfg["calibration"]["seq_len"],
            dataset_name=model_cfg["calibration"]["dataset"],
            subset=model_cfg["calibration"]["subset"],
            split=model_cfg["calibration"]["split"],
            seed=model_cfg["calibration"]["seed"],
        )
        examples = to_gptq_examples(samples)

        qconf = BaseQuantizeConfig(
            bits=int(gq["bits"]),
            group_size=int(gq["group_size"]),
            desc_act=bool(gq["desc_act"]),
            sym=bool(gq["sym"]),
            damp_percent=float(gq["damp_percent"]),
        )

        log.info("loading model in fp16 for GPTQ pass")
        model = AutoGPTQForCausalLM.from_pretrained(
            model_name, quantize_config=qconf, torch_dtype=torch.float16, device_map="auto"
        )

        # Free up the bf16 weights as soon as the model is loaded into the
        # quantizer; reduces peak memory by a few GB on 70B-class models.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        log.info("running GPTQ on %d examples (bs=1, triton=off)", len(examples))
        model.quantize(examples, batch_size=1, use_triton=False)
        elapsed = time.perf_counter() - t0
        log.info("GPTQ pass done in %.1fs", elapsed)

        peak = (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        )

        log.info("saving quantized weights -> %s", out)
        model.save_quantized(str(out), use_safetensors=True)
        tok.save_pretrained(str(out))

        return QuantizationResult(
            scheme="gptq",
            model_short=short,
            out_dir=str(out),
            bits=int(gq["bits"]),
            group_size=int(gq["group_size"]),
            elapsed_sec=elapsed,
            peak_gpu_mem_bytes=peak,
            notes=f"desc_act={gq['desc_act']} sym={gq['sym']}",
        )
