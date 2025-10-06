"""AWQ (activation-aware weight quantization) via autoawq 0.2.7.

AWQ scales the weights of the K most salient channels (those with large
input activation magnitudes) before rounding. The quant config dict
follows autoawq's convention: w_bit / q_group_size / zero_point / version.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from ..calibration import build_calibration, to_awq_examples
from ..utils import get_logger
from .base import QuantizationResult

log = get_logger(__name__)


class AWQQuantizer:
    name = "awq"

    def quantize(self, model_cfg: dict[str, Any], out_dir: str | Path) -> QuantizationResult:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer

        model_name = model_cfg["model"]["name"]
        short = model_cfg["model"]["short"]
        aw = model_cfg["quantize"]["awq"]

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        log.info("loading tokenizer for %s", model_name)
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False, use_fast=True)

        samples = build_calibration(
            tokenizer=tok,
            n_samples=model_cfg["calibration"]["n_samples"],
            seq_len=model_cfg["calibration"]["seq_len"],
            dataset_name=model_cfg["calibration"]["dataset"],
            subset=model_cfg["calibration"]["subset"],
            split=model_cfg["calibration"]["split"],
            seed=model_cfg["calibration"]["seed"],
        )
        calib_data = to_awq_examples(samples)

        log.info("loading model fp16 for AWQ")
        model = AutoAWQForCausalLM.from_pretrained(
            model_name, safetensors=True, device_map="auto"
        )

        quant_config = {
            "w_bit": int(aw["bits"]),
            "q_group_size": int(aw["group_size"]),
            "zero_point": bool(aw["zero_point"]),
            "version": str(aw["version"]).upper(),
        }

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        log.info("running AWQ scale search on %d strings", len(calib_data))
        model.quantize(tok, quant_config=quant_config, calib_data=calib_data)
        elapsed = time.perf_counter() - t0
        log.info("AWQ done in %.1fs", elapsed)

        peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None

        log.info("saving AWQ weights -> %s", out)
        model.save_quantized(str(out))
        tok.save_pretrained(str(out))

        return QuantizationResult(
            scheme="awq",
            model_short=short,
            out_dir=str(out),
            bits=int(aw["bits"]),
            group_size=int(aw["group_size"]),
            elapsed_sec=elapsed,
            peak_gpu_mem_bytes=peak,
            notes=f"version={quant_config['version']} zp={aw['zero_point']}",
            extra={"quant_config": quant_config},
        )
