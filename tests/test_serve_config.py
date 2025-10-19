"""Unit tests for vllm config builder + the quantization flag mapping."""
from __future__ import annotations

import pytest

from src.serve.vllm_config import build_vllm_args, vllm_quantization_flag


def test_quant_flag_mapping():
    assert vllm_quantization_flag("gptq") == "gptq_marlin"
    assert vllm_quantization_flag("awq") == "awq_marlin"
    assert vllm_quantization_flag("bnb-4bit") == "bitsandbytes"
    assert vllm_quantization_flag("bnb-8bit") == "bitsandbytes"
    assert vllm_quantization_flag("fp16") is None
    assert vllm_quantization_flag("auto") is None
    with pytest.raises(ValueError):
        vllm_quantization_flag("nf42")


def test_build_args_gptq():
    serve_cfg = {"dtype": "auto", "max_model_len": 4096,
                 "gpu_memory_utilization": 0.9, "max_num_seqs": 64}
    args = build_vllm_args("/m/llama3-8b/gptq", "gptq", serve_cfg, port=9000)
    assert "--quantization" in args
    assert args[args.index("--quantization") + 1] == "gptq_marlin"
    assert "--port" in args and args[args.index("--port") + 1] == "9000"
    assert "--enforce-eager" not in args


def test_build_args_bnb_with_eager():
    serve_cfg = {"dtype": "auto", "max_model_len": 4096,
                 "gpu_memory_utilization": 0.95, "enforce_eager": True}
    args = build_vllm_args("Q", "bnb-4bit", serve_cfg)
    assert "bitsandbytes" in args
    assert "--enforce-eager" in args


def test_build_args_fp16_no_quant_flag():
    args = build_vllm_args("Q", "fp16", {"dtype": "bfloat16"})
    assert "--quantization" not in args
