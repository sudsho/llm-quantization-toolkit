"""Tests for serve overrides loader + merger."""
from pathlib import Path

import pytest

from src.serve.vllm_config import build_vllm_args, load_serve_overrides, merge_overrides

ROOT = Path(__file__).resolve().parents[1]


def test_load_serve_overrides_yaml():
    ovs = load_serve_overrides(ROOT / "configs" / "serve_overrides.yaml")
    assert "gptq" in ovs and "bnb-4bit" in ovs


def test_merge_applies_scheme_section():
    base = {"gpu_memory_utilization": 0.90}
    ovs = {"bnb-4bit": {"enforce_eager": True, "gpu_memory_utilization": 0.95,
                        "notes": "drop me"}}
    out = merge_overrides(base, ovs, "bnb-4bit")
    assert out["enforce_eager"] is True
    assert out["gpu_memory_utilization"] == 0.95
    assert "notes" not in out


def test_merge_unknown_scheme_returns_base():
    base = {"gpu_memory_utilization": 0.90}
    out = merge_overrides(base, {}, "fp16")
    assert out == base


def test_args_include_overrides():
    ovs = load_serve_overrides(ROOT / "configs" / "serve_overrides.yaml")
    base = {"dtype": "auto", "max_model_len": 4096,
            "gpu_memory_utilization": 0.90, "max_num_seqs": 64}
    merged = merge_overrides(base, ovs, "bnb-4bit")
    args = build_vllm_args("/m/x", "bnb-4bit", merged)
    assert "--enforce-eager" in args
