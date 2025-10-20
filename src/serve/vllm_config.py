"""Build vLLM serve args per quantization scheme.

vLLM 0.6.x understands these `--quantization` values:
  - "gptq" / "gptq_marlin"
  - "awq" / "awq_marlin"
  - "bitsandbytes"  (8-bit and 4-bit, configured via dtype + load_in_*)
  - None / "auto"   (full precision)
"""
from __future__ import annotations

from typing import Any


def vllm_quantization_flag(scheme: str) -> str | None:
    s = scheme.lower()
    if s == "gptq":
        return "gptq_marlin"
    if s == "awq":
        return "awq_marlin"
    if s.startswith("bnb"):
        return "bitsandbytes"
    if s in ("fp16", "bf16", "auto", "none"):
        return None
    raise ValueError(f"unknown scheme for vllm: {scheme}")


def load_serve_overrides(path: str) -> dict:
    """Read configs/serve_overrides.yaml and return the raw dict."""
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a mapping at the top level")
    return data


def merge_overrides(serve_cfg: dict, overrides: dict, scheme: str) -> dict:
    """Apply scheme-specific overrides on top of a base serve_cfg."""
    out = dict(serve_cfg)
    sc = overrides.get(scheme, {}) or {}
    for k, v in sc.items():
        if k == "notes":
            continue
        out[k] = v
    return out


def build_vllm_args(
    model_path: str,
    scheme: str,
    serve_cfg: dict[str, Any],
    port: int = 8000,
    served_model_name: str | None = None,
) -> list[str]:
    """Return argv list for `python -m vllm.entrypoints.openai.api_server ...`."""
    quant = vllm_quantization_flag(scheme)
    args = [
        "--model", model_path,
        "--port", str(port),
        "--dtype", str(serve_cfg.get("dtype", "auto")),
        "--max-model-len", str(serve_cfg.get("max_model_len", 4096)),
        "--gpu-memory-utilization", str(serve_cfg.get("gpu_memory_utilization", 0.90)),
        "--max-num-seqs", str(serve_cfg.get("max_num_seqs", 64)),
    ]
    if quant:
        args += ["--quantization", quant]
    if serve_cfg.get("enforce_eager"):
        args += ["--enforce-eager"]
    if served_model_name:
        args += ["--served-model-name", served_model_name]
    return args
