"""Common interface for the three quantizers."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Protocol


@dataclass
class QuantizationResult:
    scheme: str                  # "gptq" | "awq" | "bnb-8bit" | "bnb-4bit"
    model_short: str
    out_dir: str
    bits: int
    group_size: int | None
    elapsed_sec: float
    peak_gpu_mem_bytes: int | None = None
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Quantizer(Protocol):
    def quantize(self, model_cfg: dict[str, Any], out_dir: str | Path) -> QuantizationResult: ...


def get_quantizer(scheme: str):
    """Lazy-import a quantizer by scheme."""
    s = scheme.lower()
    if s == "gptq":
        from .gptq import GPTQQuantizer
        return GPTQQuantizer()
    if s == "awq":
        from .awq import AWQQuantizer
        return AWQQuantizer()
    if s in ("bnb", "bnb-8bit", "bnb-4bit"):
        from .bnb import BnBQuantizer
        return BnBQuantizer()
    raise ValueError(f"unknown scheme: {scheme}")
