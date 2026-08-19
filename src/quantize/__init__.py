"""Quantization wrappers: GPTQ, AWQ, bitsandbytes.

Also exposes the from-scratch INT8 primitives (:mod:`src.quantize.int8`) that
back the tiny-CPU smoke: per-tensor / per-channel, symmetric / asymmetric
quant-dequant, a MinMax calibration observer, and a QuantizedLinear layer.
"""

from .base import QuantizationResult, get_quantizer
from .int8 import (
    MinMaxObserver,
    QParams,
    QuantizedLinear,
    compute_qparams,
    dequantize,
    fp32_size_bytes,
    packed_size_bytes,
    quantization_error,
    quantize,
    quantize_dequantize,
)

__all__ = [
    "QuantizationResult",
    "get_quantizer",
    "QParams",
    "MinMaxObserver",
    "QuantizedLinear",
    "compute_qparams",
    "quantize",
    "dequantize",
    "quantize_dequantize",
    "quantization_error",
    "packed_size_bytes",
    "fp32_size_bytes",
]
