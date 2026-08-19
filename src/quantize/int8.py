"""From-scratch INT8 quantization primitives.

This is the core numerical machinery the GPTQ / AWQ / bitsandbytes wrappers
lean on conceptually: map a float tensor to 8-bit integers and back with the
smallest possible error. It is written in plain torch so it runs on CPU with
no model download, no GPU, and no external quantization library.

Two families of quantizers:

  * symmetric  - zero_point is fixed at 0, scale covers the max magnitude.
                 Good for weights, which are roughly zero-centered.
  * asymmetric - affine map with a learned zero_point, scale covers the full
                 [min, max] range. Good for post-activation tensors (e.g. the
                 output of a ReLU) that are not centered on zero.

Both come in per-tensor (one scale for the whole tensor) and per-channel (one
scale per output channel) flavors. Per-channel is what keeps 4/8-bit weight
quantization accurate on real LLMs.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class QParams:
    """Quantization parameters produced by an observer / range fit.

    scale and zero_point are broadcastable against the tensor being quantized.
    For per-tensor they are scalars; for per-channel they carry one value per
    channel along ``ch_axis`` (with size 1 in every other dim so broadcasting
    just works).
    """

    scale: torch.Tensor
    zero_point: torch.Tensor
    qmin: int
    qmax: int
    symmetric: bool
    ch_axis: int | None = None


def _int_bounds(num_bits: int, symmetric: bool) -> tuple[int, int]:
    """Integer range for a signed b-bit quantizer.

    Symmetric uses the restricted range [-(2^(b-1)-1), 2^(b-1)-1] so that the
    range is symmetric around 0 and zero maps exactly to the integer 0. This is
    the same choice PyTorch's per-channel symmetric observers make.
    """
    if num_bits < 2:
        raise ValueError("num_bits must be >= 2")
    if symmetric:
        qmax = (1 << (num_bits - 1)) - 1
        return -qmax, qmax
    return -(1 << (num_bits - 1)), (1 << (num_bits - 1)) - 1


def _reduce_dims(ndim: int, ch_axis: int) -> list[int]:
    return [d for d in range(ndim) if d != ch_axis]


def compute_qparams(
    x: torch.Tensor,
    *,
    symmetric: bool = True,
    per_channel: bool = False,
    ch_axis: int = 0,
    num_bits: int = 8,
    eps: float = 1e-8,
) -> QParams:
    """Fit scale / zero_point directly from a tensor's observed range."""
    qmin, qmax = _int_bounds(num_bits, symmetric)
    x = x.detach().to(torch.float32)

    if per_channel:
        dims = _reduce_dims(x.ndim, ch_axis)
        rmin = x.amin(dim=dims, keepdim=True)
        rmax = x.amax(dim=dims, keepdim=True)
    else:
        rmin = x.min()
        rmax = x.max()

    return _qparams_from_range(rmin, rmax, qmin, qmax, symmetric, eps,
                               ch_axis if per_channel else None)


def _qparams_from_range(
    rmin: torch.Tensor,
    rmax: torch.Tensor,
    qmin: int,
    qmax: int,
    symmetric: bool,
    eps: float,
    ch_axis: int | None,
) -> QParams:
    # Always include zero in the range so that a real zero stays representable.
    rmin = torch.minimum(rmin, torch.zeros_like(rmin))
    rmax = torch.maximum(rmax, torch.zeros_like(rmax))

    if symmetric:
        max_abs = torch.maximum(rmax.abs(), rmin.abs())
        scale = (max_abs / qmax).clamp_min(eps)
        zero_point = torch.zeros_like(scale)
    else:
        scale = ((rmax - rmin) / (qmax - qmin)).clamp_min(eps)
        zero_point = torch.round(qmin - rmin / scale).clamp(qmin, qmax)

    return QParams(
        scale=scale,
        zero_point=zero_point,
        qmin=qmin,
        qmax=qmax,
        symmetric=symmetric,
        ch_axis=ch_axis,
    )


def quantize(x: torch.Tensor, qp: QParams) -> torch.Tensor:
    """Float -> integer codes (stored in int8 for 8-bit)."""
    x = x.to(torch.float32)
    q = torch.round(x / qp.scale + qp.zero_point)
    q = q.clamp(qp.qmin, qp.qmax)
    dtype = torch.int8 if qp.qmin >= -128 and qp.qmax <= 127 else torch.int32
    return q.to(dtype)


def dequantize(q: torch.Tensor, qp: QParams) -> torch.Tensor:
    """Integer codes -> float."""
    return (q.to(torch.float32) - qp.zero_point) * qp.scale


def quantize_dequantize(x: torch.Tensor, qp: QParams) -> torch.Tensor:
    """Fake-quant: round-trip through the integer grid, stay in float.

    This is what you use to measure the accuracy hit of a scheme without
    changing the surrounding float math.
    """
    return dequantize(quantize(x, qp), qp)


def quantization_error(x: torch.Tensor, qp: QParams) -> float:
    """Mean absolute error of a fake-quant round trip."""
    return (quantize_dequantize(x, qp) - x).abs().mean().item()


def packed_size_bytes(q: torch.Tensor, qp: QParams) -> int:
    """Bytes needed to store integer codes plus the scale / zero_point side info.

    8-bit codes pack at 1 byte each. Per-channel scales add a small float32
    overhead (one scale, and for asymmetric one zero_point, per channel).
    """
    if qp.qmin >= -128 and qp.qmax <= 127:
        code_bytes = q.numel()  # 1 byte per int8 code
    else:
        code_bytes = q.numel() * 4
    side = qp.scale.numel() * 4
    if not qp.symmetric:
        side += qp.zero_point.numel() * 4
    return code_bytes + side


def fp32_size_bytes(x: torch.Tensor) -> int:
    return x.numel() * 4


class MinMaxObserver:
    """Running min/max collector for a calibration pass.

    Feed it activation batches during calibration; it accumulates the observed
    range and hands back QParams. This mirrors what GPTQ / AWQ do when they push
    a few hundred calibration sequences through the model to learn per-layer
    activation statistics, only here it is a couple dozen lines instead of a
    third-party dependency.
    """

    def __init__(
        self,
        *,
        symmetric: bool = False,
        per_channel: bool = False,
        ch_axis: int = -1,
        num_bits: int = 8,
        eps: float = 1e-8,
    ) -> None:
        self.symmetric = symmetric
        self.per_channel = per_channel
        self.ch_axis = ch_axis
        self.num_bits = num_bits
        self.eps = eps
        self.min_val: torch.Tensor | None = None
        self.max_val: torch.Tensor | None = None
        self.n_batches = 0

    def update(self, x: torch.Tensor) -> "MinMaxObserver":
        x = x.detach().to(torch.float32)
        if self.per_channel:
            axis = self.ch_axis % x.ndim
            dims = _reduce_dims(x.ndim, axis)
            cur_min = x.amin(dim=dims)
            cur_max = x.amax(dim=dims)
        else:
            cur_min = x.min()
            cur_max = x.max()

        if self.min_val is None:
            self.min_val = cur_min
            self.max_val = cur_max
        else:
            self.min_val = torch.minimum(self.min_val, cur_min)
            self.max_val = torch.maximum(self.max_val, cur_max)
        self.n_batches += 1
        return self

    def qparams(self) -> QParams:
        if self.min_val is None or self.max_val is None:
            raise RuntimeError("observer never saw any data; call update() first")
        qmin, qmax = _int_bounds(self.num_bits, self.symmetric)
        rmin = self.min_val
        rmax = self.max_val
        ch_axis = None
        if self.per_channel:
            # reshape to broadcast against a tensor whose ch_axis dim matches
            ch_axis = self.ch_axis
            shape = [1] * (abs(ch_axis) if ch_axis < 0 else ch_axis + 1)
            # keep it simple: leave as 1-D, callers broadcast on the last dim
            rmin = rmin
            rmax = rmax
        return _qparams_from_range(rmin, rmax, qmin, qmax, self.symmetric,
                                   self.eps, ch_axis)


class QuantizedLinear:
    """A Linear layer with INT8 per-channel symmetric weights.

    Weights are quantized once (per output channel). Activations are optionally
    quantized per-tensor using ranges gathered by a MinMaxObserver during a
    calibration pass, which is the standard static-quantization recipe.

    forward() simulates the low-precision path in float (dequantize, then
    matmul), which is enough to measure the accuracy / size tradeoff on CPU
    without a real INT8 GEMM kernel.
    """

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None,
                 num_bits: int = 8) -> None:
        if weight.ndim != 2:
            raise ValueError("weight must be [out_features, in_features]")
        self.out_features, self.in_features = weight.shape
        self.num_bits = num_bits
        self.weight_fp32 = weight.detach().to(torch.float32)
        self.bias = None if bias is None else bias.detach().to(torch.float32)

        # per-output-channel symmetric weight quantization (ch_axis=0)
        self.w_qparams = compute_qparams(
            self.weight_fp32, symmetric=True, per_channel=True,
            ch_axis=0, num_bits=num_bits,
        )
        self.weight_int = quantize(self.weight_fp32, self.w_qparams)
        self.act_qparams: QParams | None = None

    @property
    def weight_dequant(self) -> torch.Tensor:
        return dequantize(self.weight_int, self.w_qparams)

    def calibrate(self, batches, symmetric: bool = False) -> QParams:
        """Run a calibration pass over activation batches to set act ranges."""
        obs = MinMaxObserver(symmetric=symmetric, per_channel=False,
                             num_bits=self.num_bits)
        for b in batches:
            obs.update(b)
        self.act_qparams = obs.qparams()
        return self.act_qparams

    def forward(self, x: torch.Tensor, quantize_act: bool = True) -> torch.Tensor:
        x = x.to(torch.float32)
        if quantize_act and self.act_qparams is not None:
            x = quantize_dequantize(x, self.act_qparams)
        out = x @ self.weight_dequant.t()
        if self.bias is not None:
            out = out + self.bias
        return out

    def forward_fp32(self, x: torch.Tensor) -> torch.Tensor:
        out = x.to(torch.float32) @ self.weight_fp32.t()
        if self.bias is not None:
            out = out + self.bias
        return out

    def weight_packed_bytes(self) -> int:
        return packed_size_bytes(self.weight_int, self.w_qparams)

    def weight_fp32_bytes(self) -> int:
        return fp32_size_bytes(self.weight_fp32)
