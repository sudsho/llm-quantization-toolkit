"""Tests for the from-scratch INT8 quantization primitives.

These run on CPU with no model download and cover the numerical core the
GPTQ / AWQ / bnb wrappers rely on conceptually.
"""
from __future__ import annotations

import torch

from src.quantize.int8 import (
    MinMaxObserver,
    QuantizedLinear,
    compute_qparams,
    dequantize,
    fp32_size_bytes,
    packed_size_bytes,
    quantization_error,
    quantize,
    quantize_dequantize,
)


def test_symmetric_zero_point_is_zero():
    x = torch.randn(10, 10)
    qp = compute_qparams(x, symmetric=True, per_channel=False)
    assert torch.all(qp.zero_point == 0)
    assert qp.qmin == -127 and qp.qmax == 127


def test_asymmetric_full_signed_range():
    x = torch.randn(10, 10)
    qp = compute_qparams(x, symmetric=False, per_channel=False)
    assert qp.qmin == -128 and qp.qmax == 127


def test_quantize_produces_int8_within_bounds():
    x = torch.randn(32, 32) * 5
    qp = compute_qparams(x, symmetric=True, per_channel=False)
    q = quantize(x, qp)
    assert q.dtype == torch.int8
    assert int(q.min()) >= qp.qmin and int(q.max()) <= qp.qmax


def test_round_trip_error_bounded_by_scale():
    x = torch.randn(64, 64)
    qp = compute_qparams(x, symmetric=False, per_channel=False)
    err = (quantize_dequantize(x, qp) - x).abs().max().item()
    # a uniform quantizer's worst-case error is half a step
    assert err <= qp.scale.item() * 0.5 + 1e-6


def test_per_channel_beats_per_tensor_on_skewed_channels():
    torch.manual_seed(0)
    w = torch.randn(16, 64)
    w[0] *= 50.0
    w[1] *= 0.01
    e_pt = quantization_error(w, compute_qparams(w, symmetric=True, per_channel=False))
    e_pc = quantization_error(
        w, compute_qparams(w, symmetric=True, per_channel=True, ch_axis=0)
    )
    assert e_pc < e_pt
    assert e_pc < e_pt / 5.0  # large gap when channel scales differ a lot


def test_per_channel_qparams_shape():
    w = torch.randn(8, 20)
    qp = compute_qparams(w, symmetric=True, per_channel=True, ch_axis=0)
    assert qp.scale.shape == (8, 1)


def test_packed_int8_smaller_than_fp32():
    w = torch.randn(128, 256)
    qp = compute_qparams(w, symmetric=True, per_channel=True, ch_axis=0)
    q = quantize(w, qp)
    packed = packed_size_bytes(q, qp)
    full = fp32_size_bytes(w)
    assert packed < full
    # roughly 4x for 8-bit vs 32-bit float, minus small per-channel overhead
    assert full / packed > 3.5


def test_dequantize_matches_manual_affine():
    x = torch.tensor([[-2.0, 0.0, 3.0]])
    qp = compute_qparams(x, symmetric=False, per_channel=False)
    q = quantize(x, qp)
    manual = (q.to(torch.float32) - qp.zero_point) * qp.scale
    assert torch.allclose(dequantize(q, qp), manual)


def test_observer_accumulates_range():
    obs = MinMaxObserver(symmetric=False, per_channel=False)
    obs.update(torch.tensor([[-1.0, 2.0]]))
    obs.update(torch.tensor([[-5.0, 0.5]]))
    obs.update(torch.tensor([[1.0, 9.0]]))
    assert obs.min_val.item() == -5.0
    assert obs.max_val.item() == 9.0
    qp = obs.qparams()
    assert qp.scale.item() > 0


def test_observer_raises_without_data():
    obs = MinMaxObserver()
    try:
        obs.qparams()
        assert False, "should have raised"
    except RuntimeError:
        pass


def test_quantized_linear_close_to_fp32():
    torch.manual_seed(1)
    w = torch.randn(24, 16) * 0.3
    b = torch.randn(24) * 0.1
    layer = QuantizedLinear(w, b)
    calib = [torch.randn(8, 16) for _ in range(16)]
    layer.calibrate(calib)

    x = torch.randn(8, 16)
    ref = layer.forward_fp32(x)
    out = layer.forward(x)
    rel = (out - ref).abs().mean().item() / ref.abs().mean().item()
    assert rel < 0.05


def test_quantized_linear_weight_is_smaller():
    w = torch.randn(64, 128)
    layer = QuantizedLinear(w)
    assert layer.weight_packed_bytes() < layer.weight_fp32_bytes()


def test_quantized_linear_rejects_non_2d():
    try:
        QuantizedLinear(torch.randn(3, 4, 5))
        assert False, "should have raised"
    except ValueError:
        pass
