"""Tiny-CPU offline smoke for the quantization core.

Runs the from-scratch INT8 primitives that the GPTQ / AWQ / bitsandbytes
wrappers lean on, on a from-scratch toy linear layer and a tiny transformer
FFN block. No model download, no GPU, no bitsandbytes / auto-gptq.

It proves three things end to end:

  1. symmetric / asymmetric, per-tensor / per-channel INT8 quant-dequant round
     trips with bounded error, and per-channel beats per-tensor;
  2. a calibration pass collecting activation ranges lets a QuantizedLinear
     reproduce the fp32 output within a small tolerance;
  3. the packed INT8 weights are meaningfully smaller than fp32.

The headline INT4 LLM accuracy numbers in the README need a GPU and real model
weights; this smoke only exercises the numerical core on CPU.

Run:
    python scripts/smoke.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.quantize.int8 import (  # noqa: E402
    MinMaxObserver,
    QuantizedLinear,
    compute_qparams,
    fp32_size_bytes,
    packed_size_bytes,
    quantization_error,
    quantize,
)


def section(title: str) -> None:
    print("\n" + title)
    print("-" * len(title))


def smoke_primitives() -> None:
    section("1. INT8 quant-dequant primitives (per-tensor vs per-channel)")
    torch.manual_seed(0)
    # channels with very different scales - the classic per-tensor failure case
    w = torch.randn(64, 128)
    w[0] *= 40.0   # one hot channel
    w[1] *= 0.02   # one tiny channel

    pt_sym = compute_qparams(w, symmetric=True, per_channel=False)
    pt_asym = compute_qparams(w, symmetric=False, per_channel=False)
    pc_sym = compute_qparams(w, symmetric=True, per_channel=True, ch_axis=0)

    e_pt_sym = quantization_error(w, pt_sym)
    e_pt_asym = quantization_error(w, pt_asym)
    e_pc_sym = quantization_error(w, pc_sym)

    print(f"per-tensor  symmetric  MAE : {e_pt_sym:.6f}")
    print(f"per-tensor  asymmetric MAE : {e_pt_asym:.6f}")
    print(f"per-channel symmetric  MAE : {e_pc_sym:.6f}")
    print(f"per-channel is {e_pt_sym / e_pc_sym:.1f}x more accurate than per-tensor")

    assert e_pc_sym < e_pt_sym, "per-channel should beat per-tensor here"
    assert e_pc_sym < 0.05, f"per-channel MAE too high: {e_pc_sym}"

    q = quantize(w, pc_sym)
    assert q.dtype == torch.int8
    assert int(q.min()) >= -127 and int(q.max()) <= 127
    packed = packed_size_bytes(q, pc_sym)
    full = fp32_size_bytes(w)
    print(f"packed int8 : {packed} B  vs  fp32 : {full} B  "
          f"({full / packed:.2f}x smaller)")
    assert packed < full


def smoke_calibrated_layer() -> None:
    section("2. Calibration pass + QuantizedLinear (tiny transformer FFN)")
    torch.manual_seed(1729)

    d_model, d_ff, seq = 32, 64, 16

    # from-scratch tiny FFN block: Linear -> GELU -> Linear (as in a transformer)
    w1 = torch.randn(d_ff, d_model) * 0.3
    b1 = torch.randn(d_ff) * 0.1
    w2 = torch.randn(d_model, d_ff) * 0.3
    b2 = torch.randn(d_model) * 0.1

    fc1 = QuantizedLinear(w1, b1)
    fc2 = QuantizedLinear(w2, b2)

    def fp32_ffn(x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(fc1.forward_fp32(x))
        return fc2.forward_fp32(h)

    # calibration pass: push a handful of batches, collect activation ranges
    calib = [torch.randn(seq, d_model) for _ in range(24)]
    fc1.calibrate(calib)
    # calibrate fc2 on the intermediate activations the real data produces
    inter = [torch.nn.functional.gelu(fc1.forward_fp32(x)) for x in calib]
    fc2.calibrate(inter)
    print(f"calibrated on {len(calib)} batches of shape "
          f"({seq}, {d_model})")
    print(f"fc1 act range : [{fc1.act_qparams.zero_point.item():.0f} zp] "
          f"scale={fc1.act_qparams.scale.item():.5f}")

    # eval on fresh, unseen data
    x = torch.randn(seq, d_model)
    ref = fp32_ffn(x)
    h_q = torch.nn.functional.gelu(fc1.forward(x))
    out_q = fc2.forward(h_q)

    mae = (out_q - ref).abs().mean().item()
    rel = mae / ref.abs().mean().item()
    print(f"fp32 vs INT8 FFN output MAE : {mae:.6f}  (rel {rel * 100:.2f}%)")
    assert rel < 0.05, f"quantized FFN too far from fp32: rel={rel}"

    packed = fc1.weight_packed_bytes() + fc2.weight_packed_bytes()
    full = fc1.weight_fp32_bytes() + fc2.weight_fp32_bytes()
    print(f"FFN weights packed : {packed} B  vs fp32 : {full} B  "
          f"({full / packed:.2f}x smaller)")
    assert packed < full


def smoke_observer_streaming() -> None:
    section("3. MinMaxObserver accumulates ranges across a calibration stream")
    torch.manual_seed(7)
    obs = MinMaxObserver(symmetric=False, per_channel=False)
    lo, hi = float("inf"), float("-inf")
    for _ in range(50):
        b = torch.randn(8, 20) * 3.0
        obs.update(b)
        lo = min(lo, b.min().item())
        hi = max(hi, b.max().item())
    qp = obs.qparams()
    print(f"observed range over 50 batches : [{lo:.3f}, {hi:.3f}]")
    print(f"fitted scale={qp.scale.item():.5f} zero_point={qp.zero_point.item():.0f}")
    # the affine grid covers the observed range up to one quantization step
    # (rounding the zero_point to an integer can shift the grid by <= 1 scale).
    scale = qp.scale.item()
    grid_lo = (qp.qmin - qp.zero_point.item()) * scale
    grid_hi = (qp.qmax - qp.zero_point.item()) * scale
    assert grid_lo <= lo + scale and grid_hi >= hi - scale
    print(f"int8 grid covers [{grid_lo:.3f}, {grid_hi:.3f}]  "
          f"(within one step, scale={scale:.4f})")


def main() -> int:
    print("llm-quantization-toolkit :: tiny-CPU offline smoke")
    print(f"torch {torch.__version__}  device=cpu  (no GPU / no download)")
    smoke_primitives()
    smoke_calibrated_layer()
    smoke_observer_streaming()
    print("\nSMOKE OK: INT8 quant-dequant, per-channel calibration, and packing "
          "all verified on CPU.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
