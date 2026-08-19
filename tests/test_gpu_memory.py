"""GPU memory probe tests (no actual CUDA needed)."""
from __future__ import annotations

import shutil

from src import gpu_memory


def test_torch_peak_no_cuda(monkeypatch):
    # if we have torch but not cuda, we expect 0
    import torch
    if torch.cuda.is_available():
        return
    assert gpu_memory.torch_peak_gpu_mem() == 0


def test_smi_returns_zero_when_missing(monkeypatch):
    monkeypatch.setattr(gpu_memory.shutil, "which", lambda _x: None)
    assert gpu_memory.nvidia_smi_used_mib() == 0


def test_snapshot_shape(monkeypatch):
    monkeypatch.setattr(gpu_memory, "nvidia_smi_used_mib", lambda d=0: 1234)
    snap = gpu_memory.snapshot(0)
    assert snap == {"device": 0, "used_mib": 1234, "used_bytes": 1234 * 1024 * 1024}
