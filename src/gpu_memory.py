"""GPU memory probe.

Two ways:
  - via torch.cuda (when running in-process)
  - via nvidia-smi (when probing a remote / out-of-process server)
"""
from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any


def torch_peak_gpu_mem(reset: bool = False) -> int:
    """Peak allocated bytes on the current device. Returns 0 if no CUDA."""
    try:
        import torch
    except ImportError:
        return 0
    if not torch.cuda.is_available():
        return 0
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return int(torch.cuda.max_memory_allocated())


def nvidia_smi_used_mib(device: int = 0) -> int:
    """Return used MiB on `device` per nvidia-smi. 0 if not available."""
    if shutil.which("nvidia-smi") is None:
        return 0
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                f"--id={device}",
            ],
            text=True,
            timeout=5,
        )
    except subprocess.SubprocessError:
        return 0
    try:
        return int(out.strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0


def snapshot(device: int = 0) -> dict[str, Any]:
    """Snapshot used memory in both MiB and bytes."""
    mib = nvidia_smi_used_mib(device)
    return {"device": device, "used_mib": mib, "used_bytes": mib * 1024 * 1024}


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(snapshot(0), indent=2))
