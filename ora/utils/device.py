"""Pick the accelerator for native PyTorch inference."""

from __future__ import annotations

import torch


def get_default_device() -> torch.device:
    """Return CUDA when present, else an XPU, else the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def resolve_device(device: str | torch.device | None) -> torch.device:
    """Resolve an explicit device, or the default when ``device`` is None or ``auto``."""
    if device is None or str(device) == "auto":
        return get_default_device()
    resolved = torch.device(device)
    if resolved.type == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        raise RuntimeError("an XPU device was requested but torch.xpu is not available")
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("a CUDA device was requested but torch.cuda is not available")
    return resolved


def synchronize(device: torch.device) -> None:
    """Wait for queued work on CUDA or XPU; a no-op on the CPU."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu":
        torch.xpu.synchronize(device)
