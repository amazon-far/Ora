"""CUDA uint8 bicubic antialiased resize that reproduces torch's CPU uint8 kernel bit for bit.

Qwen VL image processors resize uint8 images with ``interpolate(mode="bicubic", antialias=True)``.
On CPU, torch runs a PIL-style fixed-point kernel for uint8; on CUDA it converts to float, which
changes up to a quarter of the pixels by as much as 19 levels. This module ports the CPU algorithm:
a horizontal pass and then a vertical pass, each summing int16-quantized Keys (a = -0.5) filter
taps over uint8 inputs, adding half an LSB, shifting arithmetically and saturating to uint8.
Integer sums do not depend on summation order, so the GPU result is identical for any image size.
"""

from __future__ import annotations

import math
from functools import lru_cache
from types import MethodType
from typing import Any

import torch

_KEYS_A = -0.5


def _bicubic_filter(x: float) -> float:
    x = abs(x)
    if x < 1.0:
        return ((_KEYS_A + 2) * x - (_KEYS_A + 3)) * x * x + 1
    if x < 2.0:
        return ((_KEYS_A * x - 5 * _KEYS_A) * x + 8 * _KEYS_A) * x - 4 * _KEYS_A
    return 0.0


@lru_cache(maxsize=64)
def _taps(input_size: int, output_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Source indices ``[out, taps]``, int16-valued weights and their fixed-point precision."""
    # Same float64 arithmetic, in the same order, as ATen's antialiased index/weight computation.
    scale = input_size / output_size
    support = 2.0 * scale if scale >= 1.0 else 2.0
    taps = int(math.ceil(support)) * 2 + 1
    inverse_scale = 1.0 / scale if scale >= 1.0 else 1.0
    starts: list[int] = []
    rows: list[list[float]] = []
    weight_max = 0.0
    for output_index in range(output_size):
        center = scale * (output_index + 0.5)
        start = max(int(center - support + 0.5), 0)
        count = min(int(center + support + 0.5), input_size) - start
        weights = [_bicubic_filter((tap + start - center + 0.5) * inverse_scale) for tap in range(count)]
        total = 0.0
        for weight in weights:
            total += weight
        if total != 0.0:
            weights = [weight / total for weight in weights]
        weights += [0.0] * (taps - count)
        weight_max = max(weight_max, max(weights))
        starts.append(start)
        rows.append(weights)
    precision = 0
    while precision < 22 and int(0.5 + weight_max * (1 << (precision + 1))) < (1 << 15):
        precision += 1
    scaled = [[weight * (1 << precision) for weight in row] for row in rows]
    quantized = [[int(-0.5 + value) if value < 0 else int(0.5 + value) for value in row] for row in scaled]
    # Zero-weight taps past a row's support may point anywhere valid.
    index = [[min(start + tap, input_size - 1) for tap in range(taps)] for start in starts]
    return (
        torch.tensor(index, dtype=torch.long, device=device),
        torch.tensor(quantized, dtype=torch.int32, device=device),
        precision,
    )


def _resample(planes: torch.Tensor, output_size: int, *, dim: int) -> torch.Tensor:
    index, weights, precision = _taps(planes.shape[dim], output_size, planes.device)
    values = planes.to(torch.int32)
    if dim == 2:
        total = (values[:, :, index] * weights).sum(-1)
    else:
        total = (values[:, index, :] * weights[None, :, :, None]).sum(2)
    return ((total + (1 << (precision - 1))) >> precision).clamp_(0, 255).to(torch.uint8)


def resize_bicubic_antialias_uint8(images: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resize uint8 ``[..., height, width]`` images exactly as torch's CPU bicubic antialiased kernel."""
    if images.dtype != torch.uint8:
        raise TypeError(f"expected uint8 images, got {images.dtype}")
    height, width = size
    leading = images.shape[:-2]
    planes = images.reshape(-1, *images.shape[-2:])
    if planes.shape[2] != width:
        planes = _resample(planes, width, dim=2)
    if planes.shape[1] != height:
        planes = _resample(planes, height, dim=1)
    return planes.reshape(*leading, height, width)


def install_exact_cuda_resize(image_processor: Any) -> None:
    """Route a torchvision-backed processor's CUDA uint8 bicubic resizes through the exact kernel.

    Everything else, including CPU images, other filters and size rules, keeps the processor's resize. Installing
    on an already-routed processor is a no-op, so sessions sharing one processor never stack wrappers.
    """
    from torchvision.transforms.v2 import functional as tvF
    from transformers.image_utils import PILImageResampling

    if getattr(image_processor, "_one_model_exact_cuda_resize", False):
        return
    original = image_processor.resize

    def resize(self, image=None, size=None, resample=None, antialias=True, *, images=None, **kwargs):
        x = image if image is not None else images
        bicubic = resample in (PILImageResampling.BICUBIC, tvF.InterpolationMode.BICUBIC)
        h, w = getattr(size, "height", None), getattr(size, "width", None)
        if "factor" in kwargs and getattr(size, "shortest_edge", None):  # 5.19: the processor's smart resize target
            from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

            h, w = smart_resize(*x.shape[-2:], factor=kwargs["factor"], min_pixels=size.shortest_edge,
                                max_pixels=size.longest_edge)  # fmt: skip
        if x.is_cuda and x.dtype == torch.uint8 and bicubic and antialias and h and w:
            return resize_bicubic_antialias_uint8(x, (h, w))
        if image is not None:
            return original(x, size, resample=resample, antialias=antialias, **kwargs)
        return original(images=x, size=size, resample=resample, **kwargs)

    image_processor.resize = MethodType(resize, image_processor)
    image_processor._one_model_exact_cuda_resize = True
