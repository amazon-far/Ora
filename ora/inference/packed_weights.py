"""Read the per-output-channel FP8 and calibrated NVFP4 tensors in Ora checkpoints."""

from collections.abc import MutableMapping

import torch


def expand_row_weights(weights: MutableMapping, *, w8a8: bool = False) -> None:
    """Apply stored scales before an upstream loader fuses or reorders projection rows.

    Its original kernels consume BF16 or row-FP8 depending on the backend. Every
    nonzero row has a maximum FP8 magnitude of 448, so the original BF16 row
    maximum and the FP8 encoding are recovered by the per-channel kernels.
    """
    for name in list(weights):
        if not name.endswith(".row_scale"):
            continue
        key = name.removesuffix(".row_scale") + ".weight"
        scale = weights[name]
        del weights[name]
        packed = weights[key]
        if packed.dtype != torch.float8_e4m3fn or scale.shape != (packed.shape[0],):
            raise ValueError(f"Invalid per-channel FP8 weight or scale for {key}")
        prefix = name.removesuffix(".row_scale")
        index_key, values_key = prefix + ".w8a8_indices", prefix + ".w8a8_values"
        if index_key in weights:
            if w8a8:
                # Native W8A8 and weight-only FP8 round some halfway values differently.
                packed = packed.clone()
                packed.view(torch.uint8).view(-1)[weights[index_key].long()] = weights[values_key]
            del weights[index_key], weights[values_key]
        dense = torch.empty_like(packed, dtype=torch.bfloat16)
        for start in range(0, packed.shape[0], 512):
            rows = slice(start, start + 512)
            dense[rows].copy_(packed[rows].float() * scale[rows, None])
        weights[key] = dense
