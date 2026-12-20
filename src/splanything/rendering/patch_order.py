"""Hilbert traversal for :class:`~splanything.rendering.Sampler`."""

from __future__ import annotations

import torch
from jaxtyping import Integer
from torch import Tensor


def hilbert_order(
    ny: int, nx: int, device: torch.device | None = None
) -> Integer[Tensor, "P"]:
    """Indices of an ``ny x nx`` patch grid in Hilbert order.

    Cells are mapped into a power-of-two Hilbert square (stretching the
    rectangle to fill it) and sorted by Hilbert index, so consecutive
    entries stay spatially close and contiguous runs are roughly square.

    Args:
        ny: Number of patch rows.
        nx: Number of patch columns.
        device: Device for the returned index tensor.

    Returns:
        Flat patch indices in Hilbert traversal order.
    """
    if ny < 1 or nx < 1:
        raise ValueError(f"Grid dimensions must be positive, got {(ny, nx)}.")
    n = 1 << (max(ny, nx) - 1).bit_length()
    y, x = torch.meshgrid(
        torch.arange(ny, device=device), torch.arange(nx, device=device), indexing="ij"
    )
    x = x.reshape(-1)
    y = y.reshape(-1)
    if n > 1:
        x = torch.round(x * (n - 1) / (nx - 1)).long() if nx > 1 else torch.zeros_like(x)
        y = torch.round(y * (n - 1) / (ny - 1)).long() if ny > 1 else torch.zeros_like(y)

    d = torch.zeros_like(x)
    s = n // 2
    while s > 0:
        rx = ((x & s) > 0).long()
        ry = ((y & s) > 0).long()
        d = d + s * s * ((3 * rx) ^ ry)
        # Rotation step of the Hilbert d2xy transform.
        swap = ry == 0
        reflect = swap & (rx == 1)
        xr = torch.where(reflect, s - 1 - x, x)
        yr = torch.where(reflect, s - 1 - y, y)
        x, y = torch.where(swap, yr, x), torch.where(swap, xr, y)
        s //= 2
    return torch.argsort(d, stable=True)
