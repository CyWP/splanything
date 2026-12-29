"""Primitive-agnostic Triton RGBA reduction for batched inference.

The kernel consumes a :class:`SampleOutput`-style ``(rgb, weights)`` pair and
writes RGBA directly into native patch order. It knows nothing about how the
primitive computed its samples, so it works for every primitive, including
``MultiPrimitive`` and processor outputs.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - Triton is an optional accelerator
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _reduce_kernel(
        RGB,
        W,
        IDS,
        OUT,
        B: tl.constexpr,
        Nc: tl.constexpr,
        Np: tl.constexpr,
        S0: tl.constexpr,
        S1: tl.constexpr,
        S2: tl.constexpr,
        S3: tl.constexpr,
        W0: tl.constexpr,
        W1: tl.constexpr,
        W2: tl.constexpr,
        I0: tl.constexpr,
        I1: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // Nc
        c = row % Nc
        target = tl.load(IDS + b * I0 + c * I1)
        if target < 0:
            return
        cols = tl.arange(0, BLOCK_N)
        mask = cols < Np
        w = tl.load(W + b * W0 + c * W1 + cols * W2, mask=mask, other=0.0)
        off = b * S0 + c * S1 + cols * S2
        r = tl.load(RGB + off, mask=mask, other=0.0)
        g = tl.load(RGB + off + S3, mask=mask, other=0.0)
        bl = tl.load(RGB + off + 2 * S3, mask=mask, other=0.0)
        wsum = tl.sum(w, 0)
        inv = 1.0 / tl.maximum(wsum, 1e-6)
        tl.store(OUT + target * 4 + 0, tl.minimum(tl.maximum(tl.sum(r * w, 0) * inv, 0.0), 1.0))
        tl.store(OUT + target * 4 + 1, tl.minimum(tl.maximum(tl.sum(g * w, 0) * inv, 0.0), 1.0))
        tl.store(OUT + target * 4 + 2, tl.minimum(tl.maximum(tl.sum(bl * w, 0) * inv, 0.0), 1.0))
        tl.store(OUT + target * 4 + 3, tl.minimum(wsum, 1.0))


def fused_reduce_to_patches(
    rgb: Tensor,
    weights: Tensor,
    ids: Tensor,
    out: Tensor,
) -> Tensor:
    """Reduce ``(rgb, weights)`` into ``out [P*S, 4]`` by coordinate ID.

    Args:
        rgb: Per-coordinate per-primitive colors ``(B, Nc, Np, 3)``.
        weights: Per-coordinate per-primitive weights ``(B, Nc, Np)``.
        ids: Native flat coordinate index per row ``(B, Nc)``; ``-1`` rows
            (padding) are skipped.
        out: Preallocated output ``(P*S, 4)``, filled in place.

    Returns:
        ``out``, for convenience.
    """
    if triton is None:
        raise RuntimeError("Triton is required for fused_reduce_to_patches")
    B, Nc, Np, _ = rgb.shape
    block = triton.next_power_of_2(Np)
    _reduce_kernel[(B * Nc,)](
        rgb,
        weights,
        ids.contiguous(),
        out,
        B,
        Nc,
        Np,
        *rgb.stride(),
        *weights.stride(),
        *ids.stride(),
        block,
        num_warps=4,
    )
    return out
