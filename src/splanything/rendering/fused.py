"""Primitive-agnostic fused RGBA reduction and patch assembly.

The kernel consumes a :class:`SampleOutput`-style ``(rgb, weights)`` pair and
writes RGBA directly into native patch order. It knows nothing about how the
primitive computed its samples, so it works for every primitive, including
``MultiPrimitive`` and processor outputs.
"""

from __future__ import annotations

from math import prod

import numpy as np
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
        red = tl.minimum(tl.maximum(tl.sum(r * w, 0) * inv, 0.0), 1.0)
        green = tl.minimum(tl.maximum(tl.sum(g * w, 0) * inv, 0.0), 1.0)
        blue = tl.minimum(tl.maximum(tl.sum(bl * w, 0) * inv, 0.0), 1.0)
        alpha = tl.minimum(wsum, 1.0)
        tl.store(OUT + target * 4 + 0, red)
        tl.store(OUT + target * 4 + 1, green)
        tl.store(OUT + target * 4 + 2, blue)
        tl.store(OUT + target * 4 + 3, alpha)

    @triton.jit
    def _gather_kernel(
        P0, P1, P2, P3, P4, P5, OUT, IDX, VALID,
        O0: tl.constexpr, O1: tl.constexpr, O2: tl.constexpr,
        O3: tl.constexpr, O4: tl.constexpr, O5: tl.constexpr,
        W0: tl.constexpr, W1: tl.constexpr, W2: tl.constexpr,
        W3: tl.constexpr, W4: tl.constexpr, W5: tl.constexpr,
        S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
        S3: tl.constexpr, S4: tl.constexpr, S5: tl.constexpr,
        C: tl.constexpr, NPARAM: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        src = tl.load(IDX + row)
        ok = tl.load(VALID + row)
        cols = tl.arange(0, BLOCK_C)
        base = row * C
        if NPARAM > 0:
            v = tl.load(P0 + src * S0 + cols, mask=(cols < W0) & ok, other=0.0)
            tl.store(OUT + base + O0 + cols, v, mask=cols < W0)
        if NPARAM > 1:
            v = tl.load(P1 + src * S1 + cols, mask=(cols < W1) & ok, other=0.0)
            tl.store(OUT + base + O1 + cols, v, mask=cols < W1)
        if NPARAM > 2:
            v = tl.load(P2 + src * S2 + cols, mask=(cols < W2) & ok, other=0.0)
            tl.store(OUT + base + O2 + cols, v, mask=cols < W2)
        if NPARAM > 3:
            v = tl.load(P3 + src * S3 + cols, mask=(cols < W3) & ok, other=0.0)
            tl.store(OUT + base + O3 + cols, v, mask=cols < W3)
        if NPARAM > 4:
            v = tl.load(P4 + src * S4 + cols, mask=(cols < W4) & ok, other=0.0)
            tl.store(OUT + base + O4 + cols, v, mask=cols < W4)
        if NPARAM > 5:
            v = tl.load(P5 + src * S5 + cols, mask=(cols < W5) & ok, other=0.0)
            tl.store(OUT + base + O5 + cols, v, mask=cols < W5)

    @triton.jit
    def _pairwise_kernel(
        CO, CENT, AX1, AX2, SIG1, SIG2, ALPHA, COLOR, IDS, OUT,
        Nc: tl.constexpr, Np: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // Nc
        c = row % Nc
        target = tl.load(IDS + row)
        if target < 0:
            return
        cols = tl.arange(0, BLOCK_N)
        m = cols < Np
        d0 = tl.load(CO + row * 2 + 0) - tl.load(CENT + b * Np * 2 + cols * 2 + 0)
        d1 = tl.load(CO + row * 2 + 1) - tl.load(CENT + b * Np * 2 + cols * 2 + 1)
        dot1 = tl.abs(
            d0 * tl.load(AX1 + b * Np * 2 + cols * 2 + 0)
            + d1 * tl.load(AX1 + b * Np * 2 + cols * 2 + 1)
        )
        dot2 = tl.abs(
            d0 * tl.load(AX2 + b * Np * 2 + cols * 2 + 0)
            + d1 * tl.load(AX2 + b * Np * 2 + cols * 2 + 1)
        )
        s1 = tl.load(SIG1 + b * Np + cols, mask=m, other=0.0)
        s2 = tl.load(SIG2 + b * Np + cols, mask=m, other=0.0)
        alpha = tl.load(ALPHA + b * Np + cols, mask=m, other=0.0)
        w = (
            tl.exp(-(dot1 * dot1) / (2 * s1 * s1 + 1e-8))
            * tl.exp(-(dot2 * dot2) / (2 * s2 * s2 + 1e-8))
            * alpha
        )
        w = tl.where(m, w, 0.0)
        wsum = tl.sum(w, 0)
        inv = 1.0 / tl.maximum(wsum, 1e-6)
        acc0 = tl.sum(w * tl.load(COLOR + b * Np * 3 + cols * 3 + 0, mask=m, other=0.0), 0)
        acc1 = tl.sum(w * tl.load(COLOR + b * Np * 3 + cols * 3 + 1, mask=m, other=0.0), 0)
        acc2 = tl.sum(w * tl.load(COLOR + b * Np * 3 + cols * 3 + 2, mask=m, other=0.0), 0)
        tl.store(OUT + target * 4 + 0, tl.minimum(tl.maximum(acc0 * inv, 0.0), 1.0))
        tl.store(OUT + target * 4 + 1, tl.minimum(tl.maximum(acc1 * inv, 0.0), 1.0))
        tl.store(OUT + target * 4 + 2, tl.minimum(tl.maximum(acc2 * inv, 0.0), 1.0))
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


def gather_packed(
    params: list[Tensor], idx: Tensor, valid: Tensor
) -> Tensor:
    """Gather up to six parameter tensors into one ``[B, Np, C]`` buffer."""
    if triton is None:
        raise RuntimeError("Triton is required for gather_packed")
    if len(params) > 6 or not params:
        raise ValueError("gather_packed supports one to six parameters")
    B, Np = idx.shape
    widths = [prod(tuple(p.shape[1:])) for p in params]
    offsets = [sum(widths[:i]) for i in range(len(params))]
    C = sum(widths)
    packed = torch.empty((B, Np, C), device=idx.device, dtype=params[0].dtype)
    ptrs = list(params) + [packed, idx, valid]
    constexpr = []
    for i in range(6):
        constexpr.append(offsets[i] if i < len(params) else 0)
    for i in range(6):
        constexpr.append(widths[i] if i < len(params) else 1)
    for i in range(6):
        constexpr.append(params[i].stride(0) if i < len(params) else 1)
    _gather_kernel[(B * Np,)](
        *ptrs,
        *constexpr,
        C,
        len(params),
        triton.next_power_of_2(max(widths)),
        num_warps=4,
    )
    return packed


def fused_pairwise_to_patches(
    spec: dict[str, Tensor], co: Tensor, ids: Tensor, out: Tensor
) -> Tensor:
    """Compute Gaussian-family weights and RGBA in one Triton kernel.

    ``spec`` contains gathered per-row parameters: ``centroids``, ``ax1``,
    ``ax2``, ``sigma_1``, ``sigma_2``, ``alphas`` and ``color``.
    """
    if triton is None:
        raise RuntimeError("Triton is required for fused_pairwise_to_patches")
    B, Nc, _ = co.shape
    Np = spec["centroids"].shape[1]
    _pairwise_kernel[(B * Nc,)](
        co,
        spec["centroids"],
        spec["ax1"],
        spec["ax2"],
        spec["sigma_1"],
        spec["sigma_2"],
        spec["alphas"],
        spec["color"],
        ids.contiguous(),
        out,
        Nc,
        Np,
        triton.next_power_of_2(Np),
        num_warps=4,
    )
    return out
