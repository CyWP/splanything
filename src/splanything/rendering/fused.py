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
        CO, CENT, AX1, AX2, SIG1, SIG2, ALPHA, COLOR, IDS, OUT, WSUM,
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
        tl.store(WSUM + row, wsum)
        acc0 = tl.sum(w * tl.load(COLOR + b * Np * 3 + cols * 3 + 0, mask=m, other=0.0), 0)
        acc1 = tl.sum(w * tl.load(COLOR + b * Np * 3 + cols * 3 + 1, mask=m, other=0.0), 0)
        acc2 = tl.sum(w * tl.load(COLOR + b * Np * 3 + cols * 3 + 2, mask=m, other=0.0), 0)
        tl.store(OUT + target * 4 + 0, tl.minimum(tl.maximum(acc0 * inv, 0.0), 1.0))
        tl.store(OUT + target * 4 + 1, tl.minimum(tl.maximum(acc1 * inv, 0.0), 1.0))
        tl.store(OUT + target * 4 + 2, tl.minimum(tl.maximum(acc2 * inv, 0.0), 1.0))
        tl.store(OUT + target * 4 + 3, tl.minimum(wsum, 1.0))

    @triton.jit
    def _pairwise_backward_kernel(
        CO, GRAD, OUTRGB, WSUM, CENT, AX1, AX2, SIG1, SIG2, ALPHA, COLOR,
        GCENT, GAX1, GAX2, GS1, GS2, GALPHA, GCOLOR,
        Nc: tl.constexpr, Np: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        idx = tl.program_id(0)
        b = idx // Np
        j = idx % Np
        cs = tl.arange(0, BLOCK_C)
        m = cs < Nc
        co0 = tl.load(CO + b * Nc * 2 + cs * 2 + 0, mask=m, other=0.0)
        co1 = tl.load(CO + b * Nc * 2 + cs * 2 + 1, mask=m, other=0.0)
        gr0 = tl.load(GRAD + b * Nc * 4 + cs * 4 + 0, mask=m, other=0.0)
        gr1 = tl.load(GRAD + b * Nc * 4 + cs * 4 + 1, mask=m, other=0.0)
        gr2 = tl.load(GRAD + b * Nc * 4 + cs * 4 + 2, mask=m, other=0.0)
        gra = tl.load(GRAD + b * Nc * 4 + cs * 4 + 3, mask=m, other=0.0)
        out0 = tl.load(OUTRGB + b * Nc * 4 + cs * 4 + 0, mask=m, other=0.0)
        out1 = tl.load(OUTRGB + b * Nc * 4 + cs * 4 + 1, mask=m, other=0.0)
        out2 = tl.load(OUTRGB + b * Nc * 4 + cs * 4 + 2, mask=m, other=0.0)

        c0 = tl.load(CENT + b * Np * 2 + j * 2 + 0)
        c1 = tl.load(CENT + b * Np * 2 + j * 2 + 1)
        a1x = tl.load(AX1 + b * Np * 2 + j * 2 + 0)
        a1y = tl.load(AX1 + b * Np * 2 + j * 2 + 1)
        a2x = tl.load(AX2 + b * Np * 2 + j * 2 + 0)
        a2y = tl.load(AX2 + b * Np * 2 + j * 2 + 1)
        s1 = tl.load(SIG1 + b * Np + j)
        s2 = tl.load(SIG2 + b * Np + j)
        al = tl.load(ALPHA + b * Np + j)
        cr = tl.load(COLOR + b * Np * 3 + j * 3 + 0)
        cg = tl.load(COLOR + b * Np * 3 + j * 3 + 1)
        cb = tl.load(COLOR + b * Np * 3 + j * 3 + 2)

        d0 = co0 - c0
        d1 = co1 - c1
        t1 = d0 * a1x + d1 * a1y
        t2 = d0 * a2x + d1 * a2y
        dot1 = tl.abs(t1)
        dot2 = tl.abs(t2)
        e1 = tl.exp(-(dot1 * dot1) / (2 * s1 * s1 + 1e-8))
        e2 = tl.exp(-(dot2 * dot2) / (2 * s2 * s2 + 1e-8))
        w = e1 * e2 * al
        w = tl.where(m, w, 0.0)

        W = tl.load(WSUM + b * Nc + cs, mask=m, other=0.0)
        inv = 1.0 / tl.maximum(W, 1e-6)
        gw = (
            gr0 * (cr - out0) + gr1 * (cg - out1) + gr2 * (cb - out2)
        ) * inv + tl.where(W < 1.0, gra, 0.0)
        gW = gw * w
        sign1 = t1 / (dot1 + 1e-12)
        sign2 = t2 / (dot2 + 1e-12)
        h1 = -gW * dot1 / (s1 * s1 + 1e-8) * sign1
        h2 = -gW * dot2 / (s2 * s2 + 1e-8) * sign2

        tl.store(GCENT + idx * 2 + 0, -tl.sum(h1 * a1x + h2 * a2x, 0))
        tl.store(GCENT + idx * 2 + 1, -tl.sum(h1 * a1y + h2 * a2y, 0))
        tl.store(GAX1 + idx * 2 + 0, tl.sum(h1 * d0, 0))
        tl.store(GAX1 + idx * 2 + 1, tl.sum(h1 * d1, 0))
        tl.store(GAX2 + idx * 2 + 0, tl.sum(h2 * d0, 0))
        tl.store(GAX2 + idx * 2 + 1, tl.sum(h2 * d1, 0))
        tl.store(GS1 + idx, tl.sum(gW * dot1 * dot1 / (s1 * s1 * s1 + 1e-8), 0))
        tl.store(GS2 + idx, tl.sum(gW * dot2 * dot2 / (s2 * s2 * s2 + 1e-8), 0))
        tl.store(GALPHA + idx, tl.sum(gw * e1 * e2, 0))
        tl.store(GCOLOR + idx * 3 + 0, tl.sum(gr0 * w * inv, 0))
        tl.store(GCOLOR + idx * 3 + 1, tl.sum(gr1 * w * inv, 0))
        tl.store(GCOLOR + idx * 3 + 2, tl.sum(gr2 * w * inv, 0))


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


def fused_pairwise_backward(
    spec: dict[str, Tensor],
    co: Tensor,
    grad_rows: Tensor,
    out_rows: Tensor,
    wsum: Tensor,
) -> dict[str, Tensor]:
    """Gradient of the fused pairwise reduction w.r.t. gathered parameters."""
    if triton is None:
        raise RuntimeError("Triton is required for fused_pairwise_backward")
    B, Nc, _ = co.shape
    Np = spec["centroids"].shape[1]
    grads = {name: torch.empty_like(tensor) for name, tensor in spec.items()}
    _pairwise_backward_kernel[(B * Np,)](
        co,
        grad_rows.contiguous(),
        out_rows.contiguous(),
        wsum,
        spec["centroids"],
        spec["ax1"],
        spec["ax2"],
        spec["sigma_1"],
        spec["sigma_2"],
        spec["alphas"],
        spec["color"],
        grads["centroids"],
        grads["ax1"],
        grads["ax2"],
        grads["sigma_1"],
        grads["sigma_2"],
        grads["alphas"],
        grads["color"],
        Nc,
        Np,
        triton.next_power_of_2(Nc),
        num_warps=8,
    )
    return grads


_SPEC_KEYS = (
    "centroids", "ax1", "ax2", "sigma_1", "sigma_2", "alphas", "color"
)


class FusedPairwiseFn(torch.autograd.Function):
    """Autograd wrapper for the fused Gaussian-family sampling kernel."""

    @staticmethod
    def forward(ctx, co, ids, *args):
        spec_vals = args[: len(_SPEC_KEYS)]
        indices, valid, size, primitive = args[len(_SPEC_KEYS) :]
        spec = dict(zip(_SPEC_KEYS, spec_vals))
        out = torch.zeros((size, 4), device=co.device, dtype=co.dtype)
        wsum = torch.empty(co.shape[:2], device=co.device, dtype=co.dtype)
        fused_pairwise_to_patches(spec, co, ids, out, wsum)
        ctx.save_for_backward(co, ids, indices, valid, *spec_vals, wsum, out)
        ctx.full_params = primitive.raw_batched_parameters()
        ctx.primitive = primitive
        return out

    @staticmethod
    def backward(ctx, grad_out):
        saved = ctx.saved_tensors
        co, ids, indices, valid = saved[:4]
        spec = dict(zip(_SPEC_KEYS, saved[4 : 4 + len(_SPEC_KEYS)]))
        wsum, out = saved[-2], saved[-1]
        safe = ids.clamp(min=0)
        grad_rows = grad_out[safe]
        out_rows = out[safe]
        mask = (ids < 0)[..., None]
        grad_rows = torch.where(mask, torch.zeros_like(grad_rows), grad_rows)
        out_rows = torch.where(mask, torch.zeros_like(out_rows), out_rows)
        grads = fused_pairwise_backward(spec, co, grad_rows, out_rows, wsum)
        flat = indices.reshape(-1)
        primitive = ctx.primitive
        name_map = primitive.fused_param_map() if hasattr(primitive, "fused_param_map") else {}
        result = {}
        for role, g in grads.items():
            name = name_map.get(role, role)
            full = ctx.full_params.get(name)
            if full is not None:
                result[name] = torch.zeros_like(full).index_add_(
                    0, flat, g.reshape(-1, *full.shape[1:])
                )
        if hasattr(ctx.primitive, "fused_grad_hook"):
            result.update(ctx.primitive.fused_grad_hook(spec, grads, flat))
        for name, g in result.items():
            param = ctx.full_params[name]
            param.grad = g if param.grad is None else param.grad + g
        return (None,) * (2 + len(_SPEC_KEYS) + 4)


def fused_pairwise_to_patches(
    spec: dict[str, Tensor], co: Tensor, ids: Tensor, out: Tensor, wsum: Tensor | None = None
) -> Tensor:
    """Compute Gaussian-family weights and RGBA in one Triton kernel.

    ``spec`` contains gathered per-row parameters: ``centroids``, ``ax1``,
    ``ax2``, ``sigma_1``, ``sigma_2``, ``alphas`` and ``color``.
    """
    if triton is None:
        raise RuntimeError("Triton is required for fused_pairwise_to_patches")
    B, Nc, _ = co.shape
    Np = spec["centroids"].shape[1]
    if wsum is None:
        wsum = torch.empty((B, Nc), device=co.device, dtype=co.dtype)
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
        wsum,
        Nc,
        Np,
        triton.next_power_of_2(Np),
        num_warps=4,
    )
    return out
