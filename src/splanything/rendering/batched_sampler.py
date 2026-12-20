"""Batched patch sampling with one primitive subset per batch row."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor

if TYPE_CHECKING:
    from ..primitives.base import Primitive
from ..utils.img import ImgUtils
from .fused import fused_reduce_to_patches
from .rasterizers.weighted import WeightedRasterizer
from .sample_output import SampleOutput
from .sampler import Sampler


class BatchedSampler(Sampler):
    """Render a patch grid with several groups per forward pass.

    Uses the same patch grid, Hilbert traversal and budget as :class:`Sampler`,
    but pads each group's coordinates and primitive indices into a batch. Each
    row keeps its own mask, so a coordinate is never evaluated against the
    union of unrelated patches.

    Args:
        batch_size: Maximum number of groups per forward pass.
        fused: If True, use the Triton kernel to reduce samples directly
            into patch order. Inference only (no autograd support); other
            configurations fall back to the torch path.
    """

    def __init__(self, *args, batch_size: int = 8, fused: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.fused = fused

    @torch.no_grad()
    def _plan(self, p: Primitive) -> list[tuple[list[tuple[int, int, int]], np.ndarray]]:
        """One row per patch (or pixel chunk), each with its own mask."""
        P, S, _ = self.co_patches.shape
        patch_masks = p.patch_mask(
            self.co_centers, self._patch_sides, self._patch_hs, self._patch_ws
        )
        masks_cpu = patch_masks.cpu().numpy()
        traversal = range(P) if self._order is None else self._order.tolist()
        budget = self.max_batch
        rows: list[tuple[list[tuple[int, int, int]], np.ndarray]] = []
        for pid in traversal:
            pid = int(pid)
            mask = masks_cpu[pid]
            count = int(mask.sum())
            if budget is not None and count * S >= budget:
                # Oversized patch: split its pixels into separate rows.
                chunk = max(1, budget // max(count, 1))
                for start in range(0, S, chunk):
                    rows.append(([(pid, start, min(start + chunk, S))], mask))
            else:
                rows.append(([(pid, 0, S)], mask))
        # Bucket by primitive count so padding in each batch stays tight.
        rows.sort(key=lambda r: int(r[1].sum()))
        return rows

    def _rasterize_batch(self, sample: SampleOutput) -> Float[Tensor, "B Nc 4"]:
        """Aggregate a batched SampleOutput to RGBA."""
        w = sample.weights  # (B, Nc, Np)
        rgb = sample.rgb  # (B, Nc, Np, 3)
        if isinstance(self.rasterizer, WeightedRasterizer) and self.rasterizer.top_k is None:
            weight_sum = w.sum(dim=2, keepdim=True).clamp(min=1e-6)
            out_rgb = (rgb * w[..., None]).sum(dim=2) / weight_sum
            alpha = w.sum(dim=2).clamp(0, 1)
            return torch.cat([out_rgb.clamp(0, 1), alpha[..., None]], dim=-1)
        out = []
        for b in range(w.shape[0]):
            row = SampleOutput(rgb=rgb[b], weights=w[b], co=sample.co[b])
            out.append(self.rasterizer(row))
        return torch.stack(out, dim=0)

    def rasterize(
        self,
        p: Primitive,
        max_batch: int | None = None,
        low_vram: bool | None = None,
        verbose: bool = False,
    ) -> Float[Tensor, "B C H W"]:
        """Rasterize with one masked forward per batch of patch groups."""
        if p.device != self.device:
            raise ValueError(
                f"Sampler and primitive must be on same device. Currently: {self.device}, {p.device}."
            )
        lv = self.low_vram if low_vram is None else low_vram
        if max_batch is not None:
            saved = self.max_batch
            self.max_batch = max_batch
        else:
            saved = None
        try:
            P, S, _ = self.co_patches.shape
            device = self.co_patches.device
            rows = self._plan(p)
            can_fuse = not torch.is_grad_enabled() or (
                hasattr(p, "fused_pairwise_params")
                and not getattr(p, "_sample_processors", [])
            )
            use_fused = (
                self.fused
                and can_fuse
                and self.co_patches.device.type == "cuda"
                and not lv
                and isinstance(self.rasterizer, WeightedRasterizer)
                and self.rasterizer.top_k is None
            )
            out_flat = (
                torch.zeros((P * S, 4), device=device, dtype=self.co_patches.dtype)
                if use_fused
                else None
            )
            gen, ids_out = [], []
            for start in range(0, len(rows), self.batch_size):
                chunk = rows[start : start + self.batch_size]
                B = len(chunk)
                Nc_max = max(sum(e - s for _, s, e in r[0]) for r in chunk)
                Np_max = max(int(r[1].sum()) for r in chunk)
                co_pad = torch.zeros(
                    (B, Nc_max, 2), device=device, dtype=self.co_patches.dtype
                )
                ids_pad = torch.zeros((B, Nc_max), device=device, dtype=torch.long)
                co_valid = torch.zeros((B, Nc_max), device=device, dtype=torch.bool)
                idx_pad = torch.zeros((B, Np_max), device=device, dtype=torch.long)
                valid = torch.zeros((B, Np_max), device=device, dtype=torch.bool)
                lengths = []
                for b, (spec, mask) in enumerate(chunk):
                    flat = torch.cat(
                        [
                            torch.arange(pid * S + s, pid * S + e, device=device)
                            for pid, s, e in spec
                        ]
                    )
                    n = flat.numel()
                    co_pad[b, :n] = self._flat_patches[flat]
                    ids_pad[b, :n] = flat
                    ids_pad[b, n:] = -1  # padding: kernel skips these rows
                    co_valid[b, :n] = True
                    lengths.append(n)
                    idx_np = np.flatnonzero(mask).astype(np.int64)
                    k = idx_np.size
                    idx_pad[b, :k] = torch.from_numpy(idx_np).to(device)
                    valid[b, :k] = True

                if use_fused:
                    fused_out = p.fused_forward(
                        co_pad, ids_pad, idx_pad, valid, P * S
                    )
                    if fused_out is not None:
                        out_flat = out_flat + fused_out
                        continue

                sample = p.forward_batched(co_pad, idx_pad, valid)
                sample = SampleOutput(
                    rgb=sample.rgb,
                    weights=sample.weights * co_valid[:, :, None],
                    co=sample.co,
                )
                if use_fused and not torch.is_grad_enabled():
                    fused_reduce_to_patches(sample.rgb, sample.weights, ids_pad, out_flat)
                    continue
                rgba = self._rasterize_batch(sample)
                for b, n in enumerate(lengths):
                    gen.append(rgba[b, :n].cpu() if lv else rgba[b, :n])
                    ids_out.append(ids_pad[b, :n].cpu() if lv else ids_pad[b, :n])

            if use_fused:
                return ImgUtils.assemble_patches(out_flat.view(P, S, 4), *self.padded_dims)
            rows_rgba = torch.cat(gen, dim=0)
            all_ids = torch.cat(ids_out, dim=0)
            inverse = torch.empty_like(all_ids)
            inverse[all_ids] = torch.arange(all_ids.numel(), device=all_ids.device)
            patch_gen = rows_rgba[inverse].reshape(P, S, 4)
            H, W = self.padded_dims
            return ImgUtils.assemble_patches(patch_gen, H, W)
        finally:
            if saved is not None:
                self.max_batch = saved
