"""Patch-grid rendering of primitives to full images."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from jaxtyping import Bool, Float, Integer
from torch import Tensor

if TYPE_CHECKING:
    from ..primitives import Primitive
from ..utils.hilbert import hilbert_order
from ..utils.img import ImgUtils, Splimage
from .rasterizers.base import Rasterizer
from .rasterizers.weighted import WeightedRasterizer


class SampleGroup(NamedTuple):
    """Rasterized samples with their coordinates and native patch IDs.

    Attributes:
        sample: RGBA values per coordinate row.
        co: Coordinates corresponding to each row of ``sample``.
        patch_ids: Native row-major patch ID of each coordinate row.
    """

    sample: Float[Tensor, "S 4"]
    co: Float[Tensor, "S 2"]
    patch_ids: Integer[Tensor, "S"]


class Sampler:
    """Renders a primitive over a patch grid at a fixed resolution.

    Splits the (padded) image into square patches, samples the primitive
    per patch, and aggregates SampleOutputs to RGBA with the configured
    rasterizer.

    Attributes:
        H: Image height.
        W: Image width.
        patch_size: Side length of square sampling patches.
        max_batch: Coordinate-times-primitive budget per sample step;
            None samples one patch per step.
        rasterizer: Rasterizer aggregating SampleOutputs to RGBA.
        padding: Padding around the image as (top, bottom, left, right).
        low_vram: If True, ``rasterize`` offloads partial results to CPU.
        device: Device of the patch coordinate tensors.
        hilbert: If True, traverse patches in Hilbert order so contiguous
            runs share a masked forward pass when ``max_batch`` is set.
            Defaults to native row-major order.

    Notes:
        - Coordinates are in normalized [0, 1] space.
        - The sampler and the primitive must be on the same device.
    """

    def __init__(
        self,
        H: int,
        W: int,
        patch_size: int = 32,
        max_batch: int | None = None,
        rasterizer: Rasterizer | None = None,
        padding: tuple[int, int, int, int] = (0, 0, 0, 0),
        low_vram: bool = False,
        device: torch.device = torch.device("cpu"),
        hilbert: bool = False,
    ):
        """Initialize the sampler.

        Args:
            H: Image height.
            W: Image width.
            patch_size: Side length of square sampling patches.
            max_batch: Coordinate-times-primitive budget per sample step;
                None samples one patch per step.
            rasterizer: Rasterizer aggregating SampleOutputs; defaults to
                ``WeightedRasterizer``.
            padding: Padding as (top, bottom, left, right).
            low_vram: If True, ``rasterize`` offloads partial results to CPU.
            device: Device for the patch coordinate tensors.
            hilbert: If True, traverse patches in Hilbert order.
        """
        self.device = device
        self.H = H
        self.W = W
        self.max_batch = max_batch
        self.low_vram = low_vram
        self.hilbert = hilbert
        self.set_patch_size(patch_size, padding)
        self.rasterizer = WeightedRasterizer() if rasterizer is None else rasterizer
        self.padding = padding

    def set_patch_size(
        self, patch_size: int, padding: tuple[int, int, int, int] = (0, 0, 0, 0)
    ):
        """Set the patch size and rebuild the patch coordinate grids.

        Args:
            patch_size: Side length of square sampling patches.
            padding: Padding as (top, bottom, left, right) applied
                before patching.
        """
        self.patch_size = patch_size
        self.co_patches, self.co_centers = ImgUtils.get_patches(
            self.H, self.W, device=self.device, patch_size=patch_size, padding=padding
        )
        t, b, l, r = padding
        ph, pw = self.H + t + b, self.W + l + r
        if patch_size > max(ph, pw):
            self._grid_ny, self._grid_nx = 1, 1
        else:
            self._grid_ny = (ph + patch_size - 1) // patch_size
            self._grid_nx = (pw + patch_size - 1) // patch_size
        self._order = (
            hilbert_order(self._grid_ny, self._grid_nx).tolist()
            if self.hilbert
            else list(range(self.co_patches.shape[0]))
        )
        P, S, _ = self.co_patches.shape
        self._flat_patches = self.co_patches.reshape(P * S, 2).contiguous()
        self._local_idx = torch.arange(S, device=self.co_patches.device)
        side = S if P == 1 else int(S**0.5)
        self._patch_sides = torch.full((P,), side, dtype=torch.long, device=self.co_patches.device)
        self._patch_hs = torch.full((P,), self.H, dtype=torch.long, device=self.co_patches.device)
        self._patch_ws = torch.full((P,), self.W, dtype=torch.long, device=self.co_patches.device)

    def set_dimensions(self, H: int, W: int):
        """Set the image dimensions and rebuild the patch coordinate grids.

        Args:
            H: Image height.
            W: Image width.
        """
        self.H = H
        self.W = W
        self.set_patch_size(self.patch_size, self.padding)

    def set_padding(self, padding: tuple[int, int, int, int]):
        """Change the padding and rebuild the patch coordinate grids.

        Args:
            padding: Padding as (top, bottom, left, right).
        """
        self.set_patch_size(self.patch_size, padding)
        self.padding = padding

    def to(self, device: torch.device) -> Sampler:
        """Move patch coordinate tensors to a device.

        Args:
            device: Target device.

        Returns:
            out: Self.
        """
        self.co_patches = self.co_patches.to(device)
        self.co_centers = self.co_centers.to(device)
        self._flat_patches = self._flat_patches.to(device)
        self._local_idx = self._local_idx.to(device)
        self._patch_sides = self._patch_sides.to(device)
        self._patch_hs = self._patch_hs.to(device)
        self._patch_ws = self._patch_ws.to(device)
        return self

    @property
    def padded_dims(self) -> tuple[int, int]:
        """Image dimensions including padding.

        Returns:
            Tuple (H, W) with padding added.
        """
        t, b, l, r = self.padding
        return self.H + t + b, self.W + l + r

    @property
    def num_patches(self) -> int:
        """Number of sampling patches."""
        return self.co_patches.shape[0]

    def _groups(self, p: Primitive, verbose: bool = False) -> Iterator[SampleGroup]:
        """Yield sample groups in traversal order.

        Unlike the public :meth:`samples`, groups follow Hilbert order
        when enabled; ``patch_ids`` records each row's native flat
        coordinate index so :meth:`rasterize` can undo the traversal,
        including when a patch was split into chunks.
        """
        if p.device != self.device:
            raise ValueError(
                f"Sampler and primitive must be on same device. Currently: {self.device}, {p.device}."
            )
        traversal = self._order
        rasterizer = self.rasterizer
        max_batch = self.max_batch
        patches = self.co_patches
        P, S, _ = patches.shape
        device = patches.device
        # Masks are computed in native grid order so groups can use native
        # patch ids throughout; ``_order`` only decides traversal.
        patch_masks = p.patch_mask(
            self.co_centers, self._patch_sides, self._patch_hs, self._patch_ws
        )  # [P, N]
        if max_batch is None:
            sums = []
            masks_cpu = None
        else:
            # One host transfer for all masks, packed into Python integer
            # bitsets so the planner can use bit_count() instead of a
            # tensor op (or device sync) per candidate patch.
            masks_cpu = patch_masks.cpu().numpy()
            packed = np.packbits(masks_cpu, axis=1)
            bits = [int.from_bytes(row.tobytes(), "little") for row in packed]
            sums = [b.bit_count() for b in bits]

        def _compute_patch(
            batch: Float[Tensor, "S 2"],
            mask: Bool[Tensor, N],
            idx: Integer[Tensor, "Nidx"] | None = None,
        ):
            nonlocal p
            nonlocal rasterizer
            if idx is not None:
                p._pending_mask_indices = idx
            try:
                with p.masked(mask):
                    return rasterizer(p(batch))
            finally:
                p._pending_mask_indices = None

        if verbose:
            from rich.progress import Progress

            progress = Progress()
            task = progress.add_task("[green]Sampling...", total=P)
            progress.start()

        i = 0
        while i < len(traversal):
            pid = traversal[i]
            i += 1
            group = [pid]
            # Fresh mask per group: autograd saves it in IndexBackward0,
            # so it must never be mutated in place across yields.
            mask = patch_masks[pid].clone()
            co_size = S
            oversized = False
            if max_batch is not None:
                union_bits = bits[pid]
                union_count = sums[pid]
                union_np = masks_cpu[pid].copy()
                oversized = sums[pid] * S >= max_batch
            if max_batch is not None and not oversized:
                while i < len(traversal):
                    cand = int(traversal[i])
                    if (union_count + sums[cand]) * (co_size + S) >= max_batch:
                        break
                    mask = mask | patch_masks[cand]
                    union_bits |= bits[cand]
                    union_np |= masks_cpu[cand]
                    union_count = union_bits.bit_count()
                    co_size += S
                    group.append(cand)
                    i += 1
            if verbose:
                progress.update(task, completed=i)
            if len(group) == 1:
                flat_idx = self._local_idx + pid * S
            else:
                group_np = np.asarray(group, dtype=np.int64)
                flat_idx_np = np.repeat(group_np * S, S) + np.tile(
                    np.arange(S, dtype=np.int64), len(group)
                )
                flat_idx = torch.from_numpy(flat_idx_np).to(device)
            co = self._flat_patches[flat_idx]
            ids = flat_idx
            # The host already has the union mask, so hand its indices to
            # masked() instead of recomputing them on the device.
            idx = (
                None
                if max_batch is None
                else torch.from_numpy(np.flatnonzero(union_np).astype(np.int64)).to(device)
            )
            if oversized:
                # Single patch too large: chunk its pixels.
                chunk = max(1, max_batch // max(sums[pid], 1))
                s = 0
                while s < co.shape[0]:
                    e = min(s + chunk, co.shape[0])
                    yield SampleGroup(_compute_patch(co[s:e], mask, idx), co[s:e], ids[s:e])
                    s = e
            else:
                yield SampleGroup(_compute_patch(co, mask, idx), co, ids)
        if verbose:
            progress.stop()

    def samples(
        self, p: Primitive, verbose: bool = False
    ) -> Iterator[tuple[Float[Tensor, "S C"], Float[Tensor, "S 2"]]]:
        """Yield rasterized sample batches with their coordinates.

        Args:
            p: Primitive to sample.
            verbose: If True, show a rich progress bar.

        Yields:
            Tuple of (RGBA tensor (S, 4), coordinates (S, 2)) per step,
            where S is the number of coordinates in the current patch,
            patch batch, or chunk. Patches follow Hilbert order when enabled.

        Notes:
            - Raises ValueError if the primitive is on a different device.
            - Per-patch primitive masks limit the active primitive set.
            - With ``max_batch`` set, multiple patches are batched per
              step; a single patch exceeding the budget is chunked by
              its pixels.
        """
        for group in self._groups(p, verbose=verbose):
            yield group.sample, group.co

    def rasterize(
        self,
        p: Primitive,
        max_batch: int | None = None,
        low_vram: bool | None = None,
        verbose: bool = False,
    ) -> Float[Tensor, "B C H W"]:
        """Rasterize the primitive to a full (padded) image.

        Args:
            p: Primitive to render.
            max_batch: Optional one-shot override of ``self.max_batch``,
                restored afterwards.
            low_vram: Optional one-shot override of ``self.low_vram``.
            verbose: If True, show a rich progress bar.

        Returns:
            RGBA tensor (B, C, H', W') covering the padded image, where
            (H', W') = ``padded_dims``.

        Raises:
            ValueError: If the primitive is on a different device.
        """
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
            gen, ids = [], []
            for group in self._groups(p, verbose=verbose):
                gen.append(group.sample.cpu() if lv else group.sample)
                ids.append(group.patch_ids.cpu() if lv else group.patch_ids)
            # Restore native row-major patch order. ids is a permutation of
            # range(P*S), so scatter the inverse instead of sorting it.
            rows = torch.cat(gen, dim=0)
            all_ids = torch.cat(ids, dim=0)
            inverse = torch.empty_like(all_ids)
            inverse[all_ids] = torch.arange(all_ids.numel(), device=all_ids.device)
            patch_gen = rows[inverse].reshape(P, S, 4)
            H, W = self.padded_dims
            return ImgUtils.assemble_patches(patch_gen, H, W)
        finally:
            if saved is not None:
                self.max_batch = saved

    def render(
        self,
        p: Primitive,
        max_batch: int | None = None,
        low_vram: bool | None = None,
        verbose: bool = False,
    ) -> Splimage:
        """Rasterize the primitive and wrap the result in a Splimage.

        Args:
            p: Primitive to render.
            max_batch: Optional one-shot override of ``self.max_batch``.
            low_vram: Optional one-shot override of ``self.low_vram``.
            verbose: If True, show a rich progress bar.

        Returns:
            Splimage of the rendered image.
        """
        return Splimage(
            self.rasterize(p, max_batch=max_batch, low_vram=low_vram, verbose=verbose)
        )

    @classmethod
    def train_sampler(
        cls,
        H: int,
        W: int,
        patch_size: int = 32,
        max_batch: int | None = None,
        rasterizer: Rasterizer | None = None,
        padding: tuple[int, int, int, int] = (0, 0, 0, 0),
        device: torch.device = torch.device("cpu"),
        hilbert: bool = False,
    ) -> Sampler:
        """Create a sampler configured for training-time rendering.

        Training renders must be deterministic, silent, and grad-friendly,
        so ``low_vram`` is forced off (keeps the autograd graph on one
        device) and progress bars are disabled.

        Args:
            H: Image height.
            W: Image width.
            patch_size: Side length of square sampling patches.
            max_batch: Coordinate-times-primitive budget per sample step;
                None samples one patch per step.
            rasterizer: Rasterizer aggregating SampleOutputs; defaults to
                ``WeightedRasterizer``.
            padding: Padding as (top, bottom, left, right).
            device: Device for the patch coordinate tensors.
            hilbert: If True, traverse patches in Hilbert order.

        Returns:
            Sampler configured for training.
        """
        return cls(
            H,
            W,
            patch_size=patch_size,
            max_batch=max_batch,
            rasterizer=rasterizer,
            padding=padding,
            low_vram=False,
            device=device,
            hilbert=hilbert,
        )
