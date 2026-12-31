"""Patch-grid rendering of primitives to full images and patch batches."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from jaxtyping import Bool, Float, Integer
from torch import Tensor

if TYPE_CHECKING:
    from ..primitives import Primitive
from ..utils.hilbert import hilbert_order
from ..utils.img import (
    ImageTensor,
    ImgUtils,
    Padding,
    PatchedCoords,
    PatchedImage,
    Size,
)
from .rasterizers.base import Rasterizer
from .rasterizers.weighted import WeightedRasterizer


class SampleGroup(NamedTuple):
    """Rasterized samples with their coordinates and native patch IDs.

    Attributes:
        sample: RGBA values per coordinate row.
        co: Coordinates corresponding to each row of ``sample``.
        patch_ids: Native row-major flat coordinate ID of each coordinate row.
    """

    sample: Float[Tensor, "S 4"]
    co: Float[Tensor, "S 2"]
    patch_ids: Integer[Tensor, "S"]


class PatchBatch(NamedTuple):
    """Assembled BCHW patches and their patch IDs, in traversal order.

    One yielded batch corresponds to one backward pass during training.
    ``patches[i]`` is the rendered patch for ``patch_ids[i]``.
    """

    patch_ids: tuple[int, ...]
    patches: Float[Tensor, "K C Hp Wp"]


class Sampler:
    """Renders a primitive over a patch grid at a fixed resolution.

    Holds a :class:`PatchedCoords` defining the patching contract shared with
    patched images and losses. :meth:`patch_batches` yields assembled BCHW
    patches with their patch IDs for training; :meth:`rasterize` renders the
    full (padded) image for previews and generation.

    Attributes:
        size: Logical image :class:`Size`.
        coords: Shared patch coordinate grid.
        patch_size: Side length of square sampling patches; None for one patch.
        patches_per_backward: Maximum number of patches per yielded batch.
        max_batch: Coordinate-times-primitive budget per sample step;
            None samples one patch per step.
        rasterizer: Rasterizer aggregating SampleOutputs to RGBA.
        padding: Padding around the image as (top, bottom, left, right).
        low_vram: If True, ``rasterize`` offloads partial results to CPU.
        device: Device of the patch coordinate tensors.
        hilbert: If True, traverse patches in Hilbert order (default True).

    Notes:
        - Coordinates are in normalized ``[0, 1]`` space.
        - The sampler and the primitive must be on the same device.
    """

    def __init__(
        self,
        source: PatchedImage | PatchedCoords | ImageTensor | Size | None = None,
        *,
        size: Size | tuple[int, int] | None = None,
        patch_size: int | None = None,
        max_batch: int | None = None,
        rasterizer: Rasterizer | None = None,
        padding: Padding | tuple[int, int, int, int] = Padding(),
        low_vram: bool = False,
        device: torch.device | None = None,
        hilbert: bool = True,
        patches_per_backward: int = 1,
    ):
        """Initialize the sampler.

        Either *source* (a patched image, coordinates, or image supplying the
        patching contract) or *size* must be given.

        Args:
            source: Image or coordinates supplying the patching contract, or a
                logical image :class:`Size`.
            size: Logical image :class:`Size` when *source* is omitted.
            patch_size: Side length of square patches; None for a single patch.
            max_batch: Coordinate-times-primitive budget per sample step.
            rasterizer: Rasterizer aggregating SampleOutputs; defaults to
                ``WeightedRasterizer``.
            padding: Padding as (top, bottom, left, right), when building
                coordinates from an image or size.
            low_vram: If True, ``rasterize`` offloads partial results to CPU.
            device: Device for coordinate tensors.
            hilbert: If True, traverse patches in Hilbert order when building
                coords; ignored when *source* already supplies
                :class:`PatchedCoords`.
            patches_per_backward: Maximum number of patches per yielded batch.

        Raises:
            ValueError: If neither *source* nor *size* is given, or a supplied
                *size* disagrees with *source*'s geometry.
        """
        if patches_per_backward < 1:
            raise ValueError(
                f"patches_per_backward must be positive, got {patches_per_backward}."
            )
        if max_batch is not None and max_batch < 1:
            raise ValueError(f"max_batch must be positive, got {max_batch}.")
        if source is None and size is None:
            raise ValueError("Either source (image or coords) or size must be given.")
        if source is None:
            source = Size.from_any(size)
        if isinstance(source, PatchedImage):
            self.coords = source.coords
        elif isinstance(source, PatchedCoords):
            self.coords = source
        elif isinstance(source, ImageTensor):
            self.coords = PatchedImage(
                source, patch_size=patch_size, padding=padding,
                device=device, hilbert=hilbert,
            ).coords
        elif isinstance(source, (Size, tuple)):
            dev = torch.device("cpu") if device is None else device
            self.coords = PatchedCoords.from_size(
                Size.from_any(source),
                patch_size=patch_size,
                padding=padding,
                device=dev,
                hilbert=hilbert,
            )
        else:
            raise TypeError(f"Unsupported source type {type(source).__name__}.")
        if size is not None and Size.from_any(size) != self.coords.spec.size:
            raise ValueError(
                f"Size {Size.from_any(size)} does not match source size "
                f"{self.coords.spec.size}."
            )
        if device is not None and self.coords.device != device:
            self.coords = self.coords.to(device)

        self.device = self.coords.device
        self.patch_size = self.coords.spec.patch_size
        self.padding = self.coords.spec.padding
        self.patch_spec = self.coords.spec
        if isinstance(source, (PatchedImage, PatchedCoords)):
            # Supplied coords own the traversal order.
            grid_h, grid_w = self.coords.grid_size
            self.hilbert = self.coords.order == tuple(
                hilbert_order(grid_h, grid_w).tolist()
            )
        else:
            self.hilbert = hilbert
        self.max_batch = max_batch
        self.low_vram = low_vram
        self.patches_per_backward = patches_per_backward
        self.rasterizer = WeightedRasterizer() if rasterizer is None else rasterizer

    @property
    def co_patches(self) -> Float[Tensor, "P S 2"]:
        """Patch coordinate tensors from :attr:`coords`."""
        return self.coords.co_patches

    @property
    def co_centers(self) -> Float[Tensor, "P 2"]:
        """Patch center coordinates from :attr:`coords`."""
        return self.coords.co_centers

    @property
    def _order(self) -> list[int]:
        """Patch traversal order from :attr:`coords`."""
        return list(self.coords.order)

    @property
    def _flat_patches(self) -> Float[Tensor, "PS 2"]:
        P, S, _ = self.co_patches.shape
        return self.co_patches.reshape(P * S, 2).contiguous()

    @property
    def _local_idx(self) -> Integer[Tensor, "S"]:
        return torch.arange(self.coords.side, device=self.device)

    @property
    def _patch_sides(self) -> Integer[Tensor, "P"]:
        return self.coords.patch_sides

    @property
    def _patch_hs(self) -> Integer[Tensor, "P"]:
        return self.coords.patch_hs

    @property
    def _patch_ws(self) -> Integer[Tensor, "P"]:
        return self.coords.patch_ws

    def _rebuild_coords(
        self,
        patch_size: int | None,
        padding: Padding,
        size: Size | None = None,
    ) -> None:
        target = self.size if size is None else size
        self.coords = PatchedCoords.from_size(
            target,
            patch_size=patch_size,
            padding=padding,
            device=self.device,
            hilbert=self.hilbert,
        )
        self.patch_size = patch_size
        self.padding = padding
        self.patch_spec = self.coords.spec

    def set_patch_size(
        self,
        patch_size: int | None,
        padding: Padding | tuple[int, int, int, int] | None = None,
    ):
        """Rebuild the patch coordinate grid with a new patch size.

        Replaces ``self.coords`` with a new immutable :class:`PatchedCoords`
        rather than mutating the shared grid.
        """
        pad = self.padding if padding is None else Padding.from_any(padding)
        self._rebuild_coords(patch_size, pad)

    def set_dimensions(self, size: Size | tuple[int, int]):
        """Set the logical image :class:`Size` and rebuild the coordinate grid."""
        self._rebuild_coords(self.patch_size, self.padding, Size.from_any(size))

    def set_padding(self, padding: Padding | tuple[int, int, int, int]):
        """Change the padding and rebuild the patch coordinate grid."""
        self.set_patch_size(self.patch_size, Padding.from_any(padding))

    def to(self, device: torch.device) -> Sampler:
        """Move coordinate tensors to *device*.

        Returns:
            out: Self.
        """
        self.coords = self.coords.to(device)
        self.device = device
        return self

    @property
    def size(self) -> Size:
        """Logical image size."""
        return self.coords.spec.size

    @property
    def padded_size(self) -> Size:
        """Image size including padding."""
        return self.coords.padded_size

    @property
    def padded_dims(self) -> Size:
        """Image size including padding (alias of :attr:`padded_size`)."""
        return self.padded_size

    @property
    def num_patches(self) -> int:
        """Number of sampling patches."""
        return self.coords.num_patches

    def _compute_patch_masks(self, p: Primitive) -> Bool[Tensor, "P N"]:
        """Compute per-patch primitive culling masks for an entire epoch.

        Primitive parameters do not change between optimizer steps, so the
        result can be reused for every patch batch in the epoch.
        """
        return p.patch_mask(
            self.co_centers,
            self._patch_sides,
            self._patch_hs,
            self._patch_ws,
        )

    def _groups(
        self,
        p: Primitive,
        *,
        patch_masks: Bool[Tensor, "P N"] | None = None,
        order: Sequence[int] | None = None,
        merge: bool = True,
        max_group: int | None = None,
    ) -> Iterator[SampleGroup]:
        """Yield sample groups in traversal order.

        ``patch_ids`` records each row's native flat coordinate ID so callers
        can undo the traversal, including when a patch was split into chunks.
        ``max_group`` caps the number of patches merged into one group.
        """
        if p.device != self.device:
            raise ValueError(
                f"Sampler and primitive must be on same device. Currently: {self.device}, {p.device}."
            )
        traversal = list(self.coords.order) if order is None else list(order)
        rasterizer = self.rasterizer
        max_batch = self.max_batch
        can_merge = merge and (max_batch is not None or max_group is not None)
        S = self.coords.side
        device = self.coords.device
        patch_masks = (
            self._compute_patch_masks(p) if patch_masks is None else patch_masks
        )
        if max_batch is None and not can_merge:
            sums = []
            bits = []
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
            with p.masked(mask, indices=idx):
                return rasterizer(p(batch.unsqueeze(0)))[0]  # (1, S, 4) -> (S, 4)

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
            union_np = None
            union_bits = 0
            union_count = 0
            if masks_cpu is not None:
                union_bits = bits[pid]
                union_count = sums[pid]
                union_np = masks_cpu[pid].copy()
                oversized = max_batch is not None and union_count * S >= max_batch
            if can_merge and not oversized:
                while i < len(traversal):
                    if max_group is not None and len(group) >= max_group:
                        break
                    cand = int(traversal[i])
                    if max_batch is not None and (union_count + sums[cand]) * (co_size + S) >= max_batch:
                        break
                    mask = mask | patch_masks[cand]
                    union_bits |= bits[cand]
                    union_np |= masks_cpu[cand]
                    union_count = union_bits.bit_count()
                    co_size += S
                    group.append(cand)
                    i += 1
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
            idx = (
                None
                if union_np is None
                else torch.from_numpy(np.flatnonzero(union_np).astype(np.int64)).to(
                    device
                )
            )
            if oversized:
                # Single patch too large: chunk its pixels.
                chunk = max(1, max_batch // max(int(mask.sum().item()), 1))
                s = 0
                while s < co.shape[0]:
                    e = min(s + chunk, co.shape[0])
                    yield SampleGroup(_compute_patch(co[s:e], mask, idx), co[s:e], ids[s:e])
                    s = e
            else:
                yield SampleGroup(_compute_patch(co, mask, idx), co, ids)

    def patch_batches(
        self,
        p: Primitive,
        *,
        patch_masks: Bool[Tensor, "P N"] | None = None,
    ) -> Iterator[PatchBatch]:
        """Yield assembled patches in deterministic traversal order.

        Covers every patch in ``coords.order`` exactly once. Each yielded
        batch contains at most ``patches_per_backward`` patches and is the
        unit of one backward pass in :class:`~splx.training.Trainer`.

        Args:
            p: Primitive to render.
            patch_masks: Optional precomputed ``(P, N)`` culling masks from
                :meth:`_compute_patch_masks`, reused across the epoch.

        Yields:
            ``PatchBatch(patch_ids, patches)`` with ``patches`` of shape
            ``(K, 4, Hp, Wp)``.
        """
        if patch_masks is None:
            patch_masks = self._compute_patch_masks(p)
        order = self.coords.order
        K = self.patches_per_backward
        S = self.coords.side
        Hp, Wp = self.coords.patch_shape
        P = self.coords.num_patches
        device = self.coords.device
        pid_to_pos = torch.full((P,), -1, dtype=torch.long, device=device)

        for start in range(0, P, K):
            batch_order = order[start : start + K]
            rows, ids = [], []
            for group in self._groups(
                p, patch_masks=patch_masks, order=batch_order, max_group=K
            ):
                rows.append(group.sample)
                ids.append(group.patch_ids)
            all_rows = torch.cat(rows, dim=0)
            all_ids = torch.cat(ids, dim=0)
            k = len(batch_order)
            pid_to_pos.fill_(-1)
            pid_to_pos[torch.tensor(batch_order, dtype=torch.long, device=device)] = (
                torch.arange(k, dtype=torch.long, device=device)
            )
            target = pid_to_pos[all_ids // S] * S + all_ids % S
            flat = torch.empty((k * S, 4), dtype=all_rows.dtype, device=device)
            flat[target] = all_rows
            patches = flat.reshape(k, S, 4).permute(0, 2, 1).reshape(k, 4, Hp, Wp)
            yield PatchBatch(patch_ids=batch_order, patches=patches)

    def samples(
        self, p: Primitive
    ) -> Iterator[tuple[Float[Tensor, "S C"], Float[Tensor, "S 2"]]]:
        """Yield rasterized sample batches with their coordinates.

        Args:
            p: Primitive to sample.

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
        for group in self._groups(p):
            yield group.sample, group.co

    def rasterize(
        self,
        p: Primitive,
        max_batch: int | None = None,
        low_vram: bool | None = None,
    ) -> Float[Tensor, "B C H W"]:
        """Rasterize the primitive to a full (padded) image.

        Args:
            p: Primitive to render.
            max_batch: Optional one-shot override of ``self.max_batch``,
                restored afterwards.
            low_vram: Optional one-shot override of ``self.low_vram``.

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
            for group in self._groups(p):
                gen.append(group.sample.cpu() if lv else group.sample)
                ids.append(group.patch_ids.cpu() if lv else group.patch_ids)
            # Restore native row-major patch order. ids is a permutation of
            # range(P*S), so scatter the inverse instead of sorting it.
            rows = torch.cat(gen, dim=0)
            all_ids = torch.cat(ids, dim=0)
            inverse = torch.empty_like(all_ids)
            inverse[all_ids] = torch.arange(all_ids.numel(), device=all_ids.device)
            patch_gen = rows[inverse].reshape(P, S, 4)
            return ImgUtils.assemble_patches(patch_gen, self.padded_size)
        finally:
            if saved is not None:
                self.max_batch = saved

    def render(
        self,
        p: Primitive,
        max_batch: int | None = None,
        low_vram: bool | None = None,
    ) -> ImageTensor:
        """Rasterize the primitive and wrap the result in a ImageTensor.

        Args:
            p: Primitive to render.
            max_batch: Optional one-shot override of ``self.max_batch``.
            low_vram: Optional one-shot override of ``self.low_vram``.

        Returns:
            ImageTensor of the rendered image.
        """
        return ImageTensor(
            self.rasterize(p, max_batch=max_batch, low_vram=low_vram),
            padding=self.padding,
        )

    @classmethod
    def train_sampler(
        cls,
        source: PatchedImage | PatchedCoords | ImageTensor | Size | None = None,
        *,
        size: Size | tuple[int, int] | None = None,
        patch_size: int | None = None,
        max_batch: int | None = None,
        rasterizer: Rasterizer | None = None,
        padding: Padding | tuple[int, int, int, int] = Padding(),
        device: torch.device | None = None,
        hilbert: bool = True,
        patches_per_backward: int = 1,
    ) -> Sampler:
        """Create a sampler configured for training-time rendering.

        Training renders must be deterministic, silent, and grad-friendly,
        so ``low_vram`` is forced off (keeps the autograd graph on one
        device). Pass a :class:`PatchedImage` or :class:`PatchedCoords` as
        *source* to share its patching contract with targets and losses.

        Args:
            source: Image or coordinates supplying the patching contract, or
                a logical image :class:`Size`.
            size: Logical image :class:`Size` when *source* is omitted.
            patch_size: Side length of square patches when building coords.
            max_batch: Coordinate-times-primitive budget per sample step.
            rasterizer: Rasterizer aggregating SampleOutputs; defaults to
                ``WeightedRasterizer``.
            padding: Padding as (top, bottom, left, right).
            device: Device for coordinate tensors.
            hilbert: If True, traverse patches in Hilbert order when building
                coords; ignored when *source* already supplies
                :class:`PatchedCoords`.
            patches_per_backward: Maximum number of patches per yielded batch.

        Returns:
            Sampler configured for training.
        """
        sampler = cls(
            source,
            size=size,
            patch_size=patch_size,
            max_batch=max_batch,
            rasterizer=rasterizer,
            padding=padding,
            low_vram=False,
            device=device,
            hilbert=hilbert,
            patches_per_backward=patches_per_backward,
        )
        sampler.low_vram = False
        return sampler
