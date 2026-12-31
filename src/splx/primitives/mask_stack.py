"""Mask frame stack for implicit per-splat parameter masking."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from jaxtyping import Bool, Integer, Shaped
from torch import Tensor

Mask = Bool[Tensor, "N"] | Bool[Tensor, "B N"]
PackedIndices = Integer[Tensor, "W"] | Integer[Tensor, "B W"]
ValidMask = Bool[Tensor, "W"] | Bool[Tensor, "B W"]
Gathered = Shaped[Tensor, "W ..."] | Shaped[Tensor, "B W ..."]


@dataclass
class MaskFrame:
    """One active ``masked`` context.

    Attributes:
        mask: Composed keep-mask over raw per-splat parameters.
        indices: Packed raw-parameter indices; padded lanes are ignored
            via ``valid``.
        valid: Which entries of ``indices`` are real.
        batched: Whether this frame was created from a 2D mask/indices
            (batched sampling) rather than a 1D frame; gathered parameters
            always have a leading batch axis ``(B, W, ...)`` (``B = 1`` for
            1D frames).
        raw_size: Raw per-splat first-dimension length at the first gather of
            this frame; extended if rows are appended inside the context.
        gather_cache: Gathered parameter tensors keyed by parameter name.
    """

    mask: Mask
    indices: PackedIndices
    valid: ValidMask
    batched: bool = False
    raw_size: int | None = None
    gather_cache: dict[str, Tensor] = field(default_factory=dict)


class MaskStack:
    """Stack of active implicit-mask frames for one primitive.

    Notes:
        - Every gather returns a leading sampling axis ``B``: ``(1, N, ...)``
          with no frame, ``(1, W, ...)`` for a 1D frame, and ``(B, W, ...)``
          for a batched frame. ``unmasked()`` suspends frames but keeps that
          rank contract; ``unbatched()`` removes the leading axis.
        - An explicitly batched frame (2D mask or 2D indices) keeps a
          rectangular ``(B, W)`` packed index matrix with a ``(B, W)``
          validity mask.
        - Masks compose in raw primitive-index space: an inner 1D mask
          broadcasts over ``B``, an inner batched mask must have the same
          ``B``, and a masked-width inner mask is allowed only when ``B == 1``.
        - Nested composition of batched frames uses a fixed-width cumsum on
          the device, never reading a scalar onto the host.
        - Gathered parameter tensors are cached per frame, so parameters must
          not be mutated in place inside a context; use ``@nomask`` methods.
    """

    def __init__(self):
        self._frames: list[MaskFrame] = []
        self._unbatched = 0

    @property
    def active(self) -> bool:
        """Whether any mask frame is active."""
        return bool(self._frames)

    @property
    def batched(self) -> bool:
        """Whether the innermost frame carries a leading batch dimension."""
        return self._frames[-1].batched if self._frames else False

    @property
    def indices(self) -> PackedIndices | None:
        """Packed indices of the innermost frame, or None when inactive."""
        return self._frames[-1].indices if self._frames else None

    @property
    def primitive_count(self) -> int | None:
        """Padded primitive width of the innermost frame, or None when inactive."""
        return self._frames[-1].indices.shape[-1] if self._frames else None

    @property
    def valid(self) -> ValidMask | None:
        """Validity mask of the innermost frame, or None when inactive."""
        return self._frames[-1].valid if self._frames else None

    @staticmethod
    def mask_from_indices(
        indices: Integer[Tensor, "B W"],
        valid: Bool[Tensor, "B W"],
        n_raw: int,
    ) -> Bool[Tensor, "B N"]:
        """Build a raw-index keep-mask from padded per-row indices.

        Uses ``scatter_reduce_(amax)`` rather than boolean indexing so padded
        lanes cannot erase a valid lane at the same raw index and no device
        ``nonzero`` (host sync) is introduced.
        """
        B = indices.shape[0]
        dev = indices.device
        mask = torch.zeros((B, n_raw), dtype=torch.uint8, device=dev)
        mask.scatter_reduce_(
            1,
            indices.clamp(min=0, max=n_raw - 1),
            valid.to(torch.uint8),
            reduce="amax",
            include_self=False,
        )
        return mask.bool()

    def compose(
        self,
        mask: Mask,
        *,
        indices: PackedIndices | None = None,
        valid: ValidMask | None = None,
    ) -> MaskFrame:
        """Build a frame for ``mask`` against the current innermost frame.

        Args:
            mask: Boolean keep-mask over raw primitive indices, 1D or 2D.
            indices: Precomputed packed indices for an outer frame; ignored
                for nested frames.
            valid: Validity mask matching ``indices``.

        Raises:
            ValueError: If the batch size or mask width is incompatible with
                the active frame.
        """
        old = self._frames[-1] if self._frames else None
        frame_batched = (
            (indices.ndim == 2)
            if indices is not None
            else (mask.ndim == 2 or (old is not None and old.batched))
        )
        if old is None:
            if not frame_batched:
                idx = (
                    (indices if indices.ndim == 1 else indices[0])
                    if indices is not None
                    else torch.nonzero(mask, as_tuple=True)[0]  # (N,) -> (W,)
                )
                val = (
                    torch.ones_like(idx, dtype=torch.bool)
                    if valid is None
                    else (valid[0] if valid.ndim == 2 else valid)
                )
                return MaskFrame(mask=mask, indices=idx, valid=val)
            mask2 = mask if mask.ndim == 2 else mask.unsqueeze(0)
            if indices is not None:
                idx = indices if indices.ndim == 2 else indices.unsqueeze(0)
                val = (
                    torch.ones_like(idx, dtype=torch.bool)
                    if valid is None
                    else (valid if valid.ndim == 2 else valid.unsqueeze(0))
                )
                if idx.shape[0] != mask2.shape[0]:
                    raise ValueError("Batch size mismatch between mask and indices.")
            else:
                if mask2.shape[0] == 1:
                    flat = torch.nonzero(mask2[0], as_tuple=True)[0]  # (N,) -> (W,)
                    idx = flat.unsqueeze(0)
                    val = torch.ones(
                        (1, flat.numel()), dtype=torch.bool, device=mask.device
                    )
                else:
                    idx, val = self._pack(mask2, width=mask2.shape[1])
            return MaskFrame(mask=mask2, indices=idx, valid=val, batched=True)

        if not old.batched:
            if mask.ndim != 1 or indices is not None:
                raise ValueError("Cannot stack a batched mask on an unbatched frame.")
            old_mask = old.mask
            if mask.shape == old_mask.shape:
                composed = old_mask & mask  # (N,) & (N,) -> (N,)
            elif mask.shape[0] == old.indices.numel():
                m = old_mask.clone()
                m[old_mask] = m[old_mask] & mask  # (W,) & (W,) -> (W,)
                composed = m
            else:
                raise ValueError(
                    "Mask incompatible within current nested mask context."
                )
            idx = torch.nonzero(composed, as_tuple=True)[0]  # (N,) -> (W,)
            val = torch.ones_like(idx, dtype=torch.bool)
            return MaskFrame(
                mask=composed, indices=idx, valid=val, raw_size=old.raw_size
            )

        B, N_raw, W = old.mask.shape[0], old.mask.shape[1], old.indices.shape[1]
        if mask.ndim == 2:
            if mask.shape[0] != B:
                raise ValueError("Batch size mismatch within nested mask context.")
            M = mask.shape[1]
            inner_rows = mask
            if M == N_raw:
                inner_2d = mask
            else:
                inner_2d = None
        else:
            M = mask.shape[0]
            inner_rows = mask.unsqueeze(0).expand(B, -1)  # (W,) -> (B, W)
            if M == N_raw:
                inner_2d = inner_rows  # (B, N_raw)
            else:
                inner_2d = None
        if inner_2d is None:
            if M != W:
                raise ValueError(
                    "Mask incompatible within current nested mask context."
                )
            inner_2d = torch.zeros((B, N_raw), dtype=torch.bool, device=mask.device)
            rows = torch.arange(B, device=mask.device).unsqueeze(1).expand_as(old.indices)
            inner_2d[rows[old.valid], old.indices[old.valid]] = inner_rows[old.valid]
        composed = old.mask & inner_2d  # (B, N_raw) -> (B, N_raw)
        idx, val = self._pack(composed, width=W)
        return MaskFrame(
            mask=composed,
            indices=idx,
            valid=val,
            batched=True,
            raw_size=old.raw_size,
        )

    @staticmethod
    def _pack(
        mask: Bool[Tensor, "B N"], width: int
    ) -> tuple[Integer[Tensor, "B W"], Bool[Tensor, "B W"]]:
        """Pack a 2D keep-mask into fixed-width padded per-row indices.

        ``width`` must be at least the maximum number of True entries in any
        row; nested masks only narrow the kept set, so the parent's width
        always suffices. All shapes are fixed by ``mask`` and ``width``, so
        no host synchronisation is needed.
        """
        B, N = mask.shape
        device = mask.device
        pos = mask.long().cumsum(dim=1) - 1  # (B, N)
        rows = torch.arange(B, device=device).unsqueeze(1).expand(B, N)
        sel_rows, sel_pos = rows[mask], pos[mask].clamp(min=0)
        sel_src = torch.arange(N, device=device).unsqueeze(0).expand(B, N)[mask]
        idx = torch.zeros((B, width), dtype=torch.long, device=device)
        idx[sel_rows, sel_pos] = sel_src  # (N_true,) -> (B, W)
        counts = mask.sum(dim=1, keepdim=True)  # (B, N) -> (B, 1)
        val = torch.arange(width, device=device).unsqueeze(0) < counts  # (B, W)
        return idx, val

    @contextmanager
    def push(
        self,
        mask: Mask,
        *,
        indices: PackedIndices | None = None,
        valid: ValidMask | None = None,
    ):
        """Enter a mask context, yielding its frame."""
        frame = self.compose(mask, indices=indices, valid=valid)
        self._frames.append(frame)
        try:
            yield frame
        finally:
            self.pop()

    def pop(self) -> MaskFrame:
        """Leave the innermost mask context and return its frame."""
        return self._frames.pop()

    @contextmanager
    def unmasked(self):
        """Temporarily suspend all active mask frames."""
        saved = self._frames
        self._frames = []
        try:
            yield
        finally:
            self._frames = saved

    @contextmanager
    def unbatched(self):
        """Temporarily remove the leading sampling axis from gathered tensors.

        Supports nesting. Raises ``RuntimeError`` on gather when a batched
        frame with more than one batch row is active.
        """
        self._unbatched += 1
        try:
            yield
        finally:
            self._unbatched -= 1

    def gather(
        self, name: str, raw: Shaped[Tensor, "N ..."]
    ) -> Gathered:
        """Fetch ``raw`` with a leading sampling axis: ``(B, W, ...)``.

        Inside an ``unbatched()`` context the leading axis is omitted and
        ``(W, ...)`` is returned.

        Args:
            name: Parameter name used as the cache key.
            raw: Full, unmasked per-splat parameter.
        """
        if not self._frames:
            if self._unbatched:
                return raw
            # A fresh view avoids caching a no_grad view across grad-mode
            # in-place updates to the raw parameter.
            return raw.unsqueeze(0)  # (N, ...) -> (1, N, ...)
        frame = self._frames[-1]
        if self._unbatched and frame.batched and frame.indices.shape[0] > 1:
            raise RuntimeError("unbatched() cannot gather from a batched mask frame.")
        if frame.raw_size is None:
            frame.raw_size = raw.shape[0]
        elif raw.shape[0] > frame.raw_size:
            # Split inside a masked context appended rows; keep them.
            n_new = raw.shape[0] - frame.raw_size
            dev = raw.device
            appended = torch.arange(frame.raw_size, raw.shape[0], device=dev)
            ones = torch.ones((n_new,), dtype=torch.bool, device=dev)
            if frame.batched:
                B = frame.indices.shape[0]
                frame.indices = torch.cat(
                    [frame.indices, appended.unsqueeze(0).expand(B, n_new)], dim=1
                )
                frame.valid = torch.cat(
                    [frame.valid, ones.unsqueeze(0).expand(B, n_new)], dim=1
                )
            else:
                frame.indices = torch.cat([frame.indices, appended], dim=0)
                frame.valid = torch.cat([frame.valid, ones], dim=0)
            frame.raw_size = raw.shape[0]
            frame.gather_cache.clear()
        idx = frame.indices.reshape(-1)
        cache = frame.gather_cache
        if name not in cache:
            out = raw.index_select(0, idx)
            if frame.batched and not self._unbatched:
                B, W = frame.indices.shape
                cache[name] = out.view(B, W, *raw.shape[1:])
            elif not frame.batched and not self._unbatched:
                cache[name] = out.unsqueeze(0)  # (W, ...) -> (1, W, ...)
            else:
                cache[name] = out
        return cache[name]
