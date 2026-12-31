"""MultiPrimitive container grouping named child primitives."""

from __future__ import annotations

import logging
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Any

import torch
from jaxtyping import Bool, Float, Integer
from torch import Tensor, nn

from ..rendering.sample_output import SampleOutput
from .base import (
    ParamDef,
    Primitive,
    SampleProcessor,
    nomask,
    unbatched_method,
    with_sampling_batch,
)
from .mask_stack import Mask, MaskStack, PackedIndices, ValidMask
from .refinement_mask import BranchMask, RefinementMask, join_path, split_path

if TYPE_CHECKING:
    from ..training.refinement.base import FilterRule, SplitRule
    from ..training.regularizers.base import Regularizer

_logger = logging.getLogger(__name__)


class MultiPrimitive(Primitive):
    """Container holding named child primitives.

    ``len()`` is the sum of the children's (mask-aware) lengths. The
    ``masked`` context slices a single boolean mask spanning all children
    (in ``self.primitives`` order) and enters each child's own ``masked``
    context. Refinement rules, regularizers and sample processors are
    broadcast to every child.

    Attributes:
        primitives (nn.ModuleDict): Child primitives by name.

    Notes:
        - ``forward`` concatenates child ``SampleOutput`` s along the
          primitive axis; ``sample_rgb``/``sample_weights`` do the same.
        - ``check_filter``/``check_split`` delegate to children and return
          per-child masks keyed by child name; like the single-primitive
          variants they are mask-independent (sized to each child's full
          parameter set).
    """

    def __init__(
        self,
        primitives: dict[str, Primitive],
        filter_rules: list[FilterRule] | None = None,
        split_rules: list[SplitRule] | None = None,
        sample_processors: list[SampleProcessor] | None = None,
        regularizers: dict[str, tuple[Regularizer, float]] | None = None,
    ):
        """
        Args:
            primitives: Child primitives by name.
            filter_rules: Filter rules broadcast to every child.
            split_rules: Split rules broadcast to every child.
            sample_processors: Sample processors broadcast to every child.
            regularizers: Name -> (regularizer, weight) broadcast to every child.
        """
        super().__init__()
        self.primitives = nn.ModuleDict(primitives)
        if filter_rules is not None:
            for f in filter_rules:
                self.add_filter_rule(f)
        if split_rules is not None:
            for s in split_rules:
                self.add_split_rule(s)
        if sample_processors is not None:
            for s in sample_processors:
                self.add_sample_processor(s)
        if regularizers is not None:
            for name, (r, weight) in regularizers.items():
                self.add_regularizer(name, r, weight)
        self._rescale_primitives()

    def _rescale_primitives(self):
        total = len(self)
        if total == 0:
            return
        for prim in self.primitives.values():
            factor = len(prim) / total
            if factor != 1.0:
                prim.scale(factor)

    @contextmanager
    def masked(
        self,
        mask: Mask,
        *,
        indices: PackedIndices | None = None,
        valid: ValidMask | None = None,
    ):
        """Context manager for implicit masking of per-splat parameters.

        The mask is sliced by each child's (mask-aware) length, in
        ``self.primitives`` order, and each child enters its own ``masked``
        context. Supports stacked contexts (inner masks compose with outer).

        Args:
            mask: Boolean keep-mask spanning all children, 1D or 2D.
            indices: Packed global primitive indices spanning all children;
                partitioned by raw value range into tight child-local packed
                indices. Ignored when None or in a nested context (matching
                :meth:`MaskStack.compose`).
            valid: Validity mask matching ``indices``.

        Yields:
            None.
        """
        nested = self.active
        outer_indices = self.__dict__.get("_batched_indices") if nested else None
        with ExitStack() as stack:
            si = 0
            packed_si = 0
            for prim in self.primitives.values():
                ei = si + len(prim)
                if nested and outer_indices is not None:
                    B, W = outer_indices.shape
                    dev = outer_indices.device
                    outer_valid = self.__dict__.get("_batched_valid")
                    val = (
                        torch.ones_like(outer_indices, dtype=torch.bool)
                        if outer_valid is None
                        else outer_valid
                    )
                    rows = torch.arange(B, device=dev).unsqueeze(1).expand_as(outer_indices)
                    sel = (outer_indices >= si) & (outer_indices < ei) & val
                    local_mask = torch.zeros((B, ei - si), dtype=torch.bool, device=dev)
                    local_mask[
                        rows[sel], (outer_indices[sel] - si).clamp(min=0, max=ei - si - 1)
                    ] = True
                    child_indices, child_valid = MaskStack._pack(
                        local_mask, width=min(W, ei - si)
                    )
                    packed_ei = packed_si + child_indices.shape[1]
                    inner = mask[..., packed_si:packed_ei]
                    inner_2d = inner.unsqueeze(0) if inner.ndim == 1 else inner
                    raw_inner = torch.zeros((B, ei - si), dtype=torch.bool, device=dev)
                    raw_inner[rows[child_valid], child_indices[child_valid]] = inner_2d[
                        child_valid
                    ]
                    stack.enter_context(
                        prim.masked(raw_inner if mask.ndim == 2 else raw_inner[0])
                    )
                    packed_si = packed_ei
                elif indices is not None and not nested:
                    dev = indices.device
                    B = 1 if indices.ndim == 1 else indices.shape[0]
                    W = indices.numel() if indices.ndim == 1 else indices.shape[1]
                    ind = indices.unsqueeze(0) if indices.ndim == 1 else indices
                    val = (
                        torch.ones_like(ind, dtype=torch.bool)
                        if valid is None
                        else (valid.unsqueeze(0) if valid.ndim == 1 else valid)
                    )
                    sel = (ind >= si) & (ind < ei) & val
                    local_mask = torch.zeros(
                        (B, ei - si), dtype=torch.bool, device=dev
                    )
                    rows = torch.arange(B, device=dev).unsqueeze(1).expand_as(ind)
                    local_mask[
                        rows[sel], (ind[sel] - si).clamp(min=0, max=ei - si - 1)
                    ] = True
                    child_indices, child_valid = MaskStack._pack(
                        local_mask, width=min(W, ei - si)
                    )
                    if indices.ndim == 1:
                        child_indices, child_valid = child_indices[0], child_valid[0]
                    stack.enter_context(
                        prim.masked(
                            mask[..., si:ei],
                            indices=child_indices,
                            valid=child_valid,
                        )
                    )
                else:
                    stack.enter_context(prim.masked(mask[..., si:ei]))
                si = ei
            yield

    @contextmanager
    def masked_batched(
        self,
        indices: Integer[Tensor, "B W"],
        valid: Bool[Tensor, "B W"],
    ):
        """Mask with one padded primitive subset per batch row."""
        mask = MaskStack.mask_from_indices(indices, valid, len(self))
        prev_indices = self.__dict__.get("_batched_indices")
        prev_valid = self.__dict__.get("_batched_valid")
        self._batched_indices = indices
        self._batched_valid = valid
        try:
            with self.masked(mask, indices=indices, valid=valid):
                yield
        finally:
            if prev_indices is None:
                self.__dict__.pop("_batched_indices", None)
                self.__dict__.pop("_batched_valid", None)
            else:
                self._batched_indices = prev_indices
                self._batched_valid = prev_valid

    @contextmanager
    def unmasked(self):
        """Temporarily suspend mask contexts on every child primitive."""
        with ExitStack() as stack:
            for prim in self.primitives.values():
                stack.enter_context(prim.unmasked())
            yield

    @contextmanager
    def unbatched(self):
        """Temporarily remove the leading sampling axis from every child."""
        with ExitStack() as stack:
            for prim in self.primitives.values():
                stack.enter_context(prim.unbatched())
            yield

    @property
    def active(self) -> bool:
        """Whether any child has an active mask context."""
        return any(prim.active for prim in self.primitives.values())

    @contextmanager
    def cache_properties(self):
        """Context manager enabling caching of ``primitive_property`` values.

        While active, ``primitive_property(..., cached=True)`` properties
        compute once and return cached values on subsequent accesses. The
        cache is cleared on exit. Supports nesting (outermost exit clears).

        Yields:
            None.
        """
        with ExitStack() as stack:
            for prim in self.primitives.values():
                stack.enter_context(prim.cache_properties())
            yield

    def clear_cache(self):
        """Manually clear the property cache on every child."""
        for prim in self.primitives.values():
            prim.clear_cache()

    def __len__(self) -> int:
        """Number of primitives in this object."""
        return sum([len(prim) for prim in self.primitives.values()])

    def __getitem__(self, key: str) -> Primitive:
        """Child primitive by name."""
        return self.primitives[key]

    @torch.no_grad()
    def _raw_patch_mask(
        self,
        centers: Float[Tensor, "P 2"],
        patch_sizes: Integer[Tensor, P],
        H: Integer[Tensor, P],
        W: Integer[Tensor, P],
    ) -> Bool[Tensor, "P N"]:
        return torch.cat(
            [
                prim.patch_mask(centers, patch_sizes, H, W)
                for prim in self.primitives.values()
            ],
            dim=1,
        )

    @nomask
    @torch.no_grad()
    def filter(self, mask: RefinementMask) -> MultiPrimitive:
        """In-place index selection of per-splat elements.

        Filters primitive parameters to keep only elements matching ``mask``.
        Modifies the primitive in-place.

        Args:
            mask: Branch refinement mask keyed by child name; a raw dict of
                child masks is accepted.

        Notes:
            - Only applies to per-splat parameters (shape[0] == len(self)).
            - Used by refinement rules to cull primitives.
        """
        mask = RefinementMask.coerce(mask)
        if mask is None:
            return self
        for name, submask in mask.items():
            self.primitives[name].filter(submask)
        return self

    @nomask
    @torch.no_grad()
    def split(self, mask: RefinementMask) -> MultiPrimitive:
        """Split instances at given indices."""
        mask = RefinementMask.coerce(mask)
        if mask is None:
            return self
        for name, submask in mask.items():
            self.primitives[name].split(submask)
        return self

    def forward(self, co: Float[Tensor, "B Nc 2"]) -> SampleOutput:
        """Sample primitive values at batch of coordinate sets.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            SampleOutput with a leading batch dimension.

        Notes:
            - Uses masked per-splat parameters if context is active.
        """
        return SampleOutput.cat(*[p(co) for p in self.primitives.values()])

    @with_sampling_batch
    def sample_rgb(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np 3"]:
        """Sample per-primitive RGB values by concatenating child values."""
        return self._sample_rgb(co, **kwargs)

    def _sample_rgb(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np 3"]:
        """Sample per-primitive RGB values at coordinates.

        Delegates to each contained primitive (each mask-aware under an
        active context) and concatenates along the primitive axis.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            RGB values (B, Nc, Np, 3), ``Np`` the (masked) primitive total.
        """
        return torch.cat(
            [p.sample_rgb(co, **kwargs) for p in self.primitives.values()], dim=2
        )

    @with_sampling_batch
    def sample_weights(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np"]:
        """Sample per-primitive weights by concatenating child weights."""
        return self._sample_weights(co, **kwargs)

    def _sample_weights(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np"]:
        """Sample per-primitive weights at coordinates.

        Delegates to each contained primitive (each mask-aware under an
        active context) and concatenates along the primitive axis.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            Weights (B, Nc, Np), ``Np`` the (masked) primitive total.
        """
        return torch.cat(
            [p.sample_weights(co, **kwargs) for p in self.primitives.values()], dim=2
        )

    @nomask
    @torch.no_grad()
    def append(
        self,
        other: MultiPrimitive,
        weight: float | dict[str, float] = 0.0,
        ignore_exclusive: bool = False,
    ) -> MultiPrimitive:
        """Append another MultiPrimitive's children in-place.

        Children with matching keys are concatenated into the existing
        child; unmatched children are added by name.

        Args:
            other: MultiPrimitive to append.
            weight: Interpolation weight for global (stable) params of
                matching children. 0 = keep original, 1 = use new. A dict
                maps child name to per-child weight.
            ignore_exclusive: Skip unmatched children instead of adding them.

        Returns:
            out: Self, modified in-place.
        """
        for key, prim in other.primitives.items():
            if key in self.primitives:
                if isinstance(weight, dict):
                    w = weight.get(key, 0.0)
                else:
                    w = weight
                self.primitives[key].append(prim, weight=w)
            elif not ignore_exclusive:
                self.primitives[key] = prim.copy()
        return self

    @classmethod
    def cat(cls, primitives: list[MultiPrimitive]) -> MultiPrimitive:
        """Concatenate named children of several MultiPrimitives into a new one.

        Args:
            primitives: Containers to append in order.

        Returns:
            out: New container with children concatenated by name.
        """
        out = cls({})
        for p in primitives:
            out.append(p)
        return out

    @nomask
    @torch.no_grad()
    def adjust_to_canvas(self, H: int, W: int) -> MultiPrimitive:
        """Adjust every child to the target aspect ratio."""
        target_ar = torch.tensor(H / W, device=self._aspect_ratio.device)
        self._aspect_ratio.copy_(target_ar)
        for prim in self.primitives.values():
            prim.adjust_to_canvas(H, W)
        return self

    @torch.no_grad()
    def scale(self, factor: float | Float[Tensor, ""]):
        """Scale every child by ``factor``."""
        for prim in self.primitives.values():
            prim.scale(factor)

    def update_parameters(self, updates: dict[str, dict[str, Tensor]]):
        """Update parameters with new tensors.

        Replaces parameters with new tensors. After update, validates that
        all per-splat parameters have the same size in their first dimension.

        Args:
            updates: Dict of Dict mapping parameter names to new tensors.

        Raises:
            KeyError: If a parameter name is not found.
            ValueError: If per-splat parameters have inconsistent first-dimension sizes.
        """
        for name, updated_params in updates.items():
            prim = self.primitives[name]
            prim.update_parameters(updated_params)

    @nomask
    def param_groups(self) -> list[dict[str, nn.Parameter | Any]]:
        """Collect children's optimizer param groups.

        Group names are prefixed with ``<child>$$`` for display; each group's
        ``"path"`` tuple is the structural key used by ``OptimizerWrapper``.

        Returns:
            out: Children's param groups with prefixed names.
        """
        groups = []
        for name, prim in self.primitives.items():
            pg = prim.param_groups()
            for g in pg:
                g["name"] = join_path((name,), g["name"])
                g["path"] = (name, *g["path"])
            groups.extend(pg)
        return groups

    def add_split_rule(self, rule: SplitRule):
        """Register the split rule with every child."""
        for prim in self.primitives.values():
            prim.add_split_rule(rule)

    def add_filter_rule(self, rule: FilterRule):
        """Register the filter rule with every child."""
        for prim in self.primitives.values():
            prim.add_filter_rule(rule)

    def add_sample_processor(self, proc: SampleProcessor):
        """Append the sample processor to every child."""
        for prim in self.primitives.values():
            prim.add_sample_processor(proc)

    def add_regularizer(self, name: str, reg: Regularizer, weight: float = 0.1):
        """Attach the regularizer to every child.

        Args:
            name: Regularizer key (prefixed per child in ``compute_regularization``).
            reg: Regularizer evaluated over each child.
            weight: Loss weight multiplied onto each child's term.
        """
        for prim in self.primitives.values():
            prim.add_regularizer(name, reg, weight)

    def compute_regularization(self) -> dict[str, Float[Tensor, ""]]:
        """Evaluate every child's regularizers.

        Returns:
            out: Weighted scalar term per ``<child>_<regularizer>`` key.
        """
        regs = {}
        for p_name, prim in self.primitives.items():
            for r_name, r in prim.compute_regularization().items():
                regs[f"{p_name}_{r_name}"] = r
        return regs

    @nomask
    @unbatched_method
    @torch.no_grad()
    def check_filter(self) -> RefinementMask | None:
        """Run filter rules on every child.

        Mask-independent: children evaluate on their full parameter sets.

        Returns:
            out: ``BranchMask`` of per-child keep masks. None if nothing
            to cull.
        """
        filtered = {}
        for name, prim in self.primitives.items():
            f = prim.check_filter()
            if f is not None:
                filtered[name] = f
        if len(filtered) == 0:
            return None
        return BranchMask(filtered)

    @nomask
    @unbatched_method
    @torch.no_grad()
    def check_split(self) -> RefinementMask | None:
        """Run split rules on every child.

        Mask-independent: children evaluate on their full parameter sets.

        Returns:
            out: ``BranchMask`` of per-child split masks. None if nothing
            to split.
        """
        split = {}
        for name, prim in self.primitives.items():
            s = prim.check_split()
            if s is not None:
                split[name] = s
        if len(split) == 0:
            return None
        return BranchMask(split)

    @nomask
    def state_dict(self, *args, **kwargs) -> dict[str, Any]:
        """State dict extended with per-child ParamDef metadata.

        ParamDef fields are stored under ``<child>$$<param>`` keys so a
        reload can rebuild parameter trainability and learning-rate modifiers.

        Returns:
            out: State dict including ParamDef metadata.
        """
        state = super().state_dict(*args, **kwargs)
        prefix = kwargs.get("prefix", args[1] if len(args) > 1 else "")
        for name, prim in self.primitives.items():
            for p_name, p_def in prim._param_defs.items():
                state[prefix + join_path((name,), p_name)] = p_def.to_dict()
        return state

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        state_dict.pop(prefix + "_class", None)
        state_dict.pop(prefix + "_size", None)
        state_dict.pop(prefix + "_param_defs", None)

        child_pds: dict[str, dict[str, ParamDef]] = {n: {} for n in self.primitives}
        for key in list(state_dict.keys()):
            if not key.startswith(prefix):
                continue
            suffix = key[len(prefix) :]
            parsed = split_path(suffix)
            if parsed is None:
                continue
            child_name, p_name = parsed
            if child_name not in self.primitives:
                continue  # belongs to a deeper descendant
            data = state_dict.pop(key, None)
            if data is None:
                continue
            if p_name not in self.primitives[child_name]._param_defs:
                continue
            child_pds[child_name][p_name] = ParamDef.from_dict(data)

        for name, pds in child_pds.items():
            if pds:
                self.primitives[name].update_paramdefs(pds)

        for c_name, child in self.primitives.items():
            c_prefix = prefix + "primitives." + c_name + "."
            for p_name, param in list(child._parameters.items()) + list(
                child._buffers.items()
            ):
                if param is None:
                    continue
                key = c_prefix + p_name
                if key not in state_dict:
                    continue
                ckpt = state_dict[key]
                if param.shape == ckpt.shape:
                    continue
                if param.ndim != ckpt.ndim:
                    continue
                if param.shape[1:] != ckpt.shape[1:]:
                    continue
                new_tensor = torch.empty_like(ckpt)
                if p_name in child._parameters:
                    child._parameters[p_name] = nn.Parameter(
                        new_tensor, requires_grad=param.requires_grad
                    )
                else:
                    child._buffers[p_name] = new_tensor

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
