"""Primitive interface and flat-parameter Splat base class."""

from __future__ import annotations

import copy
import functools
import inspect
import logging
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, ItemsView
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from jaxtyping import Bool, Float, Integer, Shaped
from torch import Tensor, nn

from ..rendering.processors.base import SampleProcessor
from ..rendering.sample_output import SampleOutput
from .initializers.base import Initializer
from .mask_stack import Mask, MaskStack, PackedIndices, ValidMask
from .refinement_mask import LeafMask, RefinementMask
from .splitters.base import Splitter

if TYPE_CHECKING:
    from ..training.refinement.base import FilterRule, SplitRule
    from ..training.regularizers.base import Regularizer

_logger = logging.getLogger(__name__)


class _PrimitiveProperty:
    """Descriptor backing :func:`primitive_property` on :class:`Splat`."""

    def __init__(self, func: Callable[..., Any], *, per_splat: bool, cached: bool):
        if not inspect.isfunction(func):
            raise TypeError("primitive_property must decorate a method")
        self.func = func
        self.name = func.__name__
        self.per_splat = per_splat
        self.cached = cached
        self.__doc__ = func.__doc__

    def __set_name__(self, owner: type, name: str):
        # __init__ runs inside the class body before `owner` exists; this is
        # the first point where the Splat subclass can be checked. The `Splat`
        # class itself is not bound in globals yet during its own creation, so
        # accept it by identity of name and module.
        self.name = name
        if owner.__name__ == "Splat" and owner.__module__ == __name__:
            return
        if not (isinstance(owner, type) and issubclass(owner, Splat)):
            raise TypeError(
                f"primitive_property {name!r} must be declared on a Splat "
                f"subclass, got {owner.__name__}"
            )

    def _compute(self, instance: Splat) -> Any:
        if not self.cached:
            return self.func(instance)
        cache = instance._property_cache
        if instance._cache_active and self.name in cache:
            return cache[self.name]
        value = self.func(instance)
        if instance._cache_active:
            cache[self.name] = value
        return value

    def __get__(self, instance: Splat | None, owner: type[Splat]) -> Any:
        if instance is None:
            return self
        return self._compute(instance)


def primitive_property(*, per_splat: bool, cached: bool):
    """Declare whether a property is per-splat and whether it is cached.

    Args:
        per_splat: Whether the property represents a per-splat attribute
            (matching ``ParamDef.per_splat``) rather than a value global to the
            whole primitive. Every per-splat parameter and property always
            carries a leading sampling-batch axis ``B`` (``B = 1`` outside
            sampling), including inside ``@nomask`` / ``unmasked()``, except
            inside ``unbatched()``.
        cached: If True, compute once per ``cache_properties()`` context;
            otherwise recompute on every access.
    """

    def decorate(func):
        return _PrimitiveProperty(func, per_splat=per_splat, cached=cached)

    return decorate


def with_sampling_batch(method):
    """Mark a sampling method whose per-splat inputs carry a leading batch axis."""
    return method


def with_sampling_batch_result(method):
    """Mark a sampling method whose results carry a leading batch axis."""
    return method


class nomask:
    """Descriptor decorator running a Primitive method inside an ``unmasked`` context.

    Behaves like the wrapped method outside an ``unmasked()`` context.
    When accessed on a Primitive instance, returns a bound wrapper that
    enters ``instance.unmasked()`` before invoking the underlying method
    and restores the prior mask stack afterward.
    """

    def __init__(self, method):
        """Store the wrapped method."""
        self.method = method
        self.name = method.__name__
        self.__doc__ = method.__doc__

    def __get__(self, instance, owner):
        if instance is None:
            return self
        method = self.method

        @functools.wraps(method)
        def wrapper(*args, **kwargs):
            """Run the method inside the instance's ``unmasked`` context."""
            with instance.unmasked():
                return method(instance, *args, **kwargs)

        return wrapper


def unbatched_method(method):
    """Decorator running a Primitive method inside an ``unbatched`` context."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self.unbatched():
            return method(self, *args, **kwargs)

    return wrapper


@dataclass
class ParamDef:
    """Declaration of a single primitive parameter.

    Attributes:
        per_splat (bool): Whether the parameter has a per-primitive first dimension.
        trainable (bool): Registered as ``nn.Parameter`` if True, buffer otherwise.
        channels (Optional[tuple[int]]): Trailing shape per primitive; None lets
            the initializer decide.
        lr_mod (float): Per-parameter learning-rate modifier.
        scalable (bool): Whether ``Splat.scale`` multiplies this parameter by
            sqrt(factor).
    """

    per_splat: bool
    trainable: bool
    channels: tuple[int] | None = None
    lr_mod: float = 1.0
    scalable: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize the ParamDef fields.

        Returns:
            out: Dict of all ParamDef fields.
        """
        return {
            "per_splat": self.per_splat,
            "trainable": self.trainable,
            "channels": self.channels,
            "lr_mod": self.lr_mod,
            "scalable": self.scalable,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParamDef:
        """Build a ParamDef from serialized metadata, accepting legacy keys.

        Old checkpoints wrote ``"batched"`` for the per-splat flag; map it to
        ``per_splat`` so existing state dicts remain loadable.
        """
        d = dict(data)
        if "per_splat" not in d and "batched" in d:
            d["per_splat"] = d.pop("batched")
        return cls(**d)


class Primitive(nn.Module, ABC):
    """Interface for splat collections: leaf primitives and containers.

    Defines the common contract used by rendering and training: mask
    contexts, sampling into ``SampleOutput``, patch culling, refinement,
    optimizer parameter groups, and regularization. Subclasses supply the
    concrete behavior for their flat parameters or child primitives.

    Notes:
        - ``check_filter``/``check_split`` are mask-independent: they always
          evaluate on the full parameter set.
    """

    def __init__(self):
        super().__init__()
        self._filter_rules: list[FilterRule] = []
        self._split_rules: list[SplitRule] = []
        self._sample_processors: list[SampleProcessor] = []
        self._regularizers: dict[str, tuple[Regularizer, float]] = {}
        self._param_defs: dict[str, ParamDef] = {}
        self.register_buffer("_aspect_ratio", torch.tensor(1.0))

    @property
    def device(self) -> torch.device:
        """Device of the first registered parameter or buffer."""
        for p in self.parameters():
            return p.device
        for b in self.buffers():
            return b.device
        raise RuntimeError("Module has no parameters or buffers")

    @property
    def dtype(self) -> torch.dtype:
        """dtype of the first registered parameter or buffer."""
        for p in self.parameters():
            return p.dtype
        for b in self.buffers():
            return b.dtype
        raise RuntimeError("Module has no parameters or buffers")

    @abstractmethod
    @contextmanager
    def masked(
        self,
        mask: Mask,
        *,
        indices: PackedIndices | None = None,
        valid: ValidMask | None = None,
    ):
        """Context manager for implicit masking of splat parameters.

        Args:
            mask: Boolean keep-mask over raw primitive indices, 1D or 2D.
            indices: Precomputed packed indices for an outer context;
                ignored in nested contexts.
            valid: Validity mask matching ``indices``.

        Yields:
            None.
        """

    @abstractmethod
    @contextmanager
    def masked_batched(
        self,
        indices: Integer[Tensor, "B W"],
        valid: Bool[Tensor, "B W"],
    ):
        """Mask with one padded primitive subset per batch row.

        Args:
            indices: Raw-parameter indices per row (B, W).
            valid: Boolean validity mask (B, W).

        Yields:
            None.
        """

    @abstractmethod
    @contextmanager
    def unmasked(self):
        """Temporarily disable masking.

        Yields:
            None.
        """

    @abstractmethod
    @contextmanager
    def unbatched(self):
        """Temporarily remove the leading sampling axis from per-splat values.

        Yields:
            None.
        """

    @property
    @abstractmethod
    def active(self) -> bool:
        """Whether an implicit mask context is active."""

    @abstractmethod
    @contextmanager
    def cache_properties(self):
        """Context manager enabling caching of derived properties.

        Yields:
            None.
        """

    @abstractmethod
    def clear_cache(self):
        """Manually clear cached derived properties."""

    @abstractmethod
    def __len__(self) -> int:
        """Number of primitives in this object."""

    @abstractmethod
    def forward(self, co: Float[Tensor, "B Nc 2"]) -> SampleOutput:
        """Sample values at a batch of coordinate sets.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            SampleOutput with a leading batch dimension.
        """

    @abstractmethod
    def sample_rgb(
        self, co: Float[Tensor, "B Nc 2"], **kwargs
    ) -> Float[Tensor, "B Nc Np 3"]:
        """Sample per-primitive RGB values in the internal square frame.

        Coordinates are not passed through ``_co_transform``; ``forward``
        applies that transform before sampling.

        Args:
            co: Coordinates in the internal square frame (B, Nc, 2).

        Returns:
            RGB values (B, Nc, Np, 3), ``Np`` the (masked) primitive total.
        """

    @abstractmethod
    def sample_weights(
        self, co: Float[Tensor, "B Nc 2"], **kwargs
    ) -> Float[Tensor, "B Nc Np"]:
        """Sample per-primitive weights in the internal square frame.

        Coordinates are not passed through ``_co_transform``; ``forward``
        applies that transform before sampling.

        Args:
            co: Coordinates in the internal square frame (B, Nc, 2).

        Returns:
            Weights (B, Nc, Np), ``Np`` the (masked) primitive total.
        """

    def _co_transform(self, co: Float[Tensor, "Nc 2"]) -> Float[Tensor, "Nc 2"]:
        """Transform sample coordinates to the internal square coordinate frame."""
        return co

    @torch.no_grad()
    def patch_mask(
        self,
        centers: Float[Tensor, "P 2"],
        patch_sizes: Integer[Tensor, P],
        H: Integer[Tensor, P],
        W: Integer[Tensor, P],
    ) -> Bool[Tensor, "P N"]:
        """Compute mask for valid patches at given centers.

        Args:
            centers: Patch center coordinates (P, 2).
            patch_sizes: Size of patches (P,).
            H: Image heights (P,).
            W: Image widths (P,).

        Returns:
            Bool tensor (P, N) indicating which primitives are valid for a given patch.
        """
        return self._raw_patch_mask(self._co_transform(centers), patch_sizes, H, W)

    @abstractmethod
    def _raw_patch_mask(
        self,
        centers: Float[Tensor, "P 2"],
        patch_sizes: Integer[Tensor, P],
        H: Integer[Tensor, P],
        W: Integer[Tensor, P],
    ) -> Bool[Tensor, "P N"]:
        """Compute the patch mask in the internal coordinate frame."""

    @abstractmethod
    def filter(self, mask: RefinementMask) -> Primitive:
        """Apply keep masks in-place and return self."""

    @abstractmethod
    def split(self, mask: RefinementMask) -> Primitive:
        """Apply split masks in-place and return self."""

    @abstractmethod
    def param_groups(self) -> list[dict[str, Any]]:
        """Build optimizer parameter groups with names."""

    @abstractmethod
    def scale(self, factor: float | Float[Tensor, ""]):
        """Scale splat extents by ``factor``."""

    @abstractmethod
    def adjust_to_canvas(self, H: int, W: int) -> Primitive:
        """Adjust splats to a target aspect ratio."""

    @abstractmethod
    def append(self, other: Primitive, weight: float = 0.0) -> Primitive:
        """Append another primitive in-place and return self."""

    @classmethod
    @abstractmethod
    def cat(cls, primitives: list[Primitive]) -> Primitive:
        """Concatenate primitives into a new instance of ``cls``."""

    @abstractmethod
    def update_parameters(self, updates: dict[str, Any]):
        """Replace parameters with new tensors."""

    @abstractmethod
    def add_split_rule(self, rule: SplitRule):
        """Register a split rule."""

    @abstractmethod
    def add_filter_rule(self, rule: FilterRule):
        """Register a filter rule."""

    @abstractmethod
    def add_sample_processor(self, processor: SampleProcessor):
        """Append a sample processor applied to ``SampleOutput`` in ``forward``."""

    @abstractmethod
    def add_regularizer(self, name: str, reg: Regularizer, weight: float = 0.1):
        """Attach a regularizer under ``name``."""

    @abstractmethod
    def compute_regularization(self) -> dict[str, Float[Tensor, ""]]:
        """Evaluate all attached regularizers."""

    @abstractmethod
    def check_filter(self) -> RefinementMask | None:
        """Evaluate filter rules and return a keep mask, or None."""

    @abstractmethod
    def check_split(self) -> RefinementMask | None:
        """Evaluate split rules and return a split mask, or None."""

    def copy(self) -> Primitive:
        """Create a copy of this primitive.

        Returns:
            New Splat instance with same state.
        """
        return copy.deepcopy(self)

    @nomask
    def load(self, path: str | Path):
        """Load a saved state_dict from ``path`` (non-strict)."""
        self.load_state_dict(torch.load(path, weights_only=False), strict=False)

    @nomask
    def state_dict(self, *args, **kwargs) -> dict[str, Any]:
        """Return state dict with class name, length and ParamDef metadata."""
        state = super().state_dict(*args, **kwargs)
        prefix = kwargs.get("prefix", args[1] if len(args) > 1 else "")
        state[prefix + "_class"] = self.__class__.__name__.lower()
        state[prefix + "_size"] = len(self)
        state[prefix + "_param_defs"] = {
            name: p.to_dict() for name, p in self._param_defs.items()
        }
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
        restored_pds: dict[str, dict] = {}
        for meta in ("_class", "_size", "_param_defs"):
            key = prefix + meta
            data = state_dict.pop(key, None)
            if meta == "_param_defs" and data is not None:
                restored_pds = data
        restored_pds = {
            name: ParamDef.from_dict(d)
            for name, d in restored_pds.items()
            if name in self._param_defs
        }

        # Resize per-splat parameters and buffers whose first dimension
        # differs from the checkpoint. Any other shape mismatch is treated
        # as an error.
        for name in self.__dict__.get("_per_splat_params", ()):
            param = self._parameters.get(name)
            if param is None:
                param = self._buffers.get(name)
            if param is None:
                continue

            key = prefix + name
            if key not in state_dict:
                continue

            ckpt = state_dict[key]

            # Shapes already match.
            if param.shape == ckpt.shape:
                continue

            # Rank must match.
            if param.ndim != ckpt.ndim:
                error_msgs.append(
                    f"size mismatch for {key}: copying a param with shape "
                    f"{tuple(ckpt.shape)} from checkpoint, "
                    f"the shape in current model is {tuple(param.shape)}."
                )
                continue

            # Only the first dimension may differ.
            if param.shape[1:] != ckpt.shape[1:]:
                error_msgs.append(
                    f"size mismatch for {key}: copying a param with shape "
                    f"{tuple(ckpt.shape)} from checkpoint, "
                    f"the shape in current model is {tuple(param.shape)}."
                )
                continue

            # Replace the parameter or buffer with one of the correct size.
            if name in self._parameters:
                self._parameters[name] = nn.Parameter(
                    torch.empty_like(ckpt),
                    requires_grad=param.requires_grad,
                )
            else:
                self._buffers[name] = torch.empty_like(ckpt)

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

        if "_per_splat_params" in self.__dict__:
            self.size = len(self)
        if restored_pds:
            self.update_paramdefs(restored_pds)


class Splat(Primitive):
    """Base class for trainable geometric primitives with flat per-splat parameters.

    A primitive is an ``nn.Module`` holding per-splat parameters (one row per
    splat instance, all sharing their first dimension) plus global (stable)
    parameters. Sampling at coordinates ``(B, Nc, 2)`` produces per-primitive
    values via ``_sample_rgb``/``_sample_weights``; ``forward`` wraps them into
    a ``SampleOutput`` with a leading sampling-batch axis ``B`` and applies any
    sample processors.

    Per-splat parameter access is mask-aware and always carries a leading
    sampling axis: ``(1, N, ...)`` outside a mask, ``(1, W, ...)`` under a 1D
    ``masked`` context, and ``(B, W, ...)`` under ``masked_batched``.
    ``len(self)`` reads the (possibly masked) primitive count. All raw
    ``__dict__``/``__getattr__``/descriptor handling lives on this class;
    external callers use ``parameter(name, *, raw=...)``,
    ``per_splat_parameters``, ``stable_parameters``, ``is_per_splat`` and
    ``unbatched_attr``.

    Attributes:
        size (int): Number of splat instances (full, unmasked length).
        _aspect_ratio (Buffer): Scalar canvas aspect ratio (H/W); coordinates
            and centroids are adjusted to it.

    Construction:
        Concrete subclasses declare ``default_params`` (name -> ParamDef)
        and optionally ``default_initializer``/``default_splitter``; the
        base ``__init__`` registers and initializes each parameter.
        ``Splat.cat`` and ``append`` combine primitives.

    Notes:
        - Derived per-splat attributes are declared with
          ``@primitive_property(per_splat=..., cached=...)``; methods that
          must read unmasked leaf parameters use ``@nomask``.
        - Refinement rules, regularizers and sample processors attach via
          ``add_filter_rule``/``add_split_rule``/``add_regularizer``/
          ``add_sample_processor``.
        - ``check_filter``/``check_split`` are mask-independent: they always
          evaluate on the full parameter set (see their docstrings).
    """

    def __init__(
        self,
        size: int = 1,
        initializer: Initializer | None = None,
        splitter: Splitter | None = None,
        param_defs: dict[str, ParamDef] | None = None,
        filter_rules: list[FilterRule] | None = None,
        split_rules: list[SplitRule] | None = None,
        sample_processors: list[SampleProcessor] | None = None,
        regularizers: dict[str, tuple[Regularizer, float]] | None = None,
    ):
        """
        Args:
            size: Number of splat instances (rows of every per-splat parameter).
            initializer: Initializer overriding ``default_initializer``.
            splitter: Splitter overriding ``default_splitter``.
            param_defs: ParamDef overrides merged over ``default_params``.
            filter_rules: Filter rules attached at construction.
            split_rules: Split rules attached at construction.
            sample_processors: Sample processors attached at construction.
            regularizers: Name -> (regularizer, weight) attached at construction.

        Raises:
            ValueError: If ``size`` < 1.
        """
        super().__init__()
        if size < 1:
            raise ValueError("Size cannot be null or negative.")
        self.size = size
        self._per_splat_params: set[str] = set()
        self._stable_params: set[str] = set()
        self._scalable_params: set[str] = set()
        self._mask_stack = MaskStack()
        self._property_cache: dict[str, Any] = {}
        self._cache_active: bool = False
        self._lr_modifiers = {}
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
        self._register_initializer(initializer)
        self._register_params(param_defs)
        self._register_splitter(splitter)

    @property
    def default_params(self) -> dict[str, ParamDef]:
        """ParamDefs every concrete primitive must declare.

        Raises:
            NotImplementedError: Always; subclasses must provide.
        """
        raise NotImplementedError()

    @property
    def default_initializer(self) -> Initializer:
        """Initializer for this primitive; defaults to ``Initializer()``."""
        return Initializer()

    @property
    def default_splitter(self) -> Splitter:
        """Splitter for this primitive; defaults to ``Splitter()``."""
        return Splitter()

    def _register_initializer(self, override: Initializer | None = None):
        self._initializer = self.default_initializer if override is None else override

    def _register_splitter(self, override: Splitter | None = None):
        self._splitter = self.default_splitter if override is None else override

    def _register_params(self, overrides: dict[str, ParamDef] | None = None):
        params = (
            self.default_params
            if overrides is None
            else {**self.default_params, **overrides}
        )
        values = self._initializer(self.size, params)
        for name, p_def in params.items():
            self.add_parameter(
                name,
                values[name],
                per_splat=p_def.per_splat,
                trainable=p_def.trainable,
                lr_modifier=p_def.lr_mod,
            )
            if p_def.scalable:
                self._scalable_params.add(name)
        self._param_defs = params

    @contextmanager
    def masked(
        self,
        mask: Mask,
        *,
        indices: PackedIndices | None = None,
        valid: ValidMask | None = None,
    ):
        """Context manager for implicit masking of per-splat parameters.

        When active, accessing per-splat parameters returns gathered versions
        with a leading sampling axis: ``(1, W, ...)`` for a 1D frame, or
        ``(B, W, ...)`` for a batched frame.
        Supports stacked contexts: a 1D inner mask broadcasts over ``B``,
        and a batched inner mask must share the same ``B``. Gathered tensors
        are cached for the context, so parameters must not be mutated in
        place; use ``@nomask`` methods instead.

        Args:
            mask: Boolean keep-mask over raw primitive indices, 1D or 2D.
            indices: Precomputed packed indices for an outer context;
                ignored in nested contexts.
            valid: Validity mask matching ``indices``.

        Yields:
            None.
        """
        with self._mask_stack.push(mask, indices=indices, valid=valid):
            yield

    @contextmanager
    def masked_batched(
        self,
        indices: Integer[Tensor, "B W"],
        valid: Bool[Tensor, "B W"],
    ):
        """Mask with one padded primitive subset per batch row.

        Args:
            indices: Raw-parameter indices per row (B, W); padded lanes
                are ignored via ``valid``.
            valid: Boolean mask over the primitive axis (B, W).

        Yields:
            None.
        """
        mask = MaskStack.mask_from_indices(indices, valid, self.size)
        with self._mask_stack.push(mask, indices=indices, valid=valid):
            yield

    @contextmanager
    def unmasked(self):
        """Temporarily disables masking."""
        with self._mask_stack.unmasked():
            yield

    @contextmanager
    def unbatched(self):
        """Temporarily remove the leading sampling axis from per-splat values.

        Cached ``primitive_property`` values are cleared on entry and exit so
        ranks computed inside the context cannot leak outside it.
        """
        self._property_cache.clear()
        with self._mask_stack.unbatched():
            try:
                yield
            finally:
                self._property_cache.clear()

    @property
    def active(self) -> bool:
        """Whether an implicit mask context is active on this primitive."""
        return self._mask_stack.active

    @contextmanager
    def cache_properties(self):
        """Context manager enabling caching of ``primitive_property`` values.

        While active, ``primitive_property(..., cached=True)`` properties
        compute once and return cached values on subsequent accesses. The
        cache is cleared on exit. Supports nesting (outermost exit clears).

        Yields:
            None.
        """
        old_active = self._cache_active
        self._cache_active = True
        try:
            yield
        finally:
            self._cache_active = old_active
            self._property_cache.clear()

    def clear_cache(self):
        """Manually clear the property cache."""
        self._property_cache.clear()

    def add_split_rule(self, rule: SplitRule):
        """Register a split rule with this primitive.

        Args:
            rule: Split rule to apply on ``check_split``.
        """
        self._split_rules.append(rule)
        rule.register(self)

    def add_filter_rule(self, rule: FilterRule):
        """Register a filter rule with this primitive.

        Args:
            rule: Filter rule to apply on ``check_filter``.
        """
        self._filter_rules.append(rule)
        rule.register(self)

    def add_sample_processor(self, processor: SampleProcessor):
        """Append a sample processor applied to the ``SampleOutput`` in ``forward``."""
        self._sample_processors.append(processor)

    def add_regularizer(self, name: str, reg: Regularizer, weight: float = 0.1):
        """Attach a regularizer to this primitive.

        Args:
            name: Regularizer key (used as key in ``compute_regularization``).
            reg: Regularizer evaluated over this primitive.
            weight: Loss weight multiplied onto the regularizer term.
        """
        self._regularizers[name] = (reg, weight)

    def compute_regularization(self) -> dict[str, Float[Tensor, ""]]:
        """Evaluate all attached regularizers.

        Returns:
            out: Scalar term per regularizer name, already weighted.
        """
        regs = {}
        for name, (regularizer, weight) in self._regularizers.items():
            regs[name] = weight * regularizer(self)
        return regs

    @nomask
    @unbatched_method
    @torch.no_grad()
    def check_filter(self) -> RefinementMask | None:
        """Run all filter rules and combine their keep masks.

        Mask-independent: rules always evaluate on the full, unmasked
        parameter set, so the returned mask is sized to the full primitive
        and can be applied to ``filter`` and ``OptimizerWrapper.filter``.

        Returns:
            out: Combined keep mask as a ``LeafMask``. None if nothing to cull.
        """
        if len(self._filter_rules) == 0:
            return None
        combined_filter = torch.ones(len(self), dtype=torch.bool, device=self.device)
        for rule in self._filter_rules:
            mask = rule(self)
            if mask is not None:
                combined_filter &= mask
        if (~combined_filter).any():
            _logger.info(
                f"Combined filter: {(~combined_filter).sum().item()} marked for filtering."
            )
            return LeafMask(combined_filter)
        return None

    @nomask
    @unbatched_method
    @torch.no_grad()
    def check_split(self) -> RefinementMask | None:
        """Run all split rules and combine their split masks.

        Mask-independent, like ``check_filter``: the returned mask is sized
        to the full primitive so it can be applied to ``split`` and
        ``OptimizerWrapper.split``.

        Returns:
            out: Combined split mask as a ``LeafMask``. None if nothing to split.
        """
        if len(self._split_rules) == 0:
            return None
        combined_split = torch.zeros(len(self), dtype=torch.bool, device=self.device)
        for rule in self._split_rules:
            split = rule(self)
            if split is not None:
                combined_split |= split
        if combined_split.any():
            _logger.info(
                f"Combined split: {combined_split.sum().item()} marked for splitting."
            )
            return LeafMask(combined_split)
        return None

    @torch.no_grad()
    def scale(self, factor: float | Float[Tensor, ""]):
        """Scale all scalable parameters by sqrt(factor).

        Args:
            factor: Scaling factor. Scalable params are multiplied by sqrt(factor).

        Notes:
            - Modifies parameters in-place.
            - Scalable params are those marked in their ParamDef.
        """
        s = math.sqrt(factor)
        for name in self._scalable_params:
            self.parameter(name, raw=True).mul_(s)

    @nomask
    @torch.no_grad()
    def adjust_to_canvas(self, H: int, W: int) -> Primitive:
        """Adjust centroids and scalable parameters to a target aspect ratio.

        Stores H/W as ``_aspect_ratio``; on a ratio change, squeezes
        centroids along the shorter axis and rescales scalable parameters.

        Args:
            H: Target canvas height.
            W: Target canvas width.

        Returns:
            out: Self, adjusted in-place.
        """
        target_ar = torch.tensor(H / W, device=self._aspect_ratio.device)
        current_ar = self._aspect_ratio.item()
        if target_ar.item() == current_ar:
            return self
        correction = (target_ar / self._aspect_ratio).item()
        if hasattr(self, "centroids"):
            dim = 1 if correction > 1.0 else 0
            factor = min(correction, 1 / correction)
            self.centroids[:, dim] = (self.centroids[:, dim] - 0.5) * factor + 0.5
        self.scale(correction)
        self._aspect_ratio.copy_(target_ar)
        return self

    def _co_transform(self, co: Float[Tensor, "Nc 2"]) -> Float[Tensor, "Nc 2"]:
        """Map coordinates to the square coordinate frame using ``_aspect_ratio``."""
        ar = self._aspect_ratio.item()
        if ar == 1.0:
            return co
        dim = 1 if ar > 1.0 else 0
        factor = min(ar, 1 / ar)
        co = co.clone()
        co[..., dim] = (co[..., dim] - 0.5) * factor + 0.5
        return co

    @primitive_property(per_splat=True, cached=True)
    def adjusted_coords(self) -> Float[Tensor, "B N 2"]:
        """Centroids transformed to the square coordinate frame (inverse of the aspect adjustment)."""
        ar = self._aspect_ratio.item()
        if ar == 1.0 or not hasattr(self, "centroids"):
            return self.centroids
        dim = 1 if ar > 1.0 else 0
        factor = min(ar, 1 / ar)
        coords = self.centroids.clone()
        coords[..., dim] = (coords[..., dim] - 0.5) / factor + 0.5
        return coords

    @torch.no_grad()
    def update_paramdefs(self, overrides: dict[str, ParamDef]):
        """Update ParamDefs after initialization.

        Args:
            overrides: Dict mapping parameter names to new ParamDef values.

        Raises:
            KeyError: If a parameter name is unknown.
            ValueError: If per-splat status would change.

        Notes:
            - ``per_splat`` cannot be changed.
            - ``trainable`` can be changed (transfers between
              ``nn.Parameter`` and buffer).
            - ``channels`` changes are accepted but do not reshape the
              stored tensor.
        """
        for name, new_def in overrides.items():
            if name not in self._param_defs:
                raise KeyError(f"Unknown parameter: {name}")
            old_def = self._param_defs[name]
            if new_def.per_splat != old_def.per_splat:
                raise ValueError(f"Cannot change per-splat status of parameter {name!r}.")
            raw = self._parameters.get(name)
            if raw is None:
                raw = self._buffers.get(name)
            if new_def.trainable != old_def.trainable:
                if new_def.trainable:
                    self._buffers.pop(name, None)
                    self.register_parameter(name, nn.Parameter(raw))
                else:
                    self._parameters.pop(name, None)
                    self.register_buffer(name, raw.detach().requires_grad_(False))
            if new_def.trainable:
                self._lr_modifiers[name] = new_def.lr_mod
            else:
                self._lr_modifiers.pop(name, None)
            if new_def.scalable and name not in self._scalable_params:
                self._scalable_params.add(name)
            elif not new_def.scalable and name in self._scalable_params:
                self._scalable_params.discard(name)
            self._param_defs[name] = new_def

    def _raw_param(self, name: str) -> Tensor:
        """Fetch the unmasked registered parameter or buffer ``name``.

        Bypasses :meth:`__getattr__` so internal consumers (optimizer param
        groups, filter/split, gradients) receive leaf ``nn.Parameter`` /
        buffer tensors rather than mask-gathered views.

        Args:
            name: Name of a registered parameter or buffer.

        Returns:
            The raw registered tensor.

        Raises:
            AttributeError: If ``name`` is not registered.
        """
        params = self._parameters
        buffers = self._buffers
        if name in params:
            return params[name]
        if name in buffers:
            return buffers[name]
        raise AttributeError(
            f"{type(self).__name__!s} has no parameter or buffer {name!r}"
        )

    def _per_splat_param(self, name: str) -> Any:
        """Fetch a per-splat parameter, applying the active mask if any.

        Delegates gathering/caching to ``_mask_stack``. Used by both
        ``__getattr__`` and ``__len__`` so length and access agree.

        Args:
            name: Name of a registered per-splat parameter.

        Returns:
            The (possibly masked) parameter tensor.

        Raises:
            AttributeError: If ``name`` is not a registered per-splat
                parameter.
        """
        return self._mask_stack.gather(name, self._raw_param(name))

    def _dict_get(self, key: str, default: Any = None) -> Any:
        """Alias for ``self.__dict__.get`` for raw instance-state lookups.

        Centralises the check used by ``__getattr__`` and ``__len__``;
        ``__dict__`` is a normal descriptor on the class, so this does not
        recurse through ``__getattr__``.
        """
        return self.__dict__.get(key, default)

    def parameter(self, name: str, *, raw: bool = False) -> Any:
        """Fetch a parameter by name, with or without the sampling batch axis.

        Args:
            name: Name of a registered parameter, buffer, or attribute.
            raw: If True, return the unmasked leaf ``nn.Parameter`` / buffer
                ``(N, ...)``, bypassing ``__getattr__`` and the mask stack.
                If False, return what ``getattr(self, name)`` returns:
                mask-gathered ``(B, W, ...)`` for per-splat parameters.

        Raises:
            AttributeError: If ``name`` does not exist.
        """
        if raw:
            return self._raw_param(name)
        if name in self._dict_get("_per_splat_params", ()):
            return self._per_splat_param(name)
        return getattr(self, name)

    def is_per_splat(self, name: str) -> bool:
        """Whether ``name`` denotes a per-splat parameter or property."""
        if name in self._dict_get("_per_splat_params", ()):
            return True
        return bool(getattr(getattr(type(self), name, None), "per_splat", False))

    @staticmethod
    def _strip_sampling_axis(value: Any) -> Any:
        """Strip a leading ``B = 1`` sampling axis from a (possibly nested) value."""
        if isinstance(value, Tensor) and value.ndim > 0 and value.shape[0] == 1:
            return value[0]
        if isinstance(value, (tuple, list)):
            return type(value)(Splat._strip_sampling_axis(x) for x in value)
        return value

    def unbatched_attr(self, name: str) -> Any:
        """Fetch ``name`` with the leading sampling axis stripped if per-splat.

        Exposes the 1D per-splat view used by splitters without letting any
        external class inspect ``__dict__``, ``__getattr__`` or descriptors.
        """
        value = getattr(self, name)
        if not self.is_per_splat(name):
            return value
        return self._strip_sampling_axis(value)

    def __getattr__(self, name: str) -> Any:
        """Resolve per-splat parameters through the active mask stack.

        Registered parameters and buffers live in ``_parameters`` /
        ``_buffers``, not ``__dict__``, so normal attribute lookup falls
        through here for them; ``nn.Module.__getattr__`` resolves anything
        else.
        """
        if name in self._dict_get("_per_splat_params", ()):
            return self._per_splat_param(name)
        return super().__getattr__(name)

    def add_parameter(
        self,
        name: str,
        param: Shaped[Tensor, ""],
        per_splat: bool = True,
        trainable: bool = True,
        lr_modifier: float = 1.0,
    ):
        """Register a parameter or buffer on the primitive.

        Args:
            name: Parameter name.
            param: Tensor to register.
            per_splat: Whether the parameter has a per-primitive first dimension.
            trainable: Register as ``nn.Parameter`` if True, buffer otherwise.
            lr_modifier: Per-parameter learning-rate modifier.

        Raises:
            KeyError: If ``name`` is already registered.
            Exception: If a per-splat parameter's first dim mismatches ``self.size``.
        """
        if name in self._per_splat_params | self._stable_params:
            raise KeyError(
                f"Cannot register different parameters with same name: {name}."
            )
        if per_splat:
            if len(self._per_splat_params) == 0:
                self.size = param.shape[0]
            elif self.size != param.shape[0]:
                raise Exception(
                    f"Registered per-splat parameters must all have the same shape in dim 0: {self.size}."
                )
            self._per_splat_params.add(name)
        else:
            self._stable_params.add(name)
        if trainable:
            self._lr_modifiers[name] = lr_modifier
            self.register_parameter(name, nn.Parameter(param))
        else:
            self.register_buffer(name, param)

    def update_parameters(self, updates: dict[str, Tensor]):
        """Update parameters with new tensors.

        Replaces parameters with new tensors. After update, validates that
        all per-splat parameters have the same size in their first dimension.

        Args:
            updates: Dict mapping parameter names to new tensors.

        Raises:
            KeyError: If a parameter name is not found.
            ValueError: If per-splat parameters have inconsistent first-dimension sizes.
        """
        for name, tensor in updates.items():
            if name not in self._per_splat_params and name not in self._stable_params:
                raise KeyError(f"Unknown parameter: {name}")
            if name in self._parameters:
                self.__setattr__(name, nn.Parameter(tensor))
            else:
                self.__setattr__(name, tensor)

        self._validate_per_splat_sizes()
        if self._per_splat_params:
            self.size = self._raw_param(next(iter(self._per_splat_params))).shape[0]

    @nomask
    @torch.no_grad()
    def update_params(self, initializer: Initializer | None = None):
        """Re-initialize parameter values using one initializer.

        Args:
            initializer: Initializer to use; defaults to ``self._initializer``.
        """
        init = self._initializer if initializer is None else initializer
        values = init(self.size, self._param_defs)
        for name, value in values.items():
            raw = self._parameters.get(name)
            if raw is None:
                raw = self._buffers.get(name)
            raw.copy_(value)

    def __len__(self) -> int:
        """Number of primitives in this object.

        Under an active ``masked`` context, returns the masked length so
        callers that mix ``len(self)`` with per-splat parameter accesses see
        consistent shapes.
        """
        per_splat = self._dict_get("_per_splat_params", set())
        if len(per_splat) == 0:
            return 0
        count = self._mask_stack.primitive_count
        if count is not None:
            return count
        name = next(iter(per_splat))
        return self._raw_param(name).shape[0]

    @nomask
    def _validate_per_splat_sizes(self):
        """Ensure all per-splat parameters have the same first-dimension size."""
        sizes = set()
        for name in self._per_splat_params:
            param = self.parameter(name, raw=True)
            sizes.add(param.shape[0])
        if len(sizes) > 1:
            raise ValueError(
                f"Per-splat parameters have inconsistent sizes: {sizes}. "
                f"All per-splat parameters must have the same size in dim 0."
            )

    def __getitem__(self, key: Bool[Tensor, N]) -> Splat:
        """Index retrieval returning new object.

        Creates a new primitive containing only elements matching key.
        Does not modify original.

        Args:
            key: Boolean mask or integer indices to select.

        Returns:
            New Primitive with selected elements.

        Notes:
            - Only applies to per-splat parameters (shape[0] == len(self)).
            - Global (stable) parameters are copied as-is.
        """
        new = self.copy()

        old_state = self.state_dict()
        new_state = {}

        for name, value in old_state.items():
            if name in self._per_splat_params:
                new_state[name] = value[key].clone()
            elif isinstance(value, Tensor):
                new_state[name] = value.clone()
            else:
                new_state[name] = copy.deepcopy(value)

        new.load_state_dict(new_state)
        return new

    @torch.no_grad()
    def _raw_patch_mask(
        self,
        centers: Float[Tensor, "P 2"],
        patch_sizes: Integer[Tensor, P],
        H: Integer[Tensor, P],
        W: Integer[Tensor, P],
    ) -> Bool[Tensor, "P N"]:
        raise NotImplementedError()

    @nomask
    @torch.no_grad()
    def filter(self, mask: RefinementMask) -> Splat:
        """In-place index selection of per-splat elements.

        Filters primitive parameters to keep only elements matching ``mask``.
        Modifies the primitive in-place.

        Args:
            mask: Leaf refinement mask sized against the full, unmasked
                parameter set — never an active mask context. A raw bool
                tensor is accepted. ``check_filter`` provides such masks so
                the same mask can also be applied to the optimizer state.

        Notes:
            - Only applies to per-splat parameters (shape[0] == len(self)).
            - Used by refinement rules to cull primitives.
        """
        mask = RefinementMask.coerce(mask)
        if mask is None:
            return self
        idx = mask.as_leaf()
        updates = dict()
        for name, param in self.per_splat_parameters():
            updates[name] = param[idx]
        self.update_parameters(updates)
        return self

    @nomask
    @torch.no_grad()
    def split(self, mask: RefinementMask) -> Splat:
        """Split instances at given indices."""
        mask = RefinementMask.coerce(mask)
        if mask is None:
            return self
        idx = mask.as_leaf()
        updates = self._splitter(self, idx, dict(self.per_splat_parameters()))
        self.update_parameters(updates)
        return self

    @with_sampling_batch
    def sample_rgb(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np 3"]:
        """Sample per-primitive RGB values in a broadcasted parameter context.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            out: RGB values (B, Nc, Np, 3), ``Np`` the (masked) primitive count.
        """
        return self._sample_rgb(co, **kwargs)

    def _sample_rgb(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np 3"]:
        """Implement per-primitive RGB sampling with broadcasted parameters.

        Raises:
            NotImplementedError: Subclasses must implement.
        """
        raise NotImplementedError()

    @with_sampling_batch
    def sample_weights(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np"]:
        """Sample per-primitive weights in a broadcasted parameter context.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            out: Weights (B, Nc, Np), ``Np`` the (masked) primitive count.
        """
        return self._sample_weights(co, **kwargs)

    def _sample_weights(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np"]:
        """Implement per-primitive weight sampling with broadcasted parameters.

        Raises:
            NotImplementedError: Subclasses must implement.
        """
        raise NotImplementedError()

    def forward(self, co: Float[Tensor, "B Nc 2"]) -> SampleOutput:
        """Sample primitive values at batch of coordinate sets.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            SampleOutput with a leading batch dimension.

        Notes:
            - Returns zeros if len(self) == 0.
            - Uses masked per-splat parameters if context is active.
        """
        B, Nc, _ = co.shape
        if len(self) == 0:
            sample = SampleOutput(
                rgb=torch.zeros((B, Nc, 1, 3), device=self.device, dtype=co.dtype),
                weights=torch.zeros((B, Nc, 1), device=self.device, dtype=co.dtype),
                co=co,
            )
        else:
            co_t = self._co_transform(co)
            with self.cache_properties():
                rgb = self._sample_rgb(co_t)
                weights = self._sample_weights(co_t)
            valid = self._mask_stack.valid
            if valid is not None:
                # Padded primitive lanes share raw indices; zero their weights
                # so gather backward does not accumulate their gradients.
                scale = valid[:, None, :] if valid.ndim == 2 else valid[None, None, :]
                weights = weights * scale
            sample = SampleOutput(rgb=rgb, weights=weights, co=co)
        for proc in self._sample_processors:
            sample = proc(sample, self)
        return sample

    @nomask
    @torch.no_grad()
    def append(self, other: Splat, weight: float = 0.0) -> Splat:
        """Concatenate another primitive in-place.

        Appends per-splat parameters from other to self and blends stable
        parameters by ``weight``.

        Args:
            other: Primitive to concatenate.
            weight: importance to other's global params. 0 = keep original, 1 = use new.

        Notes:
            - Only concatenates per-splat parameters (shape[0] == len(self)).
            - Modifies self in-place.
        """
        updates = {}
        other_per = dict(other.per_splat_parameters())
        for name, param in self.per_splat_parameters():
            updates[name] = torch.cat([param, other_per[name]], dim=0)
        other_stable = dict(other.stable_parameters())
        for name, param in self.stable_parameters():
            updates[name] = weight * other_stable[name] + (1 - weight) * param
        self.update_parameters(updates)
        return self

    @classmethod
    def cat(cls, primitives: list[Splat]) -> Splat:
        """Concatenate primitives into a new instance using the first as template.

        Args:
            primitives: Primitives to append in order.

        Returns:
            out: New primitive with all per-splat parameters concatenated.
        """
        if not primitives:
            return cls()
        prim = primitives[0].copy()
        for p in primitives[1:]:
            prim.append(p)
        return prim

    @nomask
    def param_groups(self) -> list[dict[str, nn.Parameter]]:
        """Build optimizer param groups for all trainable parameters.

        Returns:
            out: One group per trainable parameter, carrying its
            ``lr_modifier`` and name.
        """
        groups = []
        params_dict = {
            **dict(self.per_splat_parameters()),
            **dict(self.stable_parameters()),
        }
        for name, param in params_dict.items():
            if isinstance(param, nn.Parameter):
                groups.append(
                    {
                        "params": param,
                        "lr_modifier": self._lr_modifiers.get(name, 1.0),
                        "name": name,
                        "path": (name,),
                        "per_splat": name in self._per_splat_params,
                    }
                )
        return groups

    def per_splat_parameters(self, *, raw: bool = True) -> ItemsView[str, Tensor]:
        """Get per-splat parameters.

        Args:
            raw: If True (default), return unmasked leaf parameters/buffers
                ``(N, ...)`` for optimizer/filter/split. If False, return
                the mask-gathered views ``(B, W, ...)``.

        Returns:
            ItemsView of (name, param) for per-splat parameters.
        """
        return {
            name: self.parameter(name, raw=raw) for name in self._per_splat_params
        }.items()

    def stable_parameters(self, *, raw: bool = True) -> ItemsView[str, Tensor]:
        """Get global (stable) parameters.

        Args:
            raw: Kept for symmetry with :meth:`per_splat_parameters`;
                stable parameters are never mask-gathered.

        Returns:
            ItemsView of (name, param) for stable parameters.
        """
        return {
            name: self.parameter(name, raw=raw) for name in self._stable_params
        }.items()

    def named_grads(self) -> ItemsView[str, Float[Tensor, ...]]:
        """Get named gradients.

        Returns:
            ItemsView of (name, grad) for parameters with gradients.
        """
        grad = {
            name: param.grad
            for name, param in self.named_parameters()
            if param.grad is not None
        }
        return grad.items()

    def per_splat_grads(self) -> ItemsView[str, Float[Tensor, ...]]:
        """Get gradients of per-splat parameters.

        Returns:
            ItemsView of (name, grad) for per-splat parameters with gradients.

        Notes:
            - Only returns gradients for per-splat parameters.
            - Uses masked gradients if context is active.
            - Used by refinement rules.
        """
        grads = {}
        for name in self._per_splat_params:
            param = self.parameter(name, raw=True)
            if param.grad is not None:
                grad = param.grad
                idx = self._mask_stack.indices
                if idx is not None:
                    grad = grad.index_select(0, idx.reshape(-1))
                grads[name] = grad
        return grads.items()

    def stable_grads(self) -> ItemsView[str, Float[Tensor, ...]]:
        """Get gradients of stable parameters.

        Returns:
            ItemsView of (name, grad) for stable parameters with gradients.

        Notes:
            Only returns gradients for stable parameters.
            Used by refinement rules.
        """
        grads = {
            name: param.grad
            for name, param in self.stable_parameters()
            if param.grad is not None
        }
        return grads.items()
