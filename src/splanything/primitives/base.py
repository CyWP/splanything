"""Base ``Primitive`` class: parameter registration, mask-aware access, sampling, and refinement plumbing."""

from __future__ import annotations

import copy
import functools
import logging
import math
from collections.abc import ItemsView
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
from .splitters.base import Splitter

if TYPE_CHECKING:
    from ..training.refinement.base import FilterRule, SplitRule
    from ..training.regularizers.base import Regularizer

_logger = logging.getLogger(__name__)


class cached_property:
    """Descriptor for context-aware cached properties.

    Behaves like a normal @property outside a cache_properties() context
    (recomputed on every access). Inside an active cache_properties()
    context on the owning Primitive instance, the value is computed once
    and returned from _property_cache on subsequent accesses.

    Uses object.__getattribute__ internally to avoid recursion with
    Primitive.__getattribute__.
    """

    def __init__(self, func):
        """Store the decorated function."""
        self.func = func
        self.name = func.__name__
        self.__doc__ = func.__doc__

    def __get__(self, instance, owner):
        if instance is None:
            return self
        inst_dict = object.__getattribute__(instance, "__dict__")
        cache = inst_dict.get("_property_cache")
        active = inst_dict.get("_cache_active", False)
        if active and cache is not None and self.name in cache:
            return cache[self.name]
        value = self.func(instance)
        if active and cache is not None:
            cache[self.name] = value
        return value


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


@dataclass
class ParamDef:
    """Declaration of a single primitive parameter.

    Attributes:
        batched (bool): Whether the parameter has a per-primitive first dimension.
        trainable (bool): Registered as ``nn.Parameter`` if True, buffer otherwise.
        channels (Optional[Tuple[int]]): Trailing shape per primitive; None lets
            the initializer decide.
        lr_mod (float): Per-parameter learning-rate modifier.
        scalable (bool): Whether ``Primitive.scale`` multiplies this parameter by
            sqrt(factor).
    """

    batched: bool
    trainable: bool
    channels: Tuple[int] | None = None
    lr_mod: float = 1.0
    scalable: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize the ParamDef fields.

        Returns:
            out: Dict of all ParamDef fields.
        """
        return {
            "batched": self.batched,
            "trainable": self.trainable,
            "channels": self.channels,
            "lr_mod": self.lr_mod,
            "scalable": self.scalable,
        }


class Primitive(nn.Module):
    """Base class for trainable geometric primitives.

    A primitive is an ``nn.Module`` holding batched parameters (one row per
    splat instance, all sharing their first dimension) plus stable
    (non-batched) parameters. Sampling at coordinates (Nc, 2) produces
    per-primitive values via ``sample_rgb``/``sample_weights``; ``forward``
    wraps them into a ``SampleOutput`` and applies any sample processors.

    Batched parameter access is mask-aware: inside an active ``masked``
    context, batched parameters return the masked slice (True=keep) and
    ``len(self)`` reads the masked length.

    Attributes:
        size (int): Number of splat instances (full, unmasked length).
        _aspect_ratio (Buffer): Scalar canvas aspect ratio (H/W); coordinates
            and centroids are adjusted to it.

    Construction:
        Concrete subclasses declare ``default_params`` (name -> ParamDef)
        and optionally ``default_initializers``/``default_splitters``; the
        base ``__init__`` registers and initializes each parameter.
        ``Primitive.cat`` and ``append`` combine primitives.

    Notes:
        - Refinement rules, regularizers and sample processors attach via
          ``add_filter_rule``/``add_split_rule``/``add_regularizer``/
          ``add_sample_processor``.
        - ``check_filter``/``check_split`` are mask-independent: they always
          evaluate on the full parameter set (see their docstrings).
    """

    def __init__(
        self,
        size: int = 1,
        initializers: dict[str, Initializer] | Initializer | None = None,
        splitters: dict[str, Splitter] | Splitter | None = None,
        param_defs: dict[str, ParamDef] | None = None,
        filter_rules: list[FilterRule] | None = None,
        split_rules: list[SplitRule] | None = None,
        sample_processors: list[SampleProcessor] | None = None,
        regularizers: dict[str, Tuple[Regularizer, float]] | None = None,
    ):
        """
        Args:
            size: Number of splat instances (rows of every batched parameter).
            initializers: Per-parameter Initializer overrides; a single
                Initializer applies to every parameter.
            splitters: Per-parameter Splitter overrides; a single Splitter
                applies to every parameter.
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
        self._batched_params: set[str] = set()
        self._stable_params: set[str] = set()
        self._scalable_params: set[str] = set()
        self._context_masks: list[Bool[Tensor, N]] = []
        self._pending_mask_indices: Integer[Tensor, "Nidx"] | None = None
        self._context_indices: list[Integer[Tensor, "Nidx"]] = []
        self._context_sizes: list[int] = []
        self._gather_cache: list[dict[str, Tensor]] = []
        self._property_cache: dict[str, Any] = {}
        self._cache_active: bool = False
        self._split_rules = []
        self._filter_rules = []
        self._lr_modifiers = {}
        self._param_defs: dict[str, ParamDef] = {}
        self._sample_processors = []
        self._regularizers = {}
        self.register_buffer("_aspect_ratio", torch.tensor(1.0))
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
        self._register_initializers(initializers)
        self._register_params(self._initializers, param_defs)
        self._register_splitters(splitters)

    @property
    def default_params(self) -> dict[str, ParamDef]:
        """ParamDefs every concrete primitive must declare.

        Raises:
            NotImplementedError: Always; subclasses must provide.
        """
        raise NotImplementedError()

    @property
    def default_initializers(self) -> dict[str, Initializer] | Initializer:
        """Per-parameter initializer overrides; empty dict falls back to ``Initializer()``."""
        return {}

    @property
    def default_splitters(self) -> dict[str, Splitter] | Splitter:
        """Per-parameter splitter overrides; empty dict falls back to ``Splitter()``."""
        return {}

    def _register_initializers(
        self, overrides: dict[str, Initializer] | Initializer | None = None
    ):
        if isinstance(overrides, Initializer):
            self._initializers = {
                name: overrides for name in self.default_params.keys()
            }
            return
        o_i = {} if overrides is None else overrides
        if isinstance(self.default_initializers, Initializer):
            i = self.default_initializers
            inits = {name: i for name in self.default_params.keys()}
            self._initializers = {**inits, **o_i}
            return
        i = Initializer()
        inits = {name: i for name in self.default_params.keys()}
        self._initializers = {
            **inits,
            **self.default_initializers,
            **o_i,
        }

    def _register_splitters(
        self, overrides: dict[str, Splitter] | Splitter | None = None
    ):
        if isinstance(overrides, Splitter):
            self._splitters = {name: overrides for name in self._default_params.keys()}
            return
        o_s = {} if overrides is None else overrides
        if isinstance(self.default_splitters, Splitter):
            s = self.default_splitters
            splits = {name: s for name in self.default_params.keys()}
            self._splitters = {**splits, **o_s}
            return
        s = Splitter()
        splits = {name: s for name in self.default_params.keys()}
        self._splitters = {**splits, **self.default_splitters, **o_s}

    def _register_params(
        self,
        initializers: dict[str, Initializer],
        overrides: dict[str, ParamDef] | None = None,
    ):
        params = (
            self.default_params
            if overrides is None
            else {**self.default_params, **overrides}
        )
        for name, p_def in params.items():
            self.add_parameter(
                name,
                initializers[name](
                    name, self.size if p_def.batched else 0, p_def.channels
                ),
                batched=p_def.batched,
                trainable=p_def.trainable,
                lr_modifier=p_def.lr_mod,
            )
            if p_def.scalable:
                self._scalable_params.add(name)
        self._param_defs = params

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

    @contextmanager
    def masked(self, mask: Bool[Tensor, N]):
        """Context manager for implicit masking of batched parameters.

        When active, accessing batched parameters returns masked versions.
        Supports nested contexts. The gathered parameter tensors are cached
        for the duration of the context, so they must not be mutated in
        place; use ``update_parameters`` outside the context instead.

        Args:
            mask: Boolean tensor where True=keep, False=remove.

        Notes:
            The sampler may set ``_pending_mask_indices`` to avoid a
            device synchronisation; it is consumed here and ignored for
            nested contexts.

        Yields:
            None.
        """
        old_mask = self._context_masks[-1] if len(self._context_masks) > 0 else None
        if old_mask is None:
            composed = mask
        else:
            if mask.shape == old_mask.shape:
                composed = old_mask & mask
            elif mask.shape[0] == self._context_indices[-1].numel():
                m = old_mask.clone()
                m[old_mask] = m[old_mask] & mask
                composed = m
            else:
                raise ValueError(
                    "Mask incompatible within current nested mask context."
                )
        # One nonzero+gather index per context, shared by every batched
        # parameter access (boolean indexing would redo it each time).
        provided = self._pending_mask_indices
        self._pending_mask_indices = None
        idx = (
            torch.nonzero(composed, as_tuple=True)[0]
            if provided is None or old_mask is not None
            else provided
        )
        size = self._raw_batched_size()
        self._context_masks.append(composed)
        self._context_indices.append(idx)
        self._context_sizes.append(size)
        self._gather_cache.append({})
        try:
            yield
        finally:
            self._context_masks.pop()
            self._context_indices.pop()
            self._context_sizes.pop()
            self._gather_cache.pop()

    @contextmanager
    def unmasked(self):
        """Temporarily disables masking

        Yields:
            None.
        """
        old_masks = self._context_masks
        old_indices = self._context_indices
        old_sizes = self._context_sizes
        old_cache = self._gather_cache
        self._context_masks = []
        self._context_indices = []
        self._context_sizes = []
        self._gather_cache = []
        try:
            yield
        finally:
            self._context_masks = old_masks
            self._context_indices = old_indices
            self._context_sizes = old_sizes
            self._gather_cache = old_cache

    @contextmanager
    def cache_properties(self):
        """Context manager enabling cached_property caching.

        While active, @cached_property-decorated properties compute once
        and return cached values on subsequent accesses. The cache is
        cleared on exit. Supports nesting (outermost exit clears).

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
            self.__getattr__(name).mul_(s)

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
        ar = self._aspect_ratio.item()
        if ar == 1.0:
            return co
        dim = 1 if ar > 1.0 else 0
        factor = min(ar, 1 / ar)
        co = co.clone()
        co[..., dim] = (co[..., dim] - 0.5) * factor + 0.5
        return co

    @cached_property
    def adjusted_coords(self) -> Float[Tensor, "N 2"]:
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
            ValueError: If batched status would change.

        Notes:
            - ``batched`` cannot be changed.
            - ``trainable`` can be changed (transfers between
              ``nn.Parameter`` and buffer).
            - ``channels`` changes are accepted but do not reshape the
              stored tensor.
        """
        for name, new_def in overrides.items():
            if name not in self._param_defs:
                raise KeyError(f"Unknown parameter: {name}")
            old_def = self._param_defs[name]
            if new_def.batched != old_def.batched:
                raise ValueError(f"Cannot change batched status of parameter {name!r}.")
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

    def _raw_batched_size(self) -> int:
        """First-dimension length of registered batched parameters."""
        params = object.__getattribute__(self, "_parameters")
        buffers = object.__getattribute__(self, "_buffers")
        for name in self._batched_params:
            raw = params.get(name)
            if raw is None:
                raw = buffers.get(name)
            if raw is not None:
                return raw.shape[0]
        return 0

    def _batched_param(self, name: str) -> Any:
        """Fetch a batched parameter, applying the active mask if any.

        Looks up ``name`` in ``_parameters`` / ``_buffers`` (where nn.Module
        stores registered params/buffers) and returns the masked slice when
        a mask context is active, otherwise the raw tensor. The boolean
        mask is converted to an integer index once per context and the
        gathered parameters are cached there, so repeated accesses do not
        repeat the (synchronizing) boolean gather. Used by both
        ``__getattribute__`` and ``__len__`` so length and access agree.

        Args:
            name: Name of a registered batched parameter.

        Returns:
            The (possibly masked) parameter tensor.

        Raises:
            AttributeError: If ``name`` is not a registered batched
                parameter.
        """
        params = object.__getattribute__(self, "_parameters")
        buffers = object.__getattribute__(self, "_buffers")
        if name in params:
            p = params[name]
        elif name in buffers:
            p = buffers[name]
        else:
            raise AttributeError(
                f"{type(self).__name__!s} has no batched parameter {name!r}"
            )
        if len(self._context_masks) == 0:
            return p
        idx = self._context_indices[-1]
        size = self._context_sizes[-1]
        if p.shape[0] > size:
            # Only happens if a split was done in masked context: new rows
            # are appended and kept, as with the old boolean-mask padding.
            idx = torch.cat([idx, torch.arange(size, p.shape[0], device=p.device)])
            self._context_indices[-1] = idx
            self._context_sizes[-1] = p.shape[0]
        cache = self._gather_cache[-1]
        if name not in cache:
            cache[name] = p.index_select(0, idx)
        return cache[name]

    def __getattribute__(self, name: str) -> Any:
        batched = object.__getattribute__(self, "__dict__").get(
            "_batched_params", set()
        )
        if name in batched:
            return object.__getattribute__(self, "_batched_param")(name)
        return object.__getattribute__(self, name)

    def copy(self) -> Primitive:
        """Create a copy of this primitive.

        Returns:
            New Primitive instance with same state.
        """
        return copy.deepcopy(self)

    def add_parameter(
        self,
        name: str,
        param: Shaped[Tensor, ""],
        batched: bool = True,
        trainable: bool = True,
        lr_modifier: float = 1.0,
    ):
        """Register a parameter or buffer on the primitive.

        Args:
            name: Parameter name.
            param: Tensor to register.
            batched: Whether the parameter has a per-primitive first dimension.
            trainable: Register as ``nn.Parameter`` if True, buffer otherwise.
            lr_modifier: Per-parameter learning-rate modifier.

        Raises:
            KeyError: If ``name`` is already registered.
            Exception: If a batched parameter's first dim mismatches ``self.size``.
        """
        if name in self._batched_params | self._stable_params:
            raise KeyError(
                f"Cannot register different parameters with same name: {name}."
            )
        if batched:
            if len(self._batched_params) == 0:
                self.size = param.shape[0]
            elif self.size != param.shape[0]:
                raise Exception(
                    f"Registered batched parameters must all have the same shape in dim 0: {self.size}."
                )
            self._batched_params.add(name)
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
        all batched parameters have the same size in their first dimension.

        Args:
            updates: Dict mapping parameter names to new tensors.

        Raises:
            KeyError: If a parameter name is not found.
            ValueError: If batched parameters have inconsistent first-dimension sizes.
        """
        for name, tensor in updates.items():
            if name not in self._batched_params and name not in self._stable_params:
                raise KeyError(f"Unknown parameter: {name}")
            if name in self._batched_params:
                param = nn.Parameter(tensor)
                # self.register_parameter(name, param)
                self.__setattr__(name, param)
            else:
                self.__setattr__(name, param)  # self.register_buffer(name, tensor)

        self._validate_batched_sizes()

    @nomask
    @torch.no_grad()
    def update_params(self, initializers: Initializer | dict[str, Initializer]):
        """Re-initialize parameter values using the given initializers.

        Args:
            initializers: A single ``Initializer`` applied to all params,
                or a dict mapping param names to per-param initializers.

        Raises:
            KeyError: If a named parameter does not exist.
        """
        if isinstance(initializers, Initializer):
            inits = {name: initializers for name in self._param_defs}
        else:
            inits = initializers

        for name, init in inits.items():
            if name not in self._param_defs:
                raise KeyError(f"Unknown parameter: {name}")
            p_def = self._param_defs[name]
            raw = self._parameters.get(name)
            if raw is None:
                raw = self._buffers.get(name)
            if p_def.batched:
                size = raw.shape[0]
                channels = raw.shape[1:] if raw.ndim > 1 else None
            else:
                size = 0
                channels = raw.shape if raw.ndim > 0 else None
            raw.copy_(init(name, size, channels))

    @nomask
    def state_dict(self, *args, **kwargs) -> dict[str, Any]:
        """Return state dict with class name for serialization."""
        state = super().state_dict(*args, **kwargs)
        state["_class"] = self.__class__.__name__.lower()
        state["_size"] = len(self)
        state["_param_defs"] = {
            name: p.to_dict() for name, p in self._param_defs.items()
        }
        return state

    def __len__(self) -> int:
        """Number of primitives in this object.

        Under an active ``masked`` context, returns the masked length so
        callers that mix ``len(self)`` with batched-parameter accesses see
        consistent shapes.
        """
        batched = object.__getattribute__(self, "__dict__").get(
            "_batched_params", set()
        )
        if len(batched) == 0:
            return 0
        name = next(iter(batched))
        return object.__getattribute__(self, "_batched_param")(name).shape[0]

    @nomask
    def _validate_batched_sizes(self):
        """Ensure all batched parameters have the same first-dimension size."""
        sizes = set()
        for name in self._batched_params:
            param = self.__getattr__(name)
            sizes.add(param.shape[0])
        if len(sizes) > 1:
            raise ValueError(
                f"Batched parameters have inconsistent sizes: {sizes}. "
                f"All batched parameters must have the same size in dim 0."
            )

    def __getitem__(self, key: Bool[Tensor, N]) -> Primitive:
        """Index retrieval returning new object.

        Creates a new primitive containing only elements matching key.
        Does not modify original.

        Args:
            key: Boolean mask or integer indices to select.

        Returns:
            New Primitive with selected elements.

        Notes:
            - Only applies to batched parameters (shape[0] == len(self)).
            - Non-batched parameters are copied as-is.
        """
        new = self.copy()

        old_state = self.state_dict()
        new_state = {}

        for name, param in old_state.items():
            if name in self._batched_params:
                new_state[name] = param[key].clone()
            else:
                new_state[name] = param.clone()

        new.load_state_dict(new_state)
        return new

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
    def filter(self, idx: Bool[Tensor, N]) -> Primitive:
        """In-place index selection of batched elements.

        Filters primitive parameters to keep only elements matching ``idx``.
        Modifies the primitive in-place.

        Args:
            idx: Boolean mask or integer indices to select. Must be sized
                against the full, unmasked parameter set — never an active
                mask context. Refinement rules provide such masks via
                ``check_filter`` (which is likewise mask-independent) so the
                same mask can also be applied to the optimizer state.

        Notes:
            - Only applies to batched parameters (shape[0] == len(self)).
            - Used by refinement rules to cull primitives.
        """
        updates = dict()
        for name, param in self.batched_parameters():
            updates[name] = param[idx]
        self.update_parameters(updates)
        return self

    @nomask
    @torch.no_grad()
    def split(self, idx: Bool[Tensor, N]) -> Primitive:
        """Split instances at given indices"""
        updates = dict()
        for name, param in self.batched_parameters():
            updates[name] = self._splitters[name](self, name, param, idx)
        self.update_parameters(updates)
        return self

    def sample_rgb(
        self,
        co: Float[Tensor, "Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "Nc Np 3"]:
        """Sample per-primitive RGB values at coordinates.

        Args:
            co: Coordinates to sample at (Nc, 2).

        Returns:
            out: RGB values (Nc, Np, 3), ``Np`` the (masked) primitive count.

        Raises:
            NotImplementedError: Subclasses must implement.
        """
        raise NotImplementedError()

    def sample_weights(
        self,
        co: Float[Tensor, "Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "Nc Np"]:
        """Sample per-primitive weights at coordinates.

        Args:
            co: Coordinates to sample at (Nc, 2).

        Returns:
            out: Weights (Nc, Np), ``Np`` the (masked) primitive count.

        Raises:
            NotImplementedError: Subclasses must implement.
        """
        raise NotImplementedError()

    def forward(self, co: Float[Tensor, "Nc 2"]) -> SampleOutput:
        """Sample primitive values at coordinates.

        Args:
            co: Coordinates to sample at (N, 2).

        Returns:
            SampleOutput object.

        Notes:
            - Returns zeros if len(self) == 0.
            - Uses masked batched parameters if context is active.
        """
        if len(self) == 0:
            return SampleOutput(
                rgb=torch.zeros(
                    (co.shape[0], 1, 3), device=self.device, dtype=co.dtype
                ),
                weights=torch.zeros(
                    (co.shape[0], 1), device=self.device, dtype=co.dtype
                ),
                co=co,
            )
        co_t = self._co_transform(co)
        with self.cache_properties():
            rgb = self.sample_rgb(co_t)
            weights = self.sample_weights(co_t)
        sample = SampleOutput(rgb=rgb, weights=weights, co=co)
        for proc in self._sample_processors:
            sample = proc(sample, self)
        return sample

    def forward_batched(
        self,
        co: Float[Tensor, "B Nc 2"],
        indices: Integer[Tensor, "B Np_max"],
        valid: Bool[Tensor, "B Np_max"],
    ) -> SampleOutput:
        """Sample one primitive subset per batch row.

        Args:
            co: Coordinates per batch row (B, Nc, 2).
            indices: Primitive indices per row (B, Np_max); padded slots
                are ignored via ``valid``.
            valid: Boolean mask over the primitive axis (B, Np_max).

        Returns:
            SampleOutput with rgb (B, Nc, Np_max, 3) and weights
            (B, Nc, Np_max). Invalid slots must be zeroed by the caller.

        Notes:
            The default implementation loops over rows through the normal
            masked ``forward`` path, so every primitive — including custom
            ones — works unchanged. Concrete primitives can override it
            with a vectorised implementation.
        """
        B, Nc, _ = co.shape
        rgbs, weights = [], []
        ratio = 1
        for b in range(B):
            mask = torch.zeros((len(self),), dtype=torch.bool, device=self.device)
            # Drop padded slots before masking so they cannot contribute
            # weights; output columns are padded (with zeros) afterwards.
            self._pending_mask_indices = indices[b][valid[b]]
            try:
                with self.masked(mask):
                    sample = self.forward(co[b])
            finally:
                self._pending_mask_indices = None
            rgbs.append(sample.rgb)
            weights.append(sample.weights)
        n_col = max(w.shape[1] for w in weights)
        padded_rgb, padded_w, valid_cols = [], [], []
        for b, (rgb, w) in enumerate(zip(rgbs, weights)):
            n = w.shape[1]
            pad = n_col - n
            if pad:
                rgb = torch.cat(
                    [rgb, rgb.new_zeros((rgb.shape[0], pad, rgb.shape[2]))], dim=1
                )
                w = torch.cat([w, w.new_zeros((w.shape[0], pad))], dim=1)
            padded_rgb.append(rgb)
            padded_w.append(w)
            valid_cols.append(
                torch.cat(
                    [
                        torch.ones(n, dtype=torch.bool, device=w.device),
                        torch.zeros(pad, dtype=torch.bool, device=w.device),
                    ]
                )
            )
        return SampleOutput(
            rgb=torch.stack(padded_rgb, dim=0),
            weights=torch.stack(padded_w, dim=0)
            * torch.stack(valid_cols)[:, None, :],
            co=co,
        )

    def raw_batched_parameters(self) -> dict[str, Tensor]:
        """All batched parameters/buffers keyed by their declared names."""
        params = object.__getattribute__(self, "_parameters")
        buffers = object.__getattribute__(self, "_buffers")
        return {
            name: params[name] if name in params else buffers[name]
            for name in self._batched_params
        }

    def gather_params(
        self,
        indices: Integer[Tensor, "B Np"],
        valid: Bool[Tensor, "B Np"],
    ) -> dict[str, Tensor]:
        """Gather all batched parameters for a batch of index rows.

        Uses a single Triton kernel when available and falls back to
        ``index_select`` otherwise. Returned tensors have shape
        ``(B, Np, *param.shape[1:])`` with invalid rows zeroed.
        """
        params_obj = object.__getattribute__(self, "_parameters")
        buffers_obj = object.__getattribute__(self, "_buffers")
        names = list(self._batched_params)
        raws = []
        for name in names:
            raw = params_obj.get(name)
            if raw is None:
                raw = buffers_obj.get(name)
            raws.append(raw)

        use_triton = not torch.is_grad_enabled() or not any(
            raw.requires_grad for raw in raws if raw is not None
        )
        try:
            if not use_triton:
                raise RuntimeError("autograd path")
            from ..rendering.fused import gather_packed

            packed = gather_packed(raws, indices, valid)
        except (ImportError, RuntimeError, ValueError):
            flat = indices.reshape(-1)
            packed = torch.cat(
                [
                    raw.index_select(0, flat).reshape(
                        indices.shape[0], indices.shape[1], -1
                    )
                    for raw in raws
                ],
                dim=-1,
            )
            packed = packed * valid[..., None]

        out, offset = {}, 0
        for name, raw in zip(names, raws):
            width = 1
            for dim in raw.shape[1:]:
                width *= dim
            out[name] = (
                packed[..., offset : offset + width]
                .contiguous()
                .view(indices.shape[0], indices.shape[1], *raw.shape[1:])
            )
            offset += width
        return out

    def fused_param_map(self) -> dict[str, str]:
        """Map kernel role names to this primitive's declared parameter names."""
        return {}

    def fused_forward(
        self,
        co: Float[Tensor, "B Nc 2"],
        ids: Integer[Tensor, "B Nc"],
        indices: Integer[Tensor, "B Np"],
        valid: Bool[Tensor, "B Np"],
        size: int,
    ) -> Tensor | None:
        """Fused sampling with autograd support, if this primitive provides a spec."""
        if not hasattr(self, "fused_pairwise_params"):
            return None
        spec = self.fused_pairwise_params(indices, valid)
        if spec is None:
            return None
        from ..rendering.fused import FusedPairwiseFn

        roles = ("centroids", "ax1", "ax2", "sigma_1", "sigma_2", "alphas", "color")
        return FusedPairwiseFn.apply(
            co, ids, *[spec[name] for name in roles], indices, valid, size, self
        )

    @nomask
    @torch.no_grad()
    def append(self, other: Primitive, weight: float = 0.0) -> Primitive:
        """Concatenate another primitive in-place.

        Appends batched parameters from other to self.

        Args:
            other: Primitive to concatenate.
            weight: importance to other's non batched params. 0 = keep original, 1 = use new.

        Notes:
            - Only concatenates batched parameters (shape[0] == len(self)).
            - Modifies self in-place.
        """
        np2 = dict(other.batched_parameters())
        for name, param in self.batched_parameters():
            self.__setattr__(name, torch.cat([param, np2[name]], dim=0))
        np2 = dict(other.stable_parameters())
        for name, param in self.stable_parameters():
            self.__setattr__(name, weight * np2[name] + (1 - weight) * param)
        return self

    @classmethod
    def cat(cls, primitives: list[Primitive]) -> Primitive:
        """Concatenate primitives into a new instance of ``cls``.

        Args:
            primitives: Primitives to append in order.

        Returns:
            out: New primitive with all batched parameters concatenated.
        """
        prim = cls()
        for p in primitives:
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
            **dict(self.batched_parameters()),
            **dict(self.stable_parameters()),
        }
        for name, param in params_dict.items():
            if isinstance(param, nn.Parameter):
                groups.append(
                    {
                        "params": param,
                        "lr_modifier": self._lr_modifiers.get(name, 1.0),
                        "name": name,
                    }
                )
        return groups

    def batched_parameters(self) -> ItemsView[str, Float[Tensor, "N ..."]]:
        """Get parameters with batch dimension.

        Returns:
            ItemsView of (name, param) for batched parameters.
        """
        return {name: self.__getattr__(name) for name in self._batched_params}.items()

    def stable_parameters(self) -> ItemsView[str, Float[Tensor, "N ..."]]:
        """Get non-batched (stable) parameters.

        Returns:
            ItemsView of (name, param) for stable parameters.
        """
        return {name: self.__getattr__(name) for name in self._stable_params}.items()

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

    def batched_grads(self) -> ItemsView[str, Float[Tensor, ...]]:
        """Get gradients with batch dimension.

        Returns:
            ItemsView of (name, grad) for batched parameters with gradients.

        Notes:
            - Only returns gradients for batched parameters.
            - Uses masked gradients if context is active.
            - Used by refinement rules.
        """
        grads = {}
        for name in self._batched_params:
            param = self.__getattr__(name)
            if param.grad is not None:
                grad = param.grad
                if len(self._context_masks) > 0:
                    grad = grad.index_select(0, self._context_indices[-1])
                grads[name] = grad
        return grads.items()

    def stable_grads(self) -> ItemsView[str, Float[Tensor, ...]]:
        """Get gradients with batch dimension.

        Returns:
            ItemsView of (name, grad) for batched parameters with gradients.

        Notes:
            Only returns gradients for batched parameters.
            Used by refinement rules.
        """
        grads = {
            name: param.grad
            for name, param in self.stable_parameters()
            if param.grad is not None
        }
        return grads.items()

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
    @torch.no_grad()
    def check_filter(self) -> Bool[Tensor, N] | None:
        """Run all filter rules and combine their keep masks.

        Mask-independent: rules always evaluate on the full, unmasked
        parameter set, so the returned mask is sized to the full primitive
        and can be applied to ``filter`` and ``OptimizerWrapper.filter``.

        Returns:
            out: Combined keep mask (N,). True = KEEP. None if nothing to cull.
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
            return combined_filter
        return None

    @nomask
    @torch.no_grad()
    def check_split(self) -> Bool[Tensor, N] | None:
        """Run all split rules and combine their split masks.

        Mask-independent, like ``check_filter``: the returned mask is sized
        to the full primitive so it can be applied to ``split`` and
        ``OptimizerWrapper.split``.

        Returns:
            out: Combined split mask (N,). True = SPLIT. None if nothing to
            split.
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
            return combined_split
        return None

    @nomask
    def load(self, path: str | Path):
        """Load a saved state_dict from ``path`` (non-strict)."""
        self.load_state_dict(torch.load(path, weights_only=False), strict=False)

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
            name: ParamDef(**d)
            for name, d in restored_pds.items()
            if name in self._param_defs
        }

        # Resize parameters whose first dimension (number of primitives)
        # differs from the checkpoint. Any other shape mismatch is treated
        # as an error.
        for name, param in self._parameters.items():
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

            # Replace the parameter with one of the correct size.
            self._parameters[name] = nn.Parameter(
                torch.empty_like(ckpt),
                requires_grad=param.requires_grad,
            )

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

        if restored_pds:
            self.update_paramdefs(restored_pds)
