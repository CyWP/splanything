"""Initializers creating initial parameter tensors for primitives."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from jaxtyping import Float
from torch import Tensor

if TYPE_CHECKING:
    from ...utils.img import ImageTensor
    from ..base import ParamDef


@dataclass
class InitCtx:
    """Context of a single initialization pass.

    ``centroids`` is initialized first. When the initializer holds a map,
    ``sampled`` contains the map values sampled at those centroids.

    Attributes:
        size: Number of splat instances (N).
        param_defs: Parameter definitions keyed by name.
        centroids: Initial centroids (N, 2); None only while initializing them.
        sampled: Map values sampled at ``centroids`` (N,), a dict of such
            values keyed by map name when several maps were given, or None
            without a map.
        cache: Per-pass results keyed by ``("prop" | "param", name)``.
    """

    size: int
    param_defs: dict[str, ParamDef]
    centroids: Float[Tensor, "N 2"] | None = None
    sampled: Float[Tensor, "N"] | dict[str, Float[Tensor, "N"]] | None = None
    cache: dict[tuple[str, str], Any] = field(default_factory=dict)

    def shape(self, name: str) -> tuple[int, ...]:
        """Full tensor shape of parameter ``name``."""
        p_def = self.param_defs[name]
        channels = () if p_def.channels is None else p_def.channels
        return (self.size, *channels) if p_def.per_splat else channels


class _CachedInitFunc:
    """Descriptor exposing an init function as a pass-scoped cached result.

    ``kind`` distinguishes precomputations (``"prop"``) from parameter
    initializers (``"param"``); both cache in ``InitCtx.cache`` under
    ``(kind, key)``.
    """

    def __init__(self, func: Callable[..., Any], key: str | None, kind: str):
        self.func = func
        self.key = key or func.__name__
        self._explicit_key = key is not None
        self.kind = kind
        self.__doc__ = func.__doc__

    def __set_name__(self, owner: type, name: str):
        if not self._explicit_key:
            self.key = name

    def __get__(self, instance: Any, owner: type) -> Any:
        if instance is None:
            return self
        return instance._eval(self.kind, self.key)


def _init_decorator(kind: str) -> Callable[..., Any]:
    def decorate(func=None, key: str | None = None, *, name: str | None = None) -> Any:
        explicit = key or name
        if isinstance(func, str):
            explicit, func = func, None
        if func is None:
            return lambda f: _CachedInitFunc(f, explicit, kind)
        return _CachedInitFunc(func, explicit, kind)

    return decorate


def init_prop(func=None, key: str | None = None, *, name: str | None = None) -> Any:
    """Declare a precomputation cached for one initialization pass.

    Usable as ``@init_prop``, ``@init_prop()``, ``@init_prop("key")`` or
    ``@init_prop(key="key")``; the key defaults to the method name. Decorated
    methods take ``(self, ctx: InitCtx)`` and return any value, accessible as
    ``self.<key>``.
    """
    return _init_decorator("prop")(func, key, name=name)


def init_param(func=None, key: str | None = None, *, name: str | None = None) -> Any:
    """Declare an initializer function keyed by parameter name.

    Usable as ``@init_param``, ``@init_param()``, ``@init_param("name")`` or
    ``@init_param(key="name")``; the key defaults to the method name.
    Decorated methods take ``(self, ctx: InitCtx)`` and must return the
    initial tensor for the named parameter. Declarations for parameters not
    present on the primitive are ignored.
    """
    return _init_decorator("param")(func, key, name=name)


def rand_uniform(ctx: InitCtx, name: str) -> Float[Tensor, "..."]:
    """Uniform [0, 1] values for ``name``."""
    return torch.rand(ctx.shape(name))


def rand_angles(ctx: InitCtx, name: str) -> Float[Tensor, "..."]:
    """Uniform rotation angles in [0, 2*pi] for ``name``."""
    return torch.rand(ctx.shape(name)) * 2 * torch.pi


def rand_scales(ctx: InitCtx, name: str) -> Float[Tensor, "..."]:
    """Positive scales/ranges falling off with primitive count."""
    return (torch.rand(ctx.shape(name)) + 0.5) / ctx.size**0.5


def rand_alphas(ctx: InitCtx, name: str) -> Float[Tensor, "..."]:
    """Opacities biased toward 1."""
    return 1 - (torch.rand(ctx.shape(name)) * 2 / 3) ** 2


_FUNCS_BY_CLASS: dict[type, dict[str, dict[str, _CachedInitFunc]]] = {}


def _funcs_for(cls: type) -> dict[str, dict[str, _CachedInitFunc]]:
    """Collect init descriptors by kind and key across the MRO."""
    funcs = _FUNCS_BY_CLASS.get(cls)
    if funcs is None:
        funcs = {"prop": {}, "param": {}}
        for base in reversed(cls.__mro__):
            for val in base.__dict__.values():
                if isinstance(val, _CachedInitFunc):
                    funcs[val.kind][val.key] = val
        _FUNCS_BY_CLASS[cls] = funcs
    return funcs


class Initializer:
    """Default initializer for primitive parameters.

    Unspecified parameters are initialized by :meth:`default_init` (standard
    normal). ``centroids`` is initialized first: uniform ``[0, 1]`` without a
    map, or coordinates sampled from ``map`` as a probability distribution.
    ``InitCtx.sampled`` holds the map values at those centroids (a dict with
    the same keys when ``map`` is a dict of maps).

    Functions can be declared with :func:`init_prop` / :func:`init_param` or
    attached to an instance with :meth:`register_prop` / :meth:`register_param`.
    All functions see the full ``InitCtx`` and their results are cached for one
    initialization pass.
    """

    def __init__(self, *, map: ImageTensor | dict[str, ImageTensor] | None = None):
        """Initialize the initializer.

        Args:
            map: Optional image/mask map or dict of named maps; centroids are
                sampled from the (first) map as a probability distribution and
                the map values at those centroids are exposed as
                ``ctx.sampled`` (tensor for one map, dict for several).
        """
        self.map = map
        self._prop_overrides: dict[str, Callable[[InitCtx], Any]] = {}
        self._param_overrides: dict[str, Callable[[InitCtx], Float[Tensor, "..."]]] = {}

    def _distribution_map(self) -> ImageTensor | None:
        """Map used as the probability distribution for centroid sampling."""
        if self.map is None:
            return None
        if isinstance(self.map, dict):
            return next(iter(self.map.values()), None)
        return self.map

    def register_prop(self, name: str, func: Callable[[InitCtx], Any]) -> Initializer:
        """Register or replace a precomputation property on this instance.

        Args:
            name: Property key (accessible as ``self.<name>``).
            func: Callable ``(ctx: InitCtx) -> Any``.

        Returns:
            Self, for chaining.
        """
        self._prop_overrides[name] = func
        return self

    def register_param(
        self, name: str, func: Callable[[InitCtx], Float[Tensor, "..."]]
    ) -> Initializer:
        """Register or replace a parameter initializer on this instance.

        Args:
            name: Parameter name to initialize.
            func: Callable ``(ctx: InitCtx) -> Tensor``.

        Returns:
            Self, for chaining.
        """
        self._param_overrides[name] = func
        return self

    def _eval(self, kind: str, key: str) -> Any:
        ctx = self._ctx
        if ctx is None:
            raise RuntimeError("Init functions are only available during an init pass.")
        cache_key = (kind, key)
        if cache_key not in ctx.cache:
            key_name = "_prop_overrides" if kind == "prop" else "_param_overrides"
            overrides = self.__dict__.get(key_name, {})
            func = overrides.get(key)
            if func is not None:
                ctx.cache[cache_key] = func(ctx)
            else:
                desc = _funcs_for(type(self))[kind].get(key)
                if desc is None:
                    raise AttributeError(key)
                ctx.cache[cache_key] = desc.func(self, ctx)
        return ctx.cache[cache_key]

    def __getattr__(self, name: str) -> Any:
        if (
            name in self.__dict__.get("_prop_overrides", {})
            or name in _funcs_for(type(self))["prop"]
        ):
            return self._eval("prop", name)
        raise AttributeError(name)

    def default_init(self, ctx: InitCtx, name: str) -> Float[Tensor, "..."]:
        """Initialize a parameter with no declared or registered function."""
        return torch.randn(ctx.shape(name))

    @init_param
    def centroids(self, ctx: InitCtx) -> Float[Tensor, "N 2"]:
        """Default centroids: map-sampled coordinates or uniform random."""
        dist = self._distribution_map()
        if dist is None:
            return torch.rand(ctx.shape("centroids"))
        return dist.sample_px_coords(ctx.size, noise=True)

    def __call__(
        self, size: int, param_defs: dict[str, ParamDef]
    ) -> dict[str, Float[Tensor, "..."]]:
        """Initialize all parameters of a primitive in one pass.

        ``centroids`` is initialized first, then ``ctx.sampled`` is computed
        from the map (if any), then all remaining parameters are initialized.

        Args:
            size: Number of splat instances.
            param_defs: Parameter definitions keyed by name.

        Returns:
            Initial parameter tensors keyed by name.
        """
        ctx = InitCtx(size=size, param_defs=param_defs)
        self._ctx = ctx
        try:
            init = {}
            if "centroids" in param_defs:
                ctx.centroids = self._init_one("centroids")
                init["centroids"] = ctx.centroids
            if ctx.centroids is not None:
                if isinstance(self.map, dict):
                    ctx.sampled = {
                        name: m.mask_sample(ctx.centroids)[0, :, 0]
                        for name, m in self.map.items()
                    }
                elif self.map is not None:
                    ctx.sampled = self.map.mask_sample(ctx.centroids)[0, :, 0]
            for name in param_defs:
                if name == "centroids":
                    continue
                init[name] = self._init_one(name)
        finally:
            self._ctx = None
        return init

    def _init_one(self, name: str) -> Float[Tensor, "..."]:
        ctx = self._ctx
        assert ctx is not None
        cache_key = ("param", name)
        if cache_key in ctx.cache:
            return ctx.cache[cache_key]
        func = self.__dict__.get("_param_overrides", {}).get(name)
        if func is not None:
            val = func(ctx)
        else:
            desc = _funcs_for(type(self))["param"].get(name)
            val = desc.func(self, ctx) if desc is not None else self.default_init(ctx, name)
        ctx.cache[cache_key] = val
        return val
