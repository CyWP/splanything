"""Splitters defining parameter duplication for primitive splits."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from jaxtyping import Bool, Float
from torch import Tensor

if TYPE_CHECKING:
    from ...primitives.base import Primitive


class _UnbatchedPrimitive:
    """1D per-splat view of a ``Primitive`` for splitters.

    Splitters always operate on the full primitive set with 1D parameters,
    so ``Splitter.__call__`` passes this proxy in ``SplitCtx`` instead of
    leaking the leading sampling axis into every splitter implementation.
    """

    def __init__(self, primitive: Primitive):
        self._primitive = primitive

    def __getattr__(self, name: str) -> Any:
        return self._primitive.unbatched_attr(name)

    def __len__(self) -> int:
        return len(self._primitive)


@dataclass
class SplitCtx:
    """Context of a single splitting pass.

    Attributes:
        primitive: 1D masked view of the primitive being split.
        mask: Boolean mask (N,) marking instances to split.
        orig: Full raw per-splat parameters (N, ...) keyed by name.
        copy: Split-row parameter values (N_split, ...) keyed by name.
        cache: Per-pass results keyed by ``("prop" | "param", name)``.
    """

    primitive: _UnbatchedPrimitive
    mask: Bool[Tensor, "N"]
    orig: dict[str, Float[Tensor, "N ..."]]
    copy: dict[str, Float[Tensor, "N_split ..."]]
    cache: dict[tuple[str, str], Any] = field(default_factory=dict)


class _CachedSplitFunc:
    """Descriptor exposing a split function as a pass-scoped cached result.

    ``kind`` distinguishes precomputations (``"prop"``) from parameter split
    functions (``"param"``); both cache in ``SplitCtx.cache`` under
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


def _split_decorator(kind: str) -> Callable[..., Any]:
    def decorate(func=None, key: str | None = None, *, name: str | None = None) -> Any:
        explicit = key or name
        if isinstance(func, str):
            explicit, func = func, None
        if func is None:
            return lambda f: _CachedSplitFunc(f, explicit, kind)
        return _CachedSplitFunc(func, explicit, kind)

    return decorate


def split_prop(func=None, key: str | None = None, *, name: str | None = None) -> Any:
    """Declare a precomputation function cached for one splitting pass.

    Usable as ``@split_prop``, ``@split_prop()``, ``@split_prop("key")`` or
    ``@split_prop(key="key")``; the key defaults to the method name. Decorated
    methods take ``(self, ctx: SplitCtx)`` and return any value, accessible as
    ``self.<key>``. They are never used directly as parameter split functions.
    """
    return _split_decorator("prop")(func, key, name=name)


def split_param(func=None, key: str | None = None, *, name: str | None = None) -> Any:
    """Declare a parameter split function keyed by parameter name.

    Usable as ``@split_param``, ``@split_param()``, ``@split_param("name")``
    or ``@split_param(key="name")``; the key defaults to the method name.
    Decorated methods take ``(self, ctx: SplitCtx)`` and must return
    ``(vals_1, vals_2)`` for the named parameter. Parameters without a
    registered split function are split by copying.
    """
    return _split_decorator("param")(func, key, name=name)


_FUNCS_BY_CLASS: dict[type, dict[str, dict[str, _CachedSplitFunc]]] = {}


def _funcs_for(cls: type) -> dict[str, dict[str, _CachedSplitFunc]]:
    """Collect split descriptors by kind and key across the MRO."""
    funcs = _FUNCS_BY_CLASS.get(cls)
    if funcs is None:
        funcs = {"prop": {}, "param": {}}
        for base in reversed(cls.__mro__):
            for val in base.__dict__.values():
                if isinstance(val, _CachedSplitFunc):
                    funcs[val.kind][val.key] = val
        _FUNCS_BY_CLASS[cls] = funcs
    return funcs


class Splitter:
    """Base splitter splitting every parameter by copying.

    Subclasses declare shared precomputations with :func:`split_prop` and
    per-parameter child values with :func:`split_param`; instances can add or
    override either via :meth:`register_prop` / :meth:`register_param`. All
    functions see the full ``SplitCtx`` and their results are cached for one
    splitting pass. No parameter names are assumed by this base class.
    """

    def __init__(self):
        self._prop_overrides: dict[str, Callable[[SplitCtx], Any]] = {}
        self._param_overrides: dict[
            str, Callable[[SplitCtx], tuple[Float[Tensor, "N_split ..."], Float[Tensor, "N_split ..."]]]
        ] = {}
        self._ctx: SplitCtx | None = None

    def register_prop(self, name: str, func: Callable[[SplitCtx], Any]) -> Splitter:
        """Register or replace a precomputation property on this instance.

        Args:
            name: Property key (accessible as ``self.<name>``).
            func: Callable ``(ctx: SplitCtx) -> Any``.

        Returns:
            Self, for chaining.
        """
        self._prop_overrides[name] = func
        return self

    def register_param(
        self,
        name: str,
        func: Callable[
            [SplitCtx],
            tuple[Float[Tensor, "N_split ..."], Float[Tensor, "N_split ..."]],
        ],
    ) -> Splitter:
        """Register or replace a parameter split function on this instance.

        Args:
            name: Parameter name to split.
            func: Callable ``(ctx: SplitCtx) -> (vals_1, vals_2)``.

        Returns:
            Self, for chaining.
        """
        self._param_overrides[name] = func
        return self

    def _eval(self, kind: str, key: str) -> Any:
        ctx = self._ctx
        if ctx is None:
            raise RuntimeError("Split functions are only available during a split pass.")
        cache_key = (kind, key)
        if cache_key not in ctx.cache:
            overrides = self._prop_overrides if kind == "prop" else self._param_overrides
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

    def __call__(
        self,
        primitive: Primitive,
        mask: Bool[Tensor, "N"],
        params: dict[str, Float[Tensor, "N ..."]],
    ) -> dict[str, Float[Tensor, "N+N_split ..."]]:
        """Split selected instances in one pass, copying unspecified parameters.

        Args:
            primitive: Primitive being split.
            mask: Boolean mask (N,) marking instances to split.
            params: Full raw per-splat parameters (N, ...) keyed by name.

        Returns:
            Expanded parameters (N + N_split, ...) keyed by name.
        """
        with primitive.masked(mask), primitive.cache_properties():
            self._ctx = SplitCtx(
                primitive=_UnbatchedPrimitive(primitive),
                mask=mask,
                orig=params,
                copy={name: param[mask] for name, param in params.items()},
            )
            try:
                updates: dict[str, Tensor] = {}
                param_defs = _funcs_for(type(self))["param"]
                for name, param in params.items():
                    if name not in param_defs and name not in self._param_overrides:
                        updates[name] = torch.cat([param, param[mask]], dim=0)
                        continue
                    vals_1, vals_2 = self._eval("param", name)
                    p = param.clone()
                    p[mask] = vals_1
                    updates[name] = torch.cat([p, vals_2], dim=0)
            finally:
                self._ctx = None
        return updates
