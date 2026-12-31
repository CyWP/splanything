"""Tests for the decorator-based ``Initializer`` API."""

from __future__ import annotations

import torch

from splx.primitives import GaussianPrimitive
from splx.primitives.gaussian import GaussianInitializer
from splx.primitives.initializers.base import (
    InitCtx,
    Initializer,
    init_param,
    init_prop,
)
from splx.utils.img import ImageTensor


def _map(fill: float) -> ImageTensor:
    return ImageTensor(torch.full((1, 1, 8, 8), fill))


def test_base_initializer_defaults():
    """Unspecified parameters are standard normal; centroids are uniform."""
    torch.manual_seed(0)
    p = GaussianPrimitive(size=5, initializer=Initializer())
    assert p.centroids.shape == (1, 5, 2)
    assert ((0 <= p.centroids) & (p.centroids <= 1)).all()
    assert p.thetas.shape == (1, 5)
    assert p.ref_axis.shape == (2,)


def test_init_prop_cached_once_and_init_param_uses_ctx():
    """``@init_prop`` evaluates once per pass; ``@init_param`` sees full ctx."""
    calls = {"bias": 0, "alphas": 0}
    seen = {}

    class CustomInitializer(GaussianInitializer):
        @init_prop
        def bias(self, ctx: InitCtx):
            calls["bias"] += 1
            seen["size"] = ctx.size
            seen["keys"] = set(ctx.param_defs)
            seen["sampled"] = ctx.sampled
            return torch.full(ctx.shape("centroids"), 0.2)

        @init_param
        def centroids(self, ctx: InitCtx):
            return self.bias

        @init_param("alphas")
        def init_alphas(self, ctx: InitCtx):
            calls["alphas"] += 1
            return torch.full(ctx.shape("alphas"), 0.7)

        @init_param
        def nonexistent(self, ctx: InitCtx):
            raise AssertionError("declaration for absent param must be ignored")

    init = CustomInitializer()
    p = GaussianPrimitive(size=4, initializer=init)
    assert calls == {"bias": 1, "alphas": 1}
    assert seen["size"] == 4
    assert seen["keys"] == set(p._param_defs)
    assert seen["sampled"] is None
    assert torch.allclose(p.centroids, torch.full((1, 4, 2), 0.2))
    assert torch.allclose(p.alphas, torch.full((1, 4), 0.7))
    assert torch.equal(p.ref_axis, torch.tensor([-1.0, 0.0]))


def test_register_prop_and_register_param_override():
    """Instance registration overrides class declarations without subclassing."""
    prop_calls = {"n": 0}
    init = Initializer()

    def scale(ctx: InitCtx):
        prop_calls["n"] += 1
        return torch.full(ctx.shape("centroids"), 0.9)

    init.register_prop("offset", scale).register_param(
        "centroids", lambda ctx: init.offset
    )
    p = GaussianPrimitive(size=3, initializer=init)
    assert prop_calls["n"] == 1
    assert torch.allclose(p.centroids, torch.full((1, 3, 2), 0.9))


def test_single_map_samples_at_centroids():
    """With one map, centroids follow its distribution and ctx.sampled holds values."""
    m = _map(0.75)
    seen = {}

    class MappedInit(Initializer):
        @init_param
        def alphas(self, ctx: InitCtx):
            seen["sampled"] = ctx.sampled
            return ctx.sampled

    p = GaussianPrimitive(size=12, initializer=MappedInit(map=m))
    assert seen["sampled"].shape == (12,)
    assert torch.allclose(seen["sampled"], torch.full((12,), 0.75), atol=1e-5)
    assert torch.allclose(p.alphas, torch.full((1, 12), 0.75), atol=1e-5)
    assert ((0 <= p.centroids) & (p.centroids <= 1)).all()


def test_multiple_maps_sampled_into_dict():
    """Dict of maps -> ctx.sampled dict with the same keys; first map seeds centroids."""
    maps = {"fg": _map(0.3), "bg": _map(0.9)}
    seen = {}

    class MultiMappedInit(Initializer):
        @init_param
        def alphas(self, ctx: InitCtx):
            seen["sampled"] = ctx.sampled
            return ctx.sampled["fg"]

    p = GaussianPrimitive(size=8, initializer=MultiMappedInit(map=maps))
    assert set(seen["sampled"]) == {"fg", "bg"}
    assert torch.allclose(seen["sampled"]["fg"], torch.full((8,), 0.3), atol=1e-5)
    assert torch.allclose(seen["sampled"]["bg"], torch.full((8,), 0.9), atol=1e-5)
    assert torch.allclose(p.alphas, torch.full((1, 8), 0.3), atol=1e-5)


def test_update_params_uses_initializer():
    """update_params re-runs one initializer across all parameters."""
    init = Initializer().register_param(
        "centroids", lambda ctx: torch.full(ctx.shape("centroids"), 0.25)
    )
    p = GaussianPrimitive(size=3, initializer=init)
    p.update_params()
    assert torch.allclose(p.centroids, torch.full((1, 3, 2), 0.25))
