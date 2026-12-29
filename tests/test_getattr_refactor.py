"""Tests for mask-aware ``Primitive.__getattr__`` and raw internal parameter access."""

from __future__ import annotations

import copy

import pytest
import torch

from splanything.primitives import (
    CubicFanPrimitive,
    GaussianPrimitive,
    MetaPrimitive,
    MultiPrimitive,
    primitive_property,
)
from splanything.rendering.rasterizers.weighted import WeightedRasterizer


def test_getattr_resolves_per_splat_params_and_falls_through_to_nn_module():
    p = GaussianPrimitive(size=6)
    assert hasattr(p, "centroids")
    assert hasattr(p, "ref_axis")
    assert not hasattr(p, "does_not_exist")
    with pytest.raises(AttributeError):
        _ = p.does_not_exist
    with pytest.raises(AttributeError):
        p.parameter("does_not_exist")

    mask = torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.bool)
    with p.masked(mask):
        assert p.centroids.shape == (1, 3, 2)
        assert p.parameter("centroids", raw=True).shape == (6, 2)
    assert p.centroids.shape == (1, 6, 2)


def test_internal_parameter_and_grad_access_returns_leaf_tensors():
    p = GaussianPrimitive(size=5)
    raw = dict(p.named_parameters())
    assert dict(p.per_splat_parameters())["centroids"] is raw["centroids"]
    assert dict(p.stable_parameters())["ref_axis"] is p.parameter("ref_axis", raw=True)

    out = WeightedRasterizer()(p.forward(torch.rand(1, 4, 2)))
    out.square().mean().backward()
    grads = dict(p.per_splat_grads())
    assert "centroids" in grads
    torch.testing.assert_close(grads["centroids"], raw["centroids"].grad)


def test_state_dict_deepcopy_and_nomask_with_getattr():
    p = GaussianPrimitive(size=5)
    state = p.state_dict()
    loaded = GaussianPrimitive(size=5)
    loaded.load_state_dict(state)
    torch.testing.assert_close(
        loaded.parameter("centroids", raw=True), p.parameter("centroids", raw=True)
    )

    cloned = copy.deepcopy(p)
    torch.testing.assert_close(cloned.parameter("centroids", raw=True), p.parameter("centroids", raw=True))

    p.adjust_to_canvas(120, 80)
    assert p._aspect_ratio.item() == pytest.approx(1.5)


def test_primitive_property_and_multi_child_access_with_getattr():
    c = CubicFanPrimitive(size=4)
    mask = torch.tensor([1, 0, 1, 0], dtype=torch.bool)
    with c.masked(mask):
        ax1, ax2 = c.axes
        assert ax1.shape == (1, 2, 2)
        assert ax2.shape == (1, 2, 2)
        assert c.adjusted_coords.shape == (1, 2, 2)

    class _Probe(GaussianPrimitive):
        @primitive_property(per_splat=True, cached=True)
        def double_alphas(self):
            return self.alphas * 2

    probe = _Probe(size=4)
    with probe.cache_properties():
        with probe.masked(mask):
            assert probe.double_alphas.shape == (1, 2)
            assert probe.double_alphas is probe.double_alphas

    multi = MultiPrimitive({"g": GaussianPrimitive(size=4), "c": c})
    with multi.masked(torch.tensor([1, 0, 1, 0, 1, 1, 0, 0], dtype=torch.bool)):
        assert len(multi) == 4
        assert multi.primitives["g"].centroids.shape == (1, 2, 2)
        assert multi.primitives["c"].centroids.shape == (1, 2, 2)

    meta = MetaPrimitive(GaussianPrimitive(size=4), size=3)
    with meta.masked(torch.tensor([1, 0, 1], dtype=torch.bool)):
        assert meta.transforms.shape == (1, 2, 2, 2)
