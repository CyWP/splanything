"""Tests for the decorator-based ``Splitter`` API."""

from __future__ import annotations

import torch

from splx.primitives import CubicFanPrimitive, GaussianPrimitive
from splx.primitives.splitters.base import SplitCtx, Splitter, split_param, split_prop


def test_default_splitter_copies_every_parameter():
    """Unregistered parameters are copied unchanged, no name heuristics."""
    p = GaussianPrimitive(size=4, splitter=Splitter())
    before = {name: param.detach().clone() for name, param in p.per_splat_parameters()}
    idx = torch.tensor([True, False, True, False])
    p.split(idx)
    assert len(p) == 6
    for name, orig in before.items():
        assert torch.allclose(p.parameter(name, raw=True)[:4], orig)
        assert torch.allclose(p.parameter(name, raw=True)[4:], orig[idx])


def test_split_prop_cached_once_per_pass_and_split_param_uses_ctx():
    """``@split_prop`` evaluates once per split; ``@split_param`` sees full ctx."""
    calls = {"offset": 0, "alphas": 0}
    seen = {}

    class CustomSplitter(Splitter):
        @split_prop
        def offset(self, ctx: SplitCtx):
            calls["offset"] += 1
            seen["orig_keys"] = set(ctx.orig)
            seen["copy_keys"] = set(ctx.copy)
            seen["mask"] = ctx.mask.clone()
            return torch.full((len(ctx.copy["centroids"]), 2), 0.1)

        @split_param
        def centroids(self, ctx: SplitCtx):
            c = ctx.copy["centroids"]
            return c + self.offset, c - self.offset

        @split_param("alphas")
        def split_alphas(self, ctx: SplitCtx):
            calls["alphas"] += 1
            new = ctx.copy["alphas"] / 2
            return new, new

    s = CustomSplitter()
    p = GaussianPrimitive(size=4, splitter=s)
    c_before = p.centroids[0].detach().clone()
    a_before = p.alphas[0].detach().clone()
    idx = torch.tensor([True, False, True, False])
    p.split(idx)
    assert calls == {"offset": 1, "alphas": 1}
    expected_keys = {n for n, _ in p.per_splat_parameters()}
    assert seen["orig_keys"] == seen["copy_keys"] == expected_keys
    assert torch.equal(seen["mask"], idx)
    assert torch.allclose(p.centroids[0][0], c_before[0] + 0.1)
    assert torch.allclose(p.centroids[0][4], c_before[0] - 0.1)
    assert torch.allclose(p.alphas[0][0], a_before[0] / 2)
    assert torch.allclose(p.alphas[0][4], a_before[0] / 2)


def test_register_param_and_register_prop_override():
    """Instance registration overrides class declarations without subclassing."""
    prop_calls = {"n": 0}

    def custom_offset(ctx: SplitCtx):
        prop_calls["n"] += 1
        return torch.full((len(ctx.copy["centroids"]), 2), 0.25)

    s = Splitter()
    s.register_prop("offset", custom_offset).register_param(
        "centroids", lambda ctx: (ctx.copy["centroids"] + s.offset, ctx.copy["centroids"])
    )
    p = GaussianPrimitive(size=3, splitter=s)
    c_before = p.centroids[0].detach().clone()
    idx = torch.tensor([True, False, False])
    p.split(idx)
    assert prop_calls["n"] == 1
    assert torch.allclose(p.centroids[0][0], c_before[0] + 0.25)
    assert torch.allclose(p.centroids[0][3], c_before[0])


def test_cubic_fan_displacement_scales_with_dominant_range():
    """Cubic fan child centroids are offset by a quarter of the dominant range."""
    torch.manual_seed(0)
    p = CubicFanPrimitive(size=2)
    with torch.no_grad():
        p.centroids.copy_(torch.tensor([[0.5, 0.5], [0.5, 0.5]]))
        p.range_1.copy_(torch.tensor([0.4, 0.1]))
        p.range_2.copy_(torch.tensor([0.1, 0.2]))
        p.thetas.zero_()
    ax_1, ax_2 = p.axes
    r1, r2 = p.range_1[0], p.range_2[0]
    dom = r1 > r2
    expected = (
        torch.where(dom[:, None], ax_1[0] * r1[:, None], ax_2[0] * r2[:, None]) / 4
    )
    idx = torch.tensor([True, True])
    p.split(idx)
    assert torch.allclose(p.centroids[0][:2], 0.5 + expected, atol=1e-6)
    assert torch.allclose(p.centroids[0][2:], 0.5 - expected, atol=1e-6)
