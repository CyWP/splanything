"""Tests for unbatched primitive access and refinement rule evaluation."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from splx.primitives import GaussianPrimitive, MaskStack
from splx.training.refinement.base import FilterRule, SplitRule
from splx.training.refinement.processors import (
    CriterionReduction,
    FlexibleCriterionProcessor,
    MapCriterionProcessor,
)
from splx.training.refinement.rules import (
    BoundsFilter,
    GradSplit,
    IsoSplit,
    MapFilter,
    MapSplit,
    MultiFilterRule,
    MultiSplitRule,
    PrimitiveCeiling,
    PrimitiveFloor,
    ThresholdFilter,
    ThresholdGradFilter,
    ThresholdSplit,
)
from splx.utils.img import ImageTensor


def _prim(n: int = 4) -> GaussianPrimitive:
    p = GaussianPrimitive(n)
    with torch.no_grad():
        p.alphas.copy_(torch.full((n,), 0.9))
        p.sigma_1.copy_(torch.full((n,), 0.1))
        p.sigma_2.copy_(torch.full((n,), 0.1))
    return p


def _map(val: float, B: int = 1) -> ImageTensor:
    return ImageTensor(torch.full((B, 1, 4, 4), val))


def test_unbatched_context_strips_leading_axis_and_restores():
    p = _prim(3)
    with p.unbatched():
        assert p.alphas.shape == (3,)
        assert p.centroids.shape == (3, 2)
        assert p.adjusted_coords.shape == (3, 2)
        assert p.areas.shape == (3,)
        assert all(s.shape == (3,) for s in p.scales)
        with p.unbatched():
            assert p.alphas.shape == (3,)
        assert p.alphas.shape == (3,)
    assert p.alphas.shape == (1, 3)
    assert p.centroids.shape == (1, 3, 2)
    assert p.areas.shape == (1, 3)


def test_unbatched_context_under_mask_and_batched_frame():
    p = _prim(4)
    mask = torch.tensor([True, False, True, False])
    with p.masked(mask), p.unbatched():
        assert p.alphas.shape == (2,)
    with p.masked_batched(
        torch.tensor([[0, 1], [2, 3]]), torch.tensor([[True, True], [True, True]])
    ), p.unbatched():
        with pytest.raises(RuntimeError, match="batched mask frame"):
            _ = p.alphas


def test_unbatched_context_exposes_leaf_gradients():
    p = _prim(3)
    p.parameter("alphas", raw=True).grad = torch.tensor([0.1, 0.2, 0.3])
    with p.unbatched():
        assert p.alphas.grad is not None
        assert p.alphas.grad.shape == (3,)
    assert p.parameter("alphas", raw=True).grad is not None
    assert p.parameter("alphas", raw=True).grad.shape == (3,)


def test_unbatched_context_clears_property_cache():
    p = _prim(3)
    with p.cache_properties(), p.unbatched():
        assert p.adjusted_coords.shape == (3, 2)
    assert p.adjusted_coords.shape == (1, 3, 2)


def test_check_filter_and_standalone_rule_run_unbatched():
    class ShapeCheck(FilterRule):
        def criterion(self, primitive, **kwargs):
            assert primitive.alphas.shape == (len(primitive),)
            return primitive.alphas

        def judge(self, criterion):
            return criterion > 0.5

    p = _prim(3)
    with torch.no_grad():
        p.alphas.copy_(torch.tensor([0.1, 0.9, 0.8]))
    rule = ShapeCheck(interval=1)
    p.add_filter_rule(rule)
    assert torch.equal(p.check_filter().as_leaf(), torch.tensor([False, True, True]))
    rule(p)


def test_threshold_filter_and_split_per_primitive():
    p = _prim(4)
    with torch.no_grad():
        p.alphas.copy_(torch.tensor([0.01, 0.9, 0.01, 0.9]))
    keep = ThresholdFilter("alphas", 0.1, interval=1)(p)
    assert torch.equal(keep, torch.tensor([False, True, False, True]))
    p.add_filter_rule(ThresholdFilter("alphas", 0.1, interval=1))
    assert torch.equal(p.check_filter().as_leaf(), torch.tensor([False, True, False, True]))

    split = ThresholdSplit("areas", 0.01, interval=1)(p)
    assert torch.equal(split, torch.tensor([True, True, True, True]))


def test_threshold_grad_filter_reads_leaf_grads():
    p = _prim(3)
    p.parameter("alphas", raw=True).grad = torch.tensor([0.001, 0.5, 0.002])
    rule = ThresholdGradFilter("alphas", 0.1, interval=1)
    keep = rule(p)
    assert torch.equal(keep, torch.tensor([False, True, False]))


def test_grad_split_weight_by_options():
    p = _prim(2)
    with torch.no_grad():
        p.alphas.copy_(torch.tensor([1.0, 1.0]))
        p.sigma_1.copy_(torch.tensor([0.1, 0.2]))
        p.sigma_2.copy_(torch.tensor([0.1, 0.2]))
    p.parameter("alphas", raw=True).grad = torch.tensor([1.0, 1.0])

    none = GradSplit(threshold=0.0, attr_names=["alphas"], weight_by="none", interval=1)
    extent = GradSplit(
        threshold=0.0, attr_names=["alphas"], weight_by="extent", interval=1
    )
    area = GradSplit(threshold=0.0, attr_names=["alphas"], weight_by="area", interval=1)

    with p.unbatched():
        areas = p.areas
        c_none, c_extent, c_area = (r.criterion(p) for r in (none, extent, area))
    assert torch.allclose(c_none, torch.tensor([1.0, 1.0]))
    assert torch.allclose(c_extent, areas**0.5)
    assert torch.allclose(c_area, areas)

    with pytest.raises(ValueError, match="weight_by"):
        GradSplit(weight_by="invalid")


def test_grad_split_all_grads_branch():
    p = _prim(2)
    p.parameter("alphas", raw=True).grad = torch.tensor([1.0, 2.0])
    rule = GradSplit(threshold=0.0, attr_names=None, interval=1)
    assert torch.allclose(rule.criterion(p), torch.tensor([0.9, 1.8]))


def test_iso_split():
    p = _prim(2)
    with torch.no_grad():
        p.sigma_1.copy_(torch.tensor([0.1, 0.5]))
        p.sigma_2.copy_(torch.tensor([0.1, 0.05]))
    split = IsoSplit(threshold=5.0, interval=1)(p)
    assert torch.equal(split, torch.tensor([False, True]))


def test_bounds_filter_use_areas_culls_one_sided_border():
    p = _prim(2)
    with torch.no_grad():
        p.centroids.copy_(torch.tensor([[0.02, 0.5], [0.5, 0.5]]))
        p.sigma_1.copy_(torch.full((2,), 0.01))
        p.sigma_2.copy_(torch.full((2,), 0.01))
    rule = BoundsFilter(margin=0.05, use_areas=True, interval=1)
    assert torch.equal(rule(p), torch.tensor([False, True]))


def test_map_rules_use_centroids_and_require_single_map():
    p = _prim(2)
    with torch.no_grad():
        p.centroids.copy_(torch.tensor([[0.5, 0.25], [0.5, 0.75]]))
    m = torch.zeros(1, 1, 4, 4)
    m[..., :, 2:] = 1.0
    zero_left = ImageTensor(m)
    assert zero_left.shape == (1, 1, 4, 4)

    proc = MapCriterionProcessor(zero_left)
    assert proc.coords_attr == "centroids"
    with p.unbatched():
        assert torch.allclose(
            proc.apply(p, None, torch.tensor([2.0, 2.0])), torch.tensor([0.0, 2.0])
        )

    assert MapFilter(_map(1.0)).coords_attr == "centroids"
    assert MapSplit(_map(1.0)).coords_attr == "centroids"
    assert PrimitiveCeiling(1, strategy="map", map=_map(1.0)).coords_attr == "centroids"
    assert PrimitiveFloor(3, strategy="map", map=_map(1.0)).coords_attr == "centroids"

    with pytest.raises(ValueError, match="single-image map"):
        MapFilter(_map(1.0, B=2))
    with pytest.raises(ValueError, match="single-image map"):
        MapSplit(_map(1.0, B=2))
    with pytest.raises(ValueError, match="single-image map"):
        MapCriterionProcessor(_map(1.0, B=2))
    with pytest.raises(ValueError, match="single-image map"):
        PrimitiveCeiling(1, strategy="map", map=_map(1.0, B=2))
    with pytest.raises(ValueError, match="single-image map"):
        PrimitiveFloor(3, strategy="map", map=_map(1.0, B=2))


def test_primitive_ceiling_and_floor_map_strategy():
    p = _prim(2)
    with torch.no_grad():
        p.centroids.copy_(torch.tensor([[0.5, 0.25], [0.5, 0.75]]))
    m = torch.zeros(1, 1, 4, 4)
    m[..., :, 2:] = 1.0
    zero_left = ImageTensor(m)

    ceiling = PrimitiveCeiling(1, strategy="map", map=zero_left, interval=1)
    assert torch.equal(ceiling(p), torch.tensor([False, True]))

    floor = PrimitiveFloor(3, strategy="map", map=zero_left, interval=1)
    assert torch.equal(floor(p), torch.tensor([False, True]))


def test_multi_rules_forward_processors_to_children():
    first = ThresholdFilter("alphas", 0.5, interval=1)
    second = ThresholdFilter("alphas", 0.5, interval=1)
    proc = FlexibleCriterionProcessor(lambda c: c * 2)
    multi = MultiFilterRule([first, second], processors=[proc])
    assert all(proc in r.processors for r in multi.rules)

    extra = CriterionReduction("max")
    multi.add_processor(extra)
    assert all(extra in r.processors for r in multi.rules)

    split_a = ThresholdSplit("alphas", 0.5, interval=1)
    split_b = ThresholdSplit("alphas", 0.5, interval=1)
    split_multi = MultiSplitRule([split_a, split_b], processors=[proc])
    assert all(proc in r.processors for r in split_multi.rules)


def test_processor_chain_and_reduction():
    p = _prim(2)
    rule = ThresholdSplit(
        "centroids", 0.5, method="ANY", interval=1, processors=[CriterionReduction("max")]
    )
    with torch.no_grad():
        p.centroids.copy_(torch.tensor([[0.1, 0.2], [0.6, 0.7]]))
    assert torch.equal(rule(p), torch.tensor([False, True]))
