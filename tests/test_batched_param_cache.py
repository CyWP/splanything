"""Tests for the per-context cached implicit-mask gather."""

from __future__ import annotations

import pytest
import torch

from splanything.primitives import (
    GaussianPrimitive,
    primitive_property,
    with_sampling_batch,
    with_sampling_batch_result,
)
from splanything.primitives.multi import MultiPrimitive


def _mask(size: int) -> torch.Tensor:
    return torch.tensor([i % 3 != 0 for i in range(size)])


def test_masked_access_is_cached_within_context():
    torch.manual_seed(0)
    p = GaussianPrimitive(size=9)
    mask = _mask(9)
    with p.masked(mask):
        first = p.centroids
        assert first.shape == (1, 6, 2)
        assert p.centroids is first  # same gather, not a second nonzero+index
        assert p.color is p.color
        expected = p.centroids
    with p.unmasked():
        raw = p.centroids  # still (1, N, 2): unmasked() never changes rank
    idx = torch.nonzero(mask).squeeze(1)
    torch.testing.assert_close(first, raw.index_select(1, idx))
    torch.testing.assert_close(first, expected)


def test_nested_and_unmasked_contexts():
    torch.manual_seed(1)
    p = GaussianPrimitive(size=9)
    outer = torch.ones(9, dtype=torch.bool)
    inner = _mask(9)
    with p.masked(outer):
        with p.masked(inner):
            nested = p.centroids
            assert nested.shape[1] == 6
            with p.unmasked():
                assert p.centroids.shape == (1, 9, 2)
            assert p.centroids is nested
        assert p.centroids.shape[1] == 9
    assert p.centroids.shape == (1, 9, 2)

    idx = torch.nonzero(inner).squeeze(1)
    torch.testing.assert_close(nested, p.centroids.index_select(1, idx))


def test_per_splat_grads_use_cached_indices():
    torch.manual_seed(2)
    p = GaussianPrimitive(size=9)
    mask = _mask(9)
    with p.masked(mask):
        co = torch.rand(1, 4, 2)
        weights = p.sample_weights(co)
        weights.sum().backward()
        grads = dict(p.per_splat_grads())
    full = {n: g.clone() for n, g in p.named_grads()}
    idx = torch.nonzero(mask).squeeze(1)
    for name, grad in grads.items():
        torch.testing.assert_close(grad, full[name].index_select(0, idx))


def test_multi_primitive_masking_still_slices_children():
    torch.manual_seed(3)
    children = {"a": GaussianPrimitive(size=6), "b": GaussianPrimitive(size=6)}
    p = MultiPrimitive(children)
    mask = torch.cat([_mask(6), torch.ones(6, dtype=torch.bool)])
    with p.masked(mask):
        assert len(p.primitives["a"]) == 4
        assert len(p.primitives["b"]) == 6
        assert len(p) == 10


def test_params_always_carry_leading_batch_axis():
    torch.manual_seed(4)
    p = GaussianPrimitive(size=9)
    assert p.centroids.shape == (1, 9, 2)

    mask = _mask(9)
    with p.masked(mask):
        assert p.centroids.shape == (1, 6, 2)

    idx = torch.tensor([[0, 3, 0], [1, 2, 0]])
    valid = torch.tensor([[True, True, False], [True, True, False]])
    with p.masked_batched(idx, valid):
        assert p.centroids.shape == (2, 3, 2)


def test_unmasked_suspends_frames_without_changing_rank():
    p = GaussianPrimitive(size=9)
    mask = _mask(9)
    assert p.centroids.shape == (1, 9, 2)
    with p.masked(mask):
        assert p.centroids.shape == (1, 6, 2)
        with p.unmasked():
            assert p.centroids.shape == (1, 9, 2)
            assert p.areas.shape == (1, 9)
        assert p.centroids.shape == (1, 6, 2)


def test_multi_children_always_carry_leading_axis():
    children = {"a": GaussianPrimitive(size=6), "b": GaussianPrimitive(size=6)}
    p = MultiPrimitive(children)
    assert p.primitives["a"].centroids.shape == (1, 6, 2)
    with p.unmasked():
        assert p.primitives["a"].centroids.shape == (1, 6, 2)
        assert p.primitives["b"].centroids.shape == (1, 6, 2)


def test_primitive_property_caching():
    p = GaussianPrimitive(size=6)
    with p.cache_properties():
        first = p.R
        assert first.shape == (1, 6, 2, 2)
        assert p.R is first
        assert p.areas.shape == (1, 6)
        with p.unmasked():
            assert p.R is first
            assert p.areas.shape == (1, 6)


def test_primitive_property_requires_both_flags():
    with pytest.raises(TypeError):
        primitive_property(per_splat=True)
    with pytest.raises(TypeError):
        primitive_property(cached=True)


def test_primitive_property_rejects_non_methods_and_non_primitive_classes():
    with pytest.raises(TypeError, match="must decorate a method"):
        primitive_property(per_splat=True, cached=True)(42)

    with pytest.raises(RuntimeError) as exc:
        class NotAPrimitive:
            @primitive_property(per_splat=True, cached=True)
            def value(self):
                return 1

    assert isinstance(exc.value.__cause__, TypeError)
    assert "must be declared on a Primitive subclass" in str(exc.value.__cause__)


def test_primitive_property_uncached_and_broadcasted_decorator():
    calls = []

    class Dummy(GaussianPrimitive):
        @primitive_property(per_splat=True, cached=False)
        def doubled(self):
            calls.append(1)
            return self.centroids * 2

        @with_sampling_batch
        def first_centroid(self):
            return self.centroids[:, 0]

        @with_sampling_batch_result
        def flat_centroids(self):
            return self.centroids

    p = Dummy(size=4)
    with p.cache_properties():
        first = p.doubled
        assert first.shape == (1, 4, 2)
        assert p.doubled is not first
        assert len(calls) == 2
    assert p.first_centroid().shape == (1, 2)
    assert p.flat_centroids().shape == (1, 4, 2)


def test_patch_mask_is_unbroadcasted():
    p = GaussianPrimitive(size=4)
    m = p.patch_mask(
        torch.tensor([[0.5, 0.5]]),
        torch.tensor([16]),
        torch.tensor([32]),
        torch.tensor([32]),
    )
    assert m.shape == (1, 4)
