"""Tests for the per-context cached implicit-mask gather."""

from __future__ import annotations

import torch

from splanything.primitives import GaussianPrimitive
from splanything.primitives.multi import MultiPrimitive


def _mask(size: int) -> torch.Tensor:
    return torch.tensor([i % 3 != 0 for i in range(size)])


def test_masked_access_is_cached_within_context():
    torch.manual_seed(0)
    p = GaussianPrimitive(size=9)
    mask = _mask(9)
    with p.masked(mask):
        first = p.centroids
        assert p.centroids is first  # same gather, not a second nonzero+index
        assert p.color is p.color
        expected = p.centroids  # cache entry, compared below against raw indexing
    with p.unmasked():
        raw = p.centroids
    idx = torch.nonzero(mask).squeeze(1)
    torch.testing.assert_close(first, raw.index_select(0, idx))
    torch.testing.assert_close(first, expected)


def test_nested_and_unmasked_contexts():
    torch.manual_seed(1)
    p = GaussianPrimitive(size=9)
    outer = torch.ones(9, dtype=torch.bool)
    inner = _mask(9)
    with p.masked(outer):
        with p.masked(inner):
            nested = p.centroids
            with p.unmasked():
                assert p.centroids.shape[0] == 9
            assert p.centroids is nested
        assert p.centroids.shape[0] == 9
    assert p.centroids.shape[0] == 9

    idx = torch.nonzero(inner).squeeze(1)
    torch.testing.assert_close(nested, p.centroids.index_select(0, idx))


def test_batched_grads_use_cached_indices():
    torch.manual_seed(2)
    p = GaussianPrimitive(size=9)
    mask = _mask(9)
    with p.masked(mask):
        co = torch.rand(4, 2)
        weights = p.sample_weights(co)
        weights.sum().backward()
        grads = dict(p.batched_grads())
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
