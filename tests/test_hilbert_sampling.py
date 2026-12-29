"""Tests for optional Hilbert patch traversal in ``Sampler``."""

from __future__ import annotations

import pytest
import torch

from splanything.primitives import GaussianPrimitive
from splanything.rendering import Sampler
from splanything.utils.hilbert import hilbert_order


def test_hilbert_order_square_is_permutation_with_adjacent_steps():
    """On a power-of-two grid every consecutive Hilbert cell is a neighbour."""
    order = hilbert_order(8, 8)
    assert torch.equal(torch.sort(order).values, torch.arange(64))
    y, x = torch.div(order, 8, rounding_mode="floor"), order % 8
    steps = (y[1:] - y[:-1]).abs() + (x[1:] - x[:-1]).abs()
    assert steps.max() == 1


@pytest.mark.parametrize("ny,nx", [(1, 7), (7, 1), (6, 10), (60, 34)])
def test_hilbert_order_is_permutation_of_rectangular_grids(ny, nx):
    order = hilbert_order(ny, nx)
    assert order.numel() == ny * nx
    assert torch.equal(torch.sort(order).values, torch.arange(ny * nx))


@pytest.mark.parametrize("max_batch,atol", [(100_000, 3e-3), (4_000, 1e-6), (300, 1e-6)])
def test_rasterize_matches_row_major(max_batch, atol):
    """Hilbert traversal must not materially change the rendered image.

    Grouped patches share a union mask, so a coordinate can pick up tiny
    Gaussian tails from primitives belonging to another patch in its group.
    Which tails leak in depends on the grouping, hence the looser tolerance
    for the large-group case; row-major itself differs from per-patch
    rendering in the same way.
    """
    torch.manual_seed(0)
    p = GaussianPrimitive(size=32)
    ref = Sampler(64, 96, patch_size=16, max_batch=max_batch).rasterize(p)
    other = Sampler(64, 96, patch_size=16, max_batch=max_batch, hilbert=True).rasterize(p)
    assert ref.shape == other.shape == (1, 4, 64, 96)
    torch.testing.assert_close(ref, other, atol=atol, rtol=1e-6)


def test_backward_matches_row_major():
    """Hilbert groups must still accumulate gradients onto full params."""
    grads = []
    for hilbert in (True, False):
        torch.manual_seed(1)
        p = GaussianPrimitive(size=16)
        sampler = Sampler(32, 48, patch_size=16, max_batch=2_000, hilbert=hilbert)
        sampler.rasterize(p).sum().backward()
        grads.append({n: g.clone() for n, g in p.named_grads()})

    assert grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        torch.testing.assert_close(grads[0][name], grads[1][name], atol=1e-4, rtol=1e-4)


def test_groups_cover_every_patch_and_are_compact():
    """Hilbert groups cover the grid and are tighter than row-major strips."""
    torch.manual_seed(0)
    p = GaussianPrimitive(size=300)
    S = 16**2
    base = Sampler(256, 256, patch_size=16)
    ps = torch.full((256,), 16, dtype=torch.long)
    hs = torch.full((256,), 256, dtype=torch.long)
    sums = p.patch_mask(base.co_centers, ps, hs, hs).sum(1)
    kwargs = dict(patch_size=16, max_batch=4 * S * int(sums.max()))
    ref_sampler = Sampler(256, 256, **kwargs)
    hil_sampler = Sampler(256, 256, hilbert=True, **kwargs)

    def groups(s):
        out = []
        for group in s._groups(p):
            g = sorted(set((group.patch_ids // S).tolist()))
            if not out or out[-1] != g:
                out.append(g)
        return out

    def compactness(gs):
        values = []
        for g in gs:
            r = [i // 16 for i in g]
            c = [i % 16 for i in g]
            values.append((max(r) - min(r) + 1) * (max(c) - min(c) + 1) / len(g))
        return sum(values) / len(values)

    ref = groups(ref_sampler)
    ordered = groups(hil_sampler)
    assert sorted(i for g in ordered for i in g) == list(range(256))
    assert compactness(ordered) < compactness(ref)


def test_hilbert_flag_builds_order_without_changing_render():
    torch.manual_seed(2)
    p = GaussianPrimitive(size=12)
    kwargs = dict(H=32, W=32, patch_size=16, max_batch=1_000)
    plain = Sampler(**kwargs)
    assert plain._order == list(range(4))
    hilbert = Sampler(**kwargs, hilbert=True)
    assert isinstance(hilbert._order, list)
    assert sorted(hilbert._order) == list(range(4))
    torch.testing.assert_close(
        plain.rasterize(p), hilbert.rasterize(p), atol=1e-6, rtol=1e-6
    )


def test_set_dimensions_rebuilds_grids_and_order():
    torch.manual_seed(3)
    p = GaussianPrimitive(size=8)
    sampler = Sampler(
        32, 32, patch_size=16, padding=(0, 0, 0, 4), hilbert=True, max_batch=2_000
    )
    assert sampler._order == hilbert_order(2, 3).tolist()

    sampler.set_dimensions(64, 96)
    assert sampler.padded_dims == (64, 100)
    assert sampler.co_patches.shape[0] == 28
    assert sampler._order == hilbert_order(4, 7).tolist()
    assert sampler.rasterize(p).shape == (1, 4, 64, 100)
