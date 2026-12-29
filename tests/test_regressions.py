"""Regression tests for dormant code paths that previously crashed.

These paths were untested (and unreachable through the standard training
loop), so several NameError/shape bugs survived unnoticed:

* ``GaussianSplitter.split_vals`` used undefined names (``p``, ``param_split``).
* ``FlexibleInitializer.init_param`` referenced ``func`` instead of ``self.func``.
* ``MappedSampleProcessor.process_map`` passed undefined ``distances`` to a
  custom ``proc_fn``; ``process`` also never dropped the batch dim of
  ``mask_sample`` output.
* ``MetaPrimitive.forward`` skipped local-frame culling (all coordinates
  were sampled regardless of the ``inside`` test).

Note: the ``TrainSampler.jitter_target`` regression test was removed when
the ``TrainSampler`` class itself was deleted; target handling moved to
the individual loss functions.
"""

from __future__ import annotations

import pytest
import torch

from splanything.primitives import GaussianPrimitive, RadialFreqPrimitive
from splanything.primitives.initializers.flex import FlexibleInitializer
from splanything.primitives.meta import MetaPrimitive
from splanything.rendering.processors.flex import FlexibleSampleProcessor
from splanything.rendering.processors.mapped import MappedSampleProcessor
from splanything.rendering.sample_output import SampleOutput
from splanything.utils.img import Splimage


@pytest.fixture
def device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# GaussianSplitter (split path)
# --------------------------------------------------------------------------- #


def test_gaussian_split_expands_and_halves_dominant_sigma(device):
    """``GaussianPrimitive.split`` must run without NameError and halve the
    dominant sigma of every split instance (both children)."""
    torch.manual_seed(0)
    p = GaussianPrimitive(size=4).to(device)
    s1, s2 = p.sigma_1[0].detach().clone(), p.sigma_2[0].detach().clone()
    c = p.centroids[0].detach().clone()
    dom1 = s1 > s2
    idx = torch.tensor([True, False, True, False], device=device)
    p.split(idx)
    assert len(p) == 6

    e1 = torch.where(dom1, s1 / 2, s1)
    e2 = torch.where(dom1, s2, s2 / 2)
    split_rows = torch.tensor([0, 2], device=device)  # child 1 at original slots
    new_rows = torch.tensor([4, 5], device=device)  # child 2 appended
    for rows in (split_rows, new_rows):
        assert torch.allclose(p.sigma_1[0][rows], e1[idx])
        assert torch.allclose(p.sigma_2[0][rows], e2[idx])
    # Child centroids are symmetric about the original centroid.
    assert torch.allclose(
        (p.centroids[0][split_rows] + p.centroids[0][new_rows]) / 2, c[idx]
    )


def test_meta_splitter_uses_1d_view(device):
    """MetaSplitter must see 1D per-splat params despite always-on B."""
    from splanything.primitives import MetaPrimitive

    torch.manual_seed(0)
    p = MetaPrimitive(GaussianPrimitive(size=4), size=6).to(device)
    scales_1_before = p.scales_1[0].detach().clone()
    scales_2_before = p.scales_2[0].detach().clone()
    idx = torch.tensor([True, False, True, False, False, False], device=device)
    p.split(idx)
    assert len(p) == 8
    longest = scales_1_before[idx] > scales_2_before[idx]
    expected = scales_1_before.clone()
    expected[idx] = torch.where(
        longest, scales_1_before[idx] / 2, scales_1_before[idx]
    )
    assert torch.allclose(p.scales_1[0][:6], expected)


# --------------------------------------------------------------------------- #
# FlexibleInitializer
# --------------------------------------------------------------------------- #


def test_flexible_initializer_uses_wrapped_callable():
    """``FlexibleInitializer`` must delegate to its callable (not crash on
    an undefined ``func``)."""
    calls = []

    def make(name, shape):
        calls.append((name, tuple(shape)))
        return torch.full(shape, 0.5)

    p = RadialFreqPrimitive(size=3, initializers=FlexibleInitializer(make))
    assert ("alphas", (3,)) in calls
    assert torch.allclose(p.alphas, torch.full((3,), 0.5))
    assert torch.allclose(p.centroids, torch.full((3, 2), 0.5))


# --------------------------------------------------------------------------- #
# MappedSampleProcessor
# --------------------------------------------------------------------------- #


def test_mapped_sample_processor_proc_fn_receives_sampled_vals():
    """``process_map`` must pass the sampled map values to ``proc_fn``."""
    mp = Splimage(torch.full((1, 1, 8, 8), 0.5))
    prim = RadialFreqPrimitive(size=3)
    seen = {}

    def proc_fn(sample, primitive, sampled_vals):
        seen["vals"] = sampled_vals
        return SampleOutput(rgb=sample.rgb, weights=sample.weights * 2.0, co=sample.co)

    proc = MappedSampleProcessor(FlexibleSampleProcessor(lambda s, p: s), mp, proc_fn)
    sample = SampleOutput(
        rgb=torch.rand(1, 4, 3, 3),
        weights=torch.rand(1, 4, 3),
        co=torch.rand(1, 4, 2),
    )
    out = proc(sample, prim)
    # `adjusted_coords` is a per-splat property with leading sampling axis.
    assert seen["vals"].shape == (1, 3)
    assert torch.allclose(seen["vals"], torch.full((1, 3), 0.5))
    assert torch.allclose(out.weights, sample.weights * 2.0)


# --------------------------------------------------------------------------- #
# MetaPrimitive.forward local-frame culling
# --------------------------------------------------------------------------- #


def test_meta_forward_zeroes_outside_local_frame(device):
    """Coordinates outside a meta splat's local frame must contribute zero.

    The child is configured with sigma large enough that its weight is
    non-negligible everywhere — so a zero weight at the far coordinate can
    only come from the culling itself."""
    child = RadialFreqPrimitive(size=1).to(device)
    meta = MetaPrimitive(child, size=1, modify_rotation=False).to(device)
    with torch.no_grad():
        meta.centroids.copy_(torch.tensor([[0.5, 0.5]], device=device))
        meta.scales_1.copy_(torch.tensor([0.2], device=device))
        meta.scales_2.copy_(torch.tensor([0.2], device=device))
        child.centroids.copy_(torch.tensor([[0.5, 0.5]], device=device))
        child.sigma.copy_(torch.tensor([10.0], device=device))
        child.floor.copy_(torch.tensor([4.0], device=device))
        child.alphas.copy_(torch.tensor([0.9], device=device))

    co = torch.tensor([[0.5, 0.5], [0.05, 0.05]], device=device)
    out = meta(co.unsqueeze(0))
    assert out.weights[0, 0].abs().sum() > 0  # inside frame: child sampled
    assert out.weights[0, 1].abs().sum() == 0  # outside frame: culled
    assert out.rgb[0, 1].abs().sum() == 0
