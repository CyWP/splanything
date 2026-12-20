"""Tests for batched sampling with per-row primitive masks."""

from __future__ import annotations

import pytest
import torch

from splanything.primitives import GaussianPrimitive, MultiPrimitive, RadialFreqPrimitive
from splanything.rendering import BatchedSampler, Sampler


@pytest.fixture
def device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _samplers(H, W, patch_size, max_batch, device, hilbert=False, batch_size=8):
    kwargs = dict(H=H, W=W, patch_size=patch_size, max_batch=max_batch, device=device)
    return (
        Sampler(**kwargs, hilbert=hilbert),
        BatchedSampler(**kwargs, hilbert=hilbert, batch_size=batch_size),
    )


@pytest.mark.parametrize("hilbert", [False, True])
@pytest.mark.parametrize("batch_size", [1, 4, 8])
def test_render_matches_concatenated(hilbert, batch_size, device):
    torch.manual_seed(0)
    p = GaussianPrimitive(size=40).to(device)
    plain, batched = _samplers(
        64, 96, 16, 20_000, device, hilbert=hilbert, batch_size=batch_size
    )
    ref = plain.rasterize(p)
    out = batched.rasterize(p)
    torch.testing.assert_close(ref, out, atol=3e-3, rtol=1e-6)


def test_backward_matches_concatenated(device):
    grads = []
    for batched in (False, True):
        torch.manual_seed(1)
        p = GaussianPrimitive(size=24).to(device)
        plain, batched_sampler = _samplers(32, 48, 16, 8_000, device)
        sampler = batched_sampler if batched else plain
        sampler.rasterize(p).square().mean().backward()
        grads.append({n: g.clone() for n, g in p.named_grads()})
    for name in grads[0]:
        torch.testing.assert_close(grads[0][name], grads[1][name], atol=1e-5, rtol=1e-5)


def test_fallback_path_for_other_primitives(device):
    """Primitives without a vectorised override use the looping fallback."""
    torch.manual_seed(2)
    p = RadialFreqPrimitive(size=12).to(device)
    plain, batched = _samplers(32, 32, 16, 4_000, device)
    torch.testing.assert_close(
        plain.rasterize(p), batched.rasterize(p), atol=1e-6, rtol=1e-6
    )


def test_fallback_path_for_multi_primitive(device):
    torch.manual_seed(3)
    p = MultiPrimitive(
        {"a": GaussianPrimitive(size=8), "b": RadialFreqPrimitive(size=8)}
    ).to(device)
    plain, batched = _samplers(32, 32, 16, 4_000, device)
    torch.testing.assert_close(
        plain.rasterize(p), batched.rasterize(p), atol=1e-6, rtol=1e-6
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel requires CUDA")
def test_fused_backward_matches_eager(device):
    torch.manual_seed(9)
    p = GaussianPrimitive(size=16).to(device)
    kwargs = dict(H=32, W=48, patch_size=16, max_batch=8_000, device=device)
    grads = []
    for fused in (False, True):
        p.zero_grad(set_to_none=True)
        sampler = BatchedSampler(**kwargs, batch_size=4, fused=fused)
        sampler.rasterize(p).square().mean().backward()
        grads.append({n: g.clone() for n, g in p.named_grads()})
    assert grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        torch.testing.assert_close(
            grads[0][name], grads[1][name], atol=2e-3, rtol=2e-3
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel requires CUDA")
def test_fused_reduction_matches_eager(device):
    torch.manual_seed(6)
    p = GaussianPrimitive(size=40).to(device)
    kwargs = dict(H=64, W=96, patch_size=16, max_batch=20_000, device=device)
    eager = BatchedSampler(**kwargs, batch_size=8).rasterize(p)
    fused = BatchedSampler(**kwargs, batch_size=8, fused=True).rasterize(p)
    torch.testing.assert_close(eager, fused, atol=1e-5, rtol=1e-5)


def test_batch_size_does_not_change_result(device):
    torch.manual_seed(4)
    p = GaussianPrimitive(size=30).to(device)
    _, small = _samplers(64, 64, 16, 10_000, device, batch_size=1)
    _, large = _samplers(64, 64, 16, 10_000, device, batch_size=7)
    torch.testing.assert_close(
        small.rasterize(p), large.rasterize(p), atol=1e-6, rtol=1e-6
    )
