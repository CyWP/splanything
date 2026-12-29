"""Tests for batched sampling with per-row primitive masks."""

from __future__ import annotations

import pytest
import torch
from jaxtyping import Float
from torch import Tensor

from splanything.primitives import (
    CubicFanPrimitive,
    GaussianPrimitive,
    MetaPrimitive,
    MultiPrimitive,
    ParamDef,
    PolygonPrimitive,
    Primitive,
    RadialFreqPrimitive,
    StarPrimitive,
)
from splanything.rendering import BatchedSampler, Sampler
from splanything.rendering.processors import (
    ColorSkewSampleProcessor,
    DistanceSampleProcessor,
    FlexibleSampleProcessor,
    VecSampleProcessor,
)
from splanything.rendering.rasterizers import MultiRasterizer, WeightedRasterizer


@pytest.fixture
def device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _samplers(H, W, patch_size, max_batch, device, hilbert=False, batch_size=8, **kw):
    kwargs = {"H": H, "W": W, "patch_size": patch_size, "max_batch": max_batch, "device": device}
    return (
        Sampler(**kwargs, hilbert=hilbert, **kw),
        BatchedSampler(**kwargs, hilbert=hilbert, batch_size=batch_size, **kw),
    )


def _grads(p: Primitive) -> dict[str, Tensor]:
    """Gradients of a primitive and any nested children, keyed by path."""
    if isinstance(p, MultiPrimitive):
        return {
            f"{key}.{name}": g.clone()
            for key, child in p.primitives.items()
            for name, g in child.named_grads()
        }
    out = {name: g.clone() for name, g in p.named_grads()}
    if isinstance(p, MetaPrimitive):
        out.update(
            {f"child.{name}": g.clone() for name, g in p.primitive.named_grads()}
        )
    return out


class CustomPrimitive(Primitive):
    """Minimal custom primitive following the rank-3 sampling contract."""

    @property
    def default_params(self) -> dict[str, ParamDef]:
        return {
            "centroids": ParamDef(True, True, (2,), 0.5),
            "color": ParamDef(True, True, (3,)),
            "alphas": ParamDef(True, True, None),
        }

    def _sample_rgb(
        self, co: Float[Tensor, "B Nc 2"], **kwargs
    ) -> Float[Tensor, "B Nc Np 3"]:
        B, Nc, _ = co.shape
        color = self.color
        return color[:, None, :, :].expand(B, Nc, -1, -1)

    def _sample_weights(
        self, co: Float[Tensor, "B Nc 2"], **kwargs
    ) -> Float[Tensor, "B Nc Np"]:
        centroids = self.centroids
        alpha = self.alphas
        dists = (co[:, :, None, :] - centroids[:, None, :, :]).norm(dim=-1)
        return torch.exp(-(dists**2) / (2 * 0.05**2)) * alpha[:, None, :]

    @torch.no_grad()
    def _raw_patch_mask(self, centers, patch_sizes, H, W):
        dists = (
            centers[:, None, :] - self._co_transform(self.centroids[0])[None, :, :]
        ).norm(dim=2)
        unit = patch_sizes / torch.minimum(H, W)
        return dists - unit[:, None] < 0.6


def _families():
    return [
        ("gaussian", lambda: GaussianPrimitive(size=16)),
        ("cubic", lambda: CubicFanPrimitive(size=16)),
        ("radial_freq", lambda: RadialFreqPrimitive(size=16)),
        ("star", lambda: StarPrimitive(size=16)),
        ("polygon", lambda: PolygonPrimitive(size=16, n_sides=5)),
        (
            "multi",
            lambda: MultiPrimitive(
                {"a": GaussianPrimitive(size=8), "b": RadialFreqPrimitive(size=8)}
            ),
        ),
        ("meta", lambda: MetaPrimitive(GaussianPrimitive(size=3), size=4)),
        ("custom", lambda: CustomPrimitive(size=16)),
    ]


@pytest.mark.parametrize("name,factory", _families(), ids=[n for n, _ in _families()])
def test_all_primitives_render_and_backward_match_concatenated(name, factory, device):
    """Every primitive family uses the same batched path in both samplers."""
    plain, batched = _samplers(32, 48, 16, 8_000, device, batch_size=4)
    results = []
    grads = []
    for sampler in (plain, batched):
        torch.manual_seed(0)
        p = factory().to(device).requires_grad_(True)
        out = sampler.rasterize(p)
        out.square().mean().backward()
        results.append(out)
        grads.append(_grads(p))
    torch.testing.assert_close(results[0], results[1], atol=2e-3, rtol=1e-4)
    assert set(grads[0]) == set(grads[1])
    for key in grads[0]:
        torch.testing.assert_close(
            grads[0][key], grads[1][key], atol=1e-4, rtol=1e-4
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel requires CUDA")
@pytest.mark.parametrize(
    "factory",
    [
        lambda: GaussianPrimitive(size=40),
        lambda: RadialFreqPrimitive(size=12),
        lambda: GaussianPrimitive(
            size=10,
            sample_processors=[
                DistanceSampleProcessor(FlexibleSampleProcessor(lambda s, p: s))
            ],
        ),
    ],
    ids=["gaussian", "radial_freq", "processor"],
)
def test_fused_reduction_matches_eager(factory, device):
    torch.manual_seed(6)
    p = factory().to(device)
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


@pytest.mark.parametrize(
    "processor",
    [
        None,
        DistanceSampleProcessor(FlexibleSampleProcessor(lambda s, p: s)),
        VecSampleProcessor(FlexibleSampleProcessor(lambda s, p: s)),
        ColorSkewSampleProcessor(torch.tensor([[0.2, 0.4, 0.6]])),
    ],
)
@pytest.mark.parametrize(
    "rasterizer",
    [
        WeightedRasterizer(),
        WeightedRasterizer(top_k=2),
        MultiRasterizer([(WeightedRasterizer(), 0.5), (WeightedRasterizer(), 0.5)]),
    ],
)
def test_processors_and_rasterizers_are_batch_aware(processor, rasterizer, device):
    torch.manual_seed(5)
    if processor is not None and hasattr(processor, "_target_colors"):
        processor._target_colors = processor._target_colors.to(device)
    procs = [] if processor is None else [processor]
    p = GaussianPrimitive(size=10, sample_processors=procs).to(device)
    plain, batched = _samplers(
        32, 48, 16, 8_000, device, batch_size=4, rasterizer=rasterizer
    )
    torch.testing.assert_close(
        plain.rasterize(p), batched.rasterize(p), atol=1e-4, rtol=1e-4
    )


def test_stacked_batched_mask_broadcasts_inner_1d_mask(device):
    """Stacking a 1D mask on a batched frame narrows every row consistently."""
    torch.manual_seed(6)
    p = GaussianPrimitive(size=12).to(device)
    co = torch.rand(2, 5, 2, device=device)
    inner = torch.tensor(
        [True, False, True, True, True, True, True, True, True, True, True, True],
        device=device,
    )
    with (
        p.masked_batched(
            torch.tensor([[0, 1, 2, 0], [6, 7, 8, 9]], device=device),
            torch.tensor(
                [[True, True, True, False], [True, True, True, True]], device=device
            ),
        ),
        p.masked(inner),
    ):
        stacked = p(co)
    with p.masked_batched(
        torch.tensor([[0, 2, 0, 0], [6, 7, 8, 9]], device=device),
        torch.tensor(
            [[True, True, False, False], [True, True, True, True]], device=device
        ),
    ):
        expected = p(co)
    torch.testing.assert_close(stacked.weights, expected.weights, atol=1e-6, rtol=1e-6)
    rasterizer = WeightedRasterizer()
    torch.testing.assert_close(
        rasterizer(stacked), rasterizer(expected), atol=1e-6, rtol=1e-6
    )
