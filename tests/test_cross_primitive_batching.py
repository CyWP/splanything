"""Batched sampling must work for every primitive family, not just Gaussian.

Covers all built-in primitives, a custom primitive with unrelated parameter
names, and the primitives built by the example scripts.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
import torch
from jaxtyping import Bool, Float, Integer
from torch import Tensor

from splx.primitives import (
    CubicFanPrimitive,
    GaussianPrimitive,
    MetaPrimitive,
    MultiPrimitive,
    ParamDef,
    PolygonPrimitive,
    Primitive,
    RadialFreqPrimitive,
    Splat,
    StarPrimitive,
)
from splx.primitives.base import primitive_property
from splx.rendering import BatchedSampler, Sampler
from splx.utils.img import Size


class WeirdPrimitive(Splat):
    """Custom primitive whose per-splat parameters have arbitrary names."""

    @property
    def default_params(self):
        return dict(
            zaphod=ParamDef(True, True, (2,)),
            beeble=ParamDef(True, True, None),
            trillian=ParamDef(True, True, (3,)),
            marvin=ParamDef(True, True, None),
        )

    @primitive_property(per_splat=True, cached=True)
    def scales(self):
        return (self.beeble,)

    @primitive_property(per_splat=True, cached=True)
    def areas(self):
        return self.beeble

    @torch.no_grad()
    def _raw_patch_mask(
        self,
        centers: Float[Tensor, "P 2"],
        patch_sizes: Integer[Tensor, "P"],
        H: Integer[Tensor, "P"],
        W: Integer[Tensor, "P"],
    ) -> Bool[Tensor, "P N"]:
        unit = patch_sizes / torch.minimum(H, W)
        d = (centers[:, None, :] - self.zaphod[0][None, :, :]).norm(dim=2)
        return d - unit[:, None] < 0.05 * self.beeble[0][None, :]

    def _sample_rgb(
        self, co: Float[Tensor, "B Nc 2"], **kwargs
    ) -> Float[Tensor, "B Nc Np 3"]:
        B, Nc, _ = co.shape
        color = self.trillian  # (B, Np, 3)
        return color[:, None, :, :].expand(B, Nc, -1, -1)

    def _sample_weights(
        self, co: Float[Tensor, "B Nc 2"], **kwargs
    ) -> Float[Tensor, "B Nc Np"]:
        d = (co[:, :, None, :] - self.zaphod[:, None, :, :]).norm(dim=-1)
        return torch.exp(-(d**2) / (2 * self.beeble[:, None, :] ** 2 + 1e-8)) * (
            self.marvin[:, None, :]
        )


def factories():
    return [
        ("gaussian", lambda: GaussianPrimitive(size=12)),
        ("cubic_fan", lambda: CubicFanPrimitive(size=12)),
        ("radial_freq", lambda: RadialFreqPrimitive(size=12)),
        ("star", lambda: StarPrimitive(size=12)),
        ("polygon", lambda: PolygonPrimitive(size=12)),
        ("meta", lambda: MetaPrimitive(GaussianPrimitive(size=5), size=8)),
        (
            "multi",
            lambda: MultiPrimitive(
                {"a": GaussianPrimitive(size=6), "b": StarPrimitive(size=6)}
            ),
        ),
        ("weird_names", lambda: WeirdPrimitive(size=12)),
    ]


def collect_grads(p: Primitive) -> dict[str, Tensor]:
    if hasattr(p, "primitives"):
        out = {}
        for name, child in p.primitives.items():
            for key, grad in collect_grads(child).items():
                out[f"{name}.{key}"] = grad
        return out
    return {name: grad.clone() for name, grad in p.named_grads()}


@pytest.mark.parametrize("name,factory", [pytest.param(*f, id=f[0]) for f in factories()])
def test_per_patch_render_matches_batched(name, factory):
    torch.manual_seed(0)
    p = factory()
    kwargs = dict(size=Size(64, 96), patch_size=16, device=p.device)
    with torch.no_grad():
        ref = Sampler(**kwargs).rasterize(p)
        for fused in (False, True):
            out = BatchedSampler(**kwargs, batch_size=4, fused=fused).rasterize(p)
            torch.testing.assert_close(ref, out, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name,factory", [pytest.param(*f, id=f[0]) for f in factories()])
def test_gradients_match_batched(name, factory):
    torch.manual_seed(0)
    p = factory()
    kwargs = dict(size=Size(64, 96), patch_size=16, device=p.device)
    grads = []
    for fused in (False, True):
        p.zero_grad(set_to_none=True)
        BatchedSampler(**kwargs, batch_size=4, fused=fused).rasterize(
            p
        ).square().mean().backward()
        grads.append(collect_grads(p))
    assert grads[0].keys() == grads[1].keys()
    for key in grads[0]:
        torch.testing.assert_close(grads[0][key], grads[1][key], atol=1e-5, rtol=1e-5)


EXAMPLES = ("example_usa_aus", "example_por_cro", "example_nor_bra", "example_bra_hai")
EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="example factories use CUDA")
@pytest.mark.parametrize("module_name", EXAMPLES)
def test_example_primitives_render_per_patch(module_name, monkeypatch):
    monkeypatch.chdir(EXAMPLES_DIR)
    monkeypatch.syspath_prepend(str(EXAMPLES_DIR))
    torch.manual_seed(0)
    module = importlib.import_module(module_name)
    p = module.get_primitive()
    kwargs = dict(size=Size(64, 96), patch_size=16, device=p.device)
    with torch.no_grad():
        ref = Sampler(**kwargs).rasterize(p)
        out = BatchedSampler(**kwargs, batch_size=4, fused=True).rasterize(p)
    torch.testing.assert_close(ref, out, atol=1e-5, rtol=1e-5)
