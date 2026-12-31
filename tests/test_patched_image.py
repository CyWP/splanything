"""Tests for PatchSpec, PatchedCoords, and PatchedImage."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from splx.rendering import Sampler
from splx.utils.img import (
    ImageTensor,
    ImgUtils,
    Padding,
    PatchedCoords,
    PatchedImage,
    PatchSpec,
    Size,
)


def _position_image(H: int, W: int, C: int = 4) -> ImageTensor:
    """Image whose pixel values encode (c, h, w) so any misalignment shows up."""
    t = torch.zeros(1, C, H, W)
    for c in range(C):
        for h in range(H):
            for w in range(W):
                t[0, c, h, w] = (c + 1) * 1000 + h * 100 + w
    return ImageTensor(t)


def test_defaults_are_single_patch():
    spec = PatchSpec(Size(12, 20))
    assert spec.patch_size is None
    assert spec.num_patches == 1
    assert spec.patch_shape == Size(12, 20)

    coords = PatchedCoords.from_size((12, 20))
    assert coords.num_patches == 1
    assert coords.side == 12 * 20
    assert coords.co_patches.shape == (1, 12 * 20, 2)
    assert torch.equal(coords.co_centers, torch.tensor([[0.5, 0.5]]))
    assert coords.order == (0,)

    img = _position_image(12, 20)
    pimg = PatchedImage(img)
    assert pimg.coords.spec == spec
    assert pimg.patches.shape == (1, 1, 12 * 20, 4)
    assert torch.equal(pimg.patch(0).image(), img.image())
    assert torch.equal(pimg.assemble().image(), img.image())

    assert Sampler.train_sampler(pimg).coords is pimg.coords
    assert Sampler.train_sampler(img).num_patches == 1


def test_coords_match_img_utils_and_hilbert_order():
    H, W, ps, pad = 20, 30, 8, Padding(2, 3, 1, 4)
    coords = PatchedCoords.from_size(
        (H, W), patch_size=ps, padding=pad, hilbert=True
    )
    ref_co, ref_centers = ImgUtils.get_patches(
        H, W, torch.device("cpu"), patch_size=ps, padding=pad
    )
    assert coords.spec.padded_size == Size(H + 5, W + 5)
    assert torch.equal(coords.co_patches, ref_co)
    assert torch.equal(coords.co_centers, ref_centers)
    assert sorted(coords.order) == list(range(coords.num_patches))
    assert coords.order != tuple(range(coords.num_patches))


def test_patch_alignment_divisible_and_nondivisible():
    for H, W, ps, pad in [
        (16, 24, 8, Padding()),
        (18, 26, 8, Padding()),
        (16, 24, 8, Padding(2, 1, 3, 2)),
    ]:
        img = _position_image(H + pad.vertical, W + pad.horizontal)
        img.padding = pad
        pimg = PatchedImage(img, patch_size=ps)
        coords = pimg.coords
        assert coords.spec.padded_size == img.size
        Hp, Wp = coords.patch_shape
        assert (Hp, Wp) == (ps, ps)
        assert pimg.patches.shape == (1, coords.num_patches, ps * ps, 4)
        ph, pw = coords.padded_size
        pad_h = (ps - ph % ps) % ps
        pad_w = (ps - pw % ps) % ps
        padded = F.pad(
            img.image(), Padding(bottom=pad_h, right=pad_w).to_f_pad(), mode="replicate"
        )

        for pid in range(coords.num_patches):
            pi, pj = pid // coords.grid_size.width, pid % coords.grid_size.width
            y0, x0 = pi * ps, pj * ps
            expected = padded[:, :, y0 : y0 + Hp, x0 : x0 + Wp]
            assert torch.equal(pimg.patch(pid).image(), expected)
        assert torch.equal(pimg.assemble().image(), img.image())


def test_with_image_shares_coords_and_state():
    img = _position_image(16, 24)
    mask = ImageTensor(torch.rand(1, 1, 16, 24))
    target = PatchedImage(img, patch_size=8)
    weight = target.with_image(mask)
    assert weight.coords is target.coords
    assert weight.patch(2).shape == (1, 1, 8, 8)


def test_cache_invalidates_on_image_update():
    img = _position_image(16, 16)
    pimg = PatchedImage(img, patch_size=8)
    first = pimg.patches.clone()
    img.update(torch.zeros(1, 4, 16, 16))
    assert not torch.equal(pimg.patches, first)
    assert torch.equal(pimg.patch(0).image(), torch.zeros(1, 4, 8, 8))


def test_coords_matches():
    a = PatchedCoords.from_size((16, 24), patch_size=8, hilbert=True)
    b = PatchedCoords.from_size((16, 24), patch_size=8, hilbert=True)
    assert a.matches(b)
    assert a.matches(b.to(torch.device("cpu")))
    assert not a.matches(PatchedCoords.from_size((16, 24), patch_size=8, hilbert=False))
    assert not a.matches(PatchedCoords.from_size((16, 24), patch_size=16, hilbert=True))
    assert not a.matches(PatchedCoords.from_size((16, 32), patch_size=8, hilbert=True))
    assert not a.matches("not coords")


def test_sampler_size_and_hilbert_defaults():
    sampler = Sampler(size=Size(16, 24), patch_size=8)
    assert isinstance(sampler.size, Size)
    assert sampler.size == Size(16, 24)
    assert isinstance(sampler.padded_size, Size)
    assert sampler.coords.order != tuple(range(sampler.num_patches))
    sampler.set_dimensions(Size(32, 48))
    assert sampler.size == Size(32, 48)
    assert sampler.padded_size == Size(32, 48)

    with pytest.raises(ValueError, match="Either source"):
        Sampler()
    with pytest.raises(ValueError, match="does not match"):
        Sampler(Size(16, 24), size=Size(8, 8))

    row_major = PatchedCoords.from_size(Size(16, 24), patch_size=8, hilbert=False)
    assert Sampler(row_major).hilbert is False
    assert Sampler(row_major, hilbert=True).hilbert is False


def test_to_moves_image_and_coords():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pimg = PatchedImage(_position_image(16, 16), patch_size=8).to(device)
    assert pimg.image.device == device
    assert pimg.coords.device == device
    assert pimg.patch(0).device == device
