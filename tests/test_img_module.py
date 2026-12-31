"""Tests for the split ``splx.utils.img`` package and its named types."""

import pytest
import torch
import torch.nn.functional as F

from splx.rendering import PatchSpec, Sampler
from splx.utils.img import (
    Axis,
    ConvKernel,
    ConvolvePadMode,
    DistanceMode,
    ImageState,
    ImageTensor,
    ImgUtils,
    Jitter,
    MaskMode,
    Offset,
    Padding,
    PadMode,
    Scale,
    Size,
    Splimage,
)
from splx.utils.img.image import ImageTensor as ImageTensorFromImage
from splx.utils.img.img_utils import ImgUtils as ImgUtilsFromUtils


def test_package_reexports_and_alias():
    assert ImageTensor is ImageTensorFromImage
    assert ImgUtils is ImgUtilsFromUtils
    assert Splimage is ImageTensor
    assert Jitter is Offset


def test_padding_field_order_and_tuple_compatibility():
    p = Padding(top=1, bottom=2, left=3, right=4)
    assert tuple(p) == (1, 2, 3, 4)
    assert p == (1, 2, 3, 4)
    assert (p.top, p.bottom, p.left, p.right) == (1, 2, 3, 4)
    assert p.vertical == 3
    assert p.horizontal == 7
    assert p.to_f_pad() == (3, 4, 1, 2)
    assert Padding.from_f_pad(3, 4, 1, 2) == p
    assert Padding.from_any((1, 2, 3, 4)) == p
    assert Padding.from_any(p) is p


def test_padding_validation_and_helpers():
    with pytest.raises(TypeError):
        Padding(1, 2.5, 3, 4)
    with pytest.raises(ValueError):
        Padding.from_any((1, 2, 3))
    assert Padding.zero().is_zero
    assert Padding.uniform(2, 3) == (2, 2, 3, 3)
    assert Padding(1, 2, 3, 4).composed_with((1, 1, 1, 1)) == (2, 3, 4, 5)
    assert Padding(1, 2, 3, 4).eroded_by((2, 1, 1, 5)) == (0, 1, 2, 0)
    assert Padding(10, 10, 10, 10).clamped(8, 12) == (7, 0, 10, 1)
    assert Padding(1, -1, 2, 3).vertical == 0  # signed padding allowed


def test_size_scale_offset():
    s = Size(8, 12)
    assert (s.height, s.width, s.H, s.W) == (8, 12, 8, 12)
    assert s == (8, 12)
    assert s.numel == 96
    assert s.aspect == 1.5
    assert s.padded(Padding(1, 2, 3, 4)) == (11, 19)
    assert s.scaled(0.5) == (4, 6)
    assert s.scaled(Scale(2.0, 0.5)) == (16, 6)
    assert Size.from_any(8, 12) == s
    assert Size.from_any(s) is s
    with pytest.raises(ValueError):
        Size(-1, 4)
    with pytest.raises(ValueError):
        Size.from_any((8, 12, 4))

    sc = Scale.from_any((0.5, 2.0))
    assert (sc.vertical, sc.horizontal, sc.sy, sc.sx) == (0.5, 2.0, 0.5, 2.0)
    assert not sc.is_uniform
    assert Scale.from_any(0.25).is_uniform
    assert Scale(2.0) == (2.0, 2.0)

    j = Offset.from_any((-1.5, 2.5))
    assert (j.y, j.x, j.dy, j.dx) == (-1.5, 2.5, -1.5, 2.5)
    assert Offset.from_any(0.0).is_zero
    assert Offset(1.0) == (1.0, 1.0)


def test_modes_accept_string_and_enum():
    assert MaskMode("mean") is MaskMode.MEAN
    assert PadMode("replicate") is PadMode.REPLICATE
    assert ConvolvePadMode("same") is ConvolvePadMode.SAME
    assert DistanceMode("MIN_K") is DistanceMode.MIN_K
    assert Axis("H") is Axis.H
    with pytest.raises(ValueError):
        DistanceMode("MINIMUM")

    x = torch.rand(1, 4, 8, 8)
    assert ImgUtils.tensor2mask(x, "A").shape == (1, 1, 8, 8)
    assert ImgUtils.tensor2mask(x, MaskMode.A).shape == (1, 1, 8, 8)
    d1 = ImgUtils.distance_map(torch.tensor([[0.5, 0.5]]), 8, 8, "MIN")
    d2 = ImgUtils.distance_map(torch.tensor([[0.5, 0.5]]), 8, 8, DistanceMode.MIN)
    assert torch.equal(d1, d2)


def test_image_state_resolve_and_transitions():
    s = ImageState.resolve(3, force_rgba=True, as_mask=False, mask_mode="A")
    assert s.forced_alpha and not s.is_mask and s.mask_mode is MaskMode.A
    assert s.with_forced_alpha(False).forced_alpha is False
    assert s.with_mask_mode("mean").mask_mode is MaskMode.MEAN
    assert s.as_mask_tensor().is_mask
    assert ImageState.resolve(3, as_mask=True).is_mask
    assert ImageState.resolve(1).is_mask
    assert not ImageState.resolve(4).forced_alpha

    rgb = ImageTensor(torch.rand(1, 3, 8, 12), mask_mode="A")
    assert rgb.state.forced_alpha and rgb.state.mask_mode is MaskMode.A
    assert rgb.mask("A").shape == (1, 1, 8, 12)
    msk = ImageTensor(torch.rand(1, 1, 8, 12), mask_mode="A", as_mask=True)
    assert msk.state.is_mask
    assert msk.copy().state == msk.state
    assert msk.to(dtype=torch.float64).state == msk.state
    msk.update(torch.rand(1, 4, 8, 12))
    assert msk.state.is_mask and not msk.state.forced_alpha  # as_mask persists
    assert msk.shape == (1, 1, 8, 12)
    with pytest.raises(ValueError, match="requires at least 4 channels"):
        msk.update(torch.rand(1, 3, 8, 12))


def test_imagetensor_size_scale_and_padding():
    img = ImageTensor(torch.rand(1, 4, 8, 12), padding=(0, 0, 0, 0))
    assert img.size == Size(8, 12)
    assert img.logical_size == Size(8, 12)
    assert isinstance(img.padding, Padding)
    assert img.resize(Size(4, 6)).size == Size(4, 6)
    assert img.resize(4, 6).size == Size(4, 6)
    assert img.scale(Scale(2.0, 0.5)).size == Size(16, 6)

    padded = img.pad(Padding(top=1, bottom=2, left=3, right=4))
    assert isinstance(padded.padding, Padding)
    assert padded.padding == (1, 2, 3, 4)
    assert padded.size == Size(11, 19)
    assert padded.logical_size == Size(8, 12)
    eroded = padded.erode(Padding(top=1, bottom=1, left=2, right=3))
    assert eroded.padding == (0, 1, 1, 1)
    assert eroded.size == Size(9, 14)


def test_sampler_uses_padding_and_patch_spec():
    pad = Padding(top=4, bottom=4, left=2, right=6)
    sampler = Sampler(Size(16, 24), patch_size=8, padding=pad)
    assert isinstance(sampler.padding, Padding)
    assert sampler.padding.left == 2 and sampler.padding.right == 6
    assert sampler.padded_dims == (24, 32)
    assert isinstance(sampler.patch_spec, PatchSpec)
    assert sampler.patch_spec.grid_size == Size(3, 4)
    assert sampler.patch_spec.num_patches == 12


def test_conv_kernel_properties_and_factories():
    g = ConvKernel.gaussian(Size(5, 7), 1.5)
    assert (g.depth, g.out_channels, g.in_channels_per_group, g.in_channels) == (
        1,
        1,
        1,
        1,
    )
    assert (g.H, g.W, g.size, g.shape) == (5, 7, Size(5, 7), (1, 1, 5, 7))
    assert g.groups == 1
    assert g.dtype == torch.float32
    assert torch.equal(g.tensor, ImgUtils.gaussian_kernel([5, 7], 1.5))

    kx, ky = ConvKernel.sobel()
    assert kx.shape == (1, 1, 3, 3)
    assert torch.equal(kx.tensor, ConvKernel.sobel_x().tensor)
    assert torch.equal(ky.tensor, ConvKernel.sobel_y().tensor)
    assert ConvKernel.box(3).tensor.sum().item() == pytest.approx(1.0)
    assert ConvKernel.from_array([[1, 0], [0, -1]]).shape == (1, 1, 2, 2)

    dense = g.match_channels(4)
    assert (dense.depth, dense.in_channels, dense.groups) == (4, 4, 1)
    assert dense.shape == (4, 4, 5, 7)
    dw = g.depthwise(4)
    assert (dw.depth, dw.in_channels_per_group, dw.in_channels, dw.groups) == (
        4,
        1,
        4,
        4,
    )
    assert dw.shape == (4, 1, 5, 7)
    with pytest.raises(ValueError):
        dense.match_channels(3)
    with pytest.raises(ValueError):
        ConvKernel(torch.ones(3, 1, 3, 3), groups=2)


def test_conv_kernel_apply_and_imagetensor_integration():
    x = torch.rand(1, 3, 16, 16)
    k = ConvKernel.gaussian(3, 1.0)
    assert torch.equal(
        k.apply(x, match_channels=True),
        ImgUtils.convolve(x, ImgUtils.gaussian_kernel(3, 1.0), match_channels=True),
    )
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    assert torch.equal(
        ConvKernel.sobel_x().depthwise(3).apply(padded, padding="valid"),
        ImgUtils.compute_grad(x)[0],
    )

    img = ImageTensor(x)
    assert torch.equal(
        img.convolve(k, match_channels=True).image(),
        img.blur(3, sigma=1.0).image(),
    )
    assert img.SSIM(img, k).shape == (1, img.C, 16, 16)
    assert k.to(dtype=torch.float64).dtype == torch.float64


def test_sobel_size_and_sigma():
    kx3, ky3 = ConvKernel.sobel()
    assert torch.equal(kx3.tensor, ConvKernel.from_array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).tensor)
    assert torch.equal(ky3.tensor, ConvKernel.from_array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).tensor)

    kx5 = ConvKernel.sobel_x(5)
    assert (kx5.H, kx5.W) == (5, 5)
    assert torch.equal(
        kx5.tensor,
        ConvKernel.from_array(
            [
                [-1, 0, 0, 0, 1],
                [-4, 0, 0, 0, 4],
                [-6, 0, 0, 0, 6],
                [-4, 0, 0, 0, 4],
                [-1, 0, 0, 0, 1],
            ]
        ).tensor,
    )
    assert ConvKernel.sobel_y(Size(5, 3)).shape == (1, 1, 5, 3)
    with pytest.raises(ValueError):
        ConvKernel.sobel_x(4)
    with pytest.raises(ValueError):
        ConvKernel.sobel_y(1)

    # Gaussian sigma smooths the Sobel kernel along both axes.
    smooth = ConvKernel.sobel_x(3, sigma=1.0)
    assert (smooth.H, smooth.W) == (3, 3)
    assert not torch.equal(smooth.tensor, kx3.tensor)
    assert smooth.tensor.sum().item() == pytest.approx(0.0, abs=1e-6)
    # Smoothing suppresses high-frequency response on a checkerboard-like signal.
    x = torch.rand(1, 3, 16, 16)
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    assert torch.equal(
        smooth.depthwise(3).apply(padded, padding="valid"),
        ImgUtils.compute_grad(x, 3, sigma=1.0)[0],
    )
    assert ImageTensor(x).grad_mag(5, sigma=1.0).shape == (1, 1, 16, 16)


def test_input_validation_and_edge_fallbacks():
    co = torch.rand(2, 4, 6)
    patches, centers = ImgUtils.extract_patches(co)
    assert patches.shape == (1, 24, 2)
    assert centers.shape == (1, 2)

    with pytest.raises(ValueError):
        ImgUtils.extract_patches(co, patch_size=0)
    with pytest.raises(ValueError):
        ImgUtils.gaussian_kernel(5, 0.0)
    with pytest.raises(ValueError):
        ImgUtils.gaussian_kernel(0, 1.0)
    with pytest.raises(ValueError):
        ConvKernel.box(0)
    with pytest.raises(ValueError):
        ConvKernel.from_array([])
    with pytest.raises(ValueError):
        ImgUtils.tensor2mask(torch.rand(1, 4, 4, 4), "UNKNOWN")
    with pytest.raises(ValueError):
        ImgUtils.extract_image_patches(torch.rand(1, 4, 8, 8), 4, "bogus")
    assert ImgUtils.ensure_rgb(torch.rand(1, 4, 8, 8)).shape == (1, 3, 8, 8)

