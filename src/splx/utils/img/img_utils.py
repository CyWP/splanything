"""Static image processing utilities for tensor operations."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float
from PIL import Image
from torch import Tensor

from .conv import ConvKernel
from .types import (
    Axis,
    AxisArg,
    ConvolvePadMode,
    ConvolvePadModeArg,
    DistanceMode,
    DistanceModeArg,
    MaskMode,
    MaskModeArg,
    Offset,
    Padding,
    PadMode,
    PadModeArg,
    Size,
)


class ImgUtils:
    """Image processing utilities for tensor operations.

    Static methods for converting between image and tensor formats,
    patch extraction/assembly, Gaussian kernels, and SSIM computation.
    """

    @staticmethod
    def img2tensor(
        img: Float[Tensor, "B H W C"],
    ) -> Float[Tensor, "B C H W"]:
        """Convert [0,1] HWC image to CHW tensor.

        Args:
            img: Image tensor (B, H, W, C) in [0, 1].

        Returns:
            Tensor (B, C, H, W) in [0, 1].
        """
        return img.permute(0, 3, 1, 2)

    @staticmethod
    def tensor2img(
        x: Float[Tensor, "B C H W"],
        clamp: bool = True,
    ) -> Float[Tensor, "B H W C"]:
        """Convert [0,1] CHW tensor to HWC image.

        Args:
            x: Tensor (B, C, H, W) in [0, 1].
            clamp: Clamp output values to [0, 1].

        Returns:
            Image (B, H, W, C) in [0, 1].
        """
        img = x.permute(0, 2, 3, 1)
        if clamp:
            img = img.clamp(0, 1)
        return img

    @staticmethod
    def tensor2pil(
        x: Float[Tensor, "B C H W"],
    ) -> Image.Image | list[Image.Image]:
        """Convert tensor to PIL Image.

        Args:
            x: Tensor (B, C, H, W) in [0, 1].

        Returns:
            PIL Image as uint8 [0, 255].
        """
        B, C, _, _ = x.shape
        mode = "RGB" if C == 3 else "RGBA"
        img = ImgUtils.tensor2img(x, clamp=True)
        img_np = (img.cpu().numpy() * 255).astype(np.uint8)
        imgs = []
        for i in range(B):
            imgs.append(Image.fromarray(img_np[i], mode=mode))
        if B == 1:
            return imgs[0]
        return imgs

    @staticmethod
    def pil2tensor(
        img: Image.Image | Sequence[Image.Image],
    ) -> Float[Tensor, "B C H W"]:
        """Convert PIL Image to tensor.

        Args:
            img: PIL Image or sequence of PIL Images as uint8 [0, 255].

        Returns:
            Tensor (B, C, H, W) in [0, 1].
        """
        if isinstance(img, Image.Image):
            imgs = [img]
        else:
            imgs = list(img)
        arrs = [np.asarray(im.convert("RGBA")) for im in imgs]
        stacked = np.stack(arrs, axis=0)
        return torch.from_numpy(stacked).permute(0, 3, 1, 2).float() / 255.0

    @staticmethod
    def pil2mask(
        img: Image.Image | Sequence[Image.Image],
        mode: MaskModeArg = MaskMode.MEAN,
    ) -> Float[Tensor, "B 1 H W"]:
        """Convert PIL image(s) to a single-channel mask.

        Args:
            img: PIL Image or sequence of PIL Images.
            mode: Reduction mode for :meth:`tensor2mask`.

        Returns:
            Mask tensor (B, 1, H, W).
        """
        return ImgUtils.tensor2mask(ImgUtils.pil2tensor(img), mode=mode)

    @staticmethod
    def tensor2mask(
        x: Float[Tensor, "B C H W"],
        mode: MaskModeArg = MaskMode.MEAN,
    ) -> Float[Tensor, "B 1 H W"]:
        """Reduce a multi-channel image tensor to a single-channel mask.

        Args:
            x: Image tensor (B, C, H, W).
            mode: Reduction mode. One of:
                - "R", "G", "B", "A": select the corresponding channel.
                - "RGB": mean of the first 3 channels (R, G, B). Useful when
                  an alpha channel was artificially added (e.g. ``=1``) and
                  should not dilute the color average.
                - "mean": mean across **all** channels.

        Returns:
            Single-channel mask (B, 1, H, W).

        Raises:
            ValueError: If mode is not one of "R", "G", "B", "A", "RGB", "mean".
        """
        mode = MaskMode(mode)
        channel_map = {
            MaskMode.R: 0,
            MaskMode.G: 1,
            MaskMode.B: 2,
            MaskMode.A: 3,
        }
        if mode is MaskMode.MEAN:
            return x.mean(dim=1, keepdim=True)
        if mode is MaskMode.RGB:
            if x.shape[1] < 3:
                raise ValueError(
                    f"'RGB' mode requires at least 3 channels, got {x.shape[1]}."
                )
            return x[:, :3].mean(dim=1, keepdim=True)
        idx = channel_map[mode]
        if idx >= x.shape[1]:
            raise ValueError(
                f"Mode '{mode.value}' requires at least {idx + 1} channels, "
                f"got {x.shape[1]}."
            )
        return x[:, idx : idx + 1, :, :]

    @staticmethod
    def resize(
        img: Float[Tensor, "B C H W"],
        H: int | Size | tuple[int, int],
        W: int | None = None,
        mode: str = "bilinear",
        align_corners: bool | None = None,
        antialias: bool = False,
    ) -> Float[Tensor, "B C H W"]:
        """Resize image tensor to target height and width.

        Args:
            img: Input image (B, C, H_in, W_in).
            H: Target height, or a ``Size`` / ``(H, W)`` pair (then *W* is omitted).
            W: Target width, when *H* is an int.
            mode: Interpolation mode for F.interpolate (default "bilinear").
            align_corners: Optional align_corners argument.
            antialias: Apply antialiasing on downscaling.

        Returns:
            Resized image (B, C, H, W).

        Notes:
            - Requires batch dimension; never squeezes.
            - align_corners is ignored for "nearest" and "area" modes.
        """
        size = Size.from_any(H, W)
        if size.height < 1 or size.width < 1:
            raise ValueError(f"Target size must be positive, got {size}.")

        kwargs = {"antialias": antialias}
        if mode not in ("nearest", "area"):
            kwargs["align_corners"] = align_corners

        return F.interpolate(img, size=tuple(size), mode=mode, **kwargs)

    @staticmethod
    @torch.no_grad()
    def ensure_rgba(img: Float[Tensor, "B C H W"]) -> Float[Tensor, "B 4 H W"]:
        """Ensure image has 4 channels (RGBA).

        Args:
            img: Input tensor (B, C, H, W).

        Returns:
            RGBA tensor (B, 4, H, W).
        """
        B, C, H, W = img.shape
        if C == 4:
            return img
        elif C == 3:
            return torch.cat(
                [img, torch.ones((B, 1, H, W), device=img.device, dtype=img.dtype)],
                dim=1,
            )
        elif C == 1:
            return torch.cat(
                [
                    img.repeat(1, 3, 1, 1),
                    torch.ones((B, 1, H, W), device=img.device, dtype=img.dtype),
                ],
                dim=1,
            )
        else:
            raise ValueError(
                f"Cannot recognize image format for tensor with shape {img.shape}"
            )

    @staticmethod
    @torch.no_grad()
    def ensure_rgb(img: Float[Tensor, "B C H W"]) -> Float[Tensor, "B 3 H W"]:
        """Ensure image has 3 channels (RGB).

        Args:
            img: Input tensor (B, C, H, W).

        Returns:
            RGB tensor (B, 3, H, W).
        """
        _, C, _, _ = img.shape
        if C == 3:
            return img
        elif C == 4:
            return img[:, :3] * img[:, 3].unsqueeze(1)
        elif C == 1:
            return img.repeat(1, 3, 1, 1)
        else:
            raise ValueError(
                f"Cannot recognize image format for tensor with shape {img.shape}"
            )

    @staticmethod
    @torch.no_grad()
    def gen_px_coords(
        H: int,
        W: int,
        device: torch.device,
        padding: Padding | tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> Float[Tensor, 2 (H+pt+pb) (W+pl+pr)]:
        """Generate normalized pixel coordinates.

        Both axes independently fill ``[0, 1]`` so each pixel center lies
        at ``(i + 0.5) / dim``. Padding is applied **outward** — the
        returned grid has shape ``(2, H + pt + pb, W + pl + pr)``.

        Args:
            H: Image height (unpadded frame).
            W: Image width (unpadded frame).
            device: Target device.
            padding: Outward padding (top, bottom, left, right).

        Returns:
            Coordinates tensor ``(2, H + pt + pb, W + pl + pr)``.
        """
        p = Padding.from_any(padding)
        y_start, y_end = 0.5 / H, 1.0 - 0.5 / H
        x_start, x_end = 0.5 / W, 1.0 - 0.5 / W

        co = torch.stack(
            torch.meshgrid(
                torch.linspace(y_start, y_end, H, device=device),
                torch.linspace(x_start, x_end, W, device=device),
                indexing="ij",
            ),
            dim=0,
        )
        return ImgUtils.coords_pad(co, padding=p)

    @staticmethod
    def extract_patches(
        co: Float[Tensor, "C H W"], patch_size: int | None = None
    ) -> tuple[Float[Tensor, "P S C"], Float[Tensor, "P C"]]:
        """Extract patches from coordinate grid.

        Args:
            co: Coordinate tensor (C, H, W).
            patch_size: Size of patches to extract.

        Returns:
            Tuple of (patches, centers):
                - patches: (P, S, C) where P=num_patches, S=patch_size^2
                - centers: (P, C)
        """
        if patch_size is not None and patch_size < 1:
            raise ValueError("Patch size must be strictly positive integer.")
        C, H, W = co.shape
        if patch_size is None or all(patch_size > d for d in [H, W]):
            patches = co.permute(1, 2, 0).reshape(1, H * W, C)  # [1, S, C]
            centers = torch.tensor(
                [0.5, 0.5], device=co.device, dtype=co.dtype
            ).unsqueeze(0)
            return patches, centers
        S = patch_size**2
        pad_H = (patch_size - (H % patch_size)) % patch_size
        pad_W = (patch_size - (W % patch_size)) % patch_size
        co = ImgUtils.coords_pad(co, padding=Padding(bottom=pad_H, right=pad_W))
        patches = (
            F.unfold(
                co.unsqueeze(0),
                kernel_size=patch_size,
                stride=patch_size,
            )
            .reshape(C, S, -1)
            .permute(2, 1, 0)
        )  # [P, S, C]
        centers = patches.mean(dim=1)
        return patches, centers

    @staticmethod
    def get_patches(
        H: int,
        W: int,
        device: torch.device,
        patch_size: int | None = None,
        padding: Padding | tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> tuple[Float[Tensor, "P S 2"], Float[Tensor, "P 2"]]:
        """Get patches for image dimensions.

        Args:
            H: Image height.
            W: Image width.
            device: Target device.
            patch_size: Optional patch size.
            padding: Outward padding (top, bottom, left, right).

        Returns:
            Tuple of (patches, centers).
        """
        return ImgUtils.extract_patches(
            ImgUtils.gen_px_coords(H, W, device, padding=padding),
            patch_size,
        )

    @staticmethod
    def extract_image_patches(
        img: Float[Tensor, "B C H W"],
        patch_size: int | None,
        padding_mode: PadModeArg = "replicate",
        jitter: Offset | tuple[float, float] | None = None,
    ) -> Float[Tensor, "B P S C"]:
        """Extract image patches matching the layout of get_patches coordinates.

        Pads the image so H and W are divisible by patch_size, then extracts
        non-overlapping square patches using im2col/unfold.

        Args:
            img: Input image (B, C, H, W).
            patch_size: Size of square patches. If None or larger than both H and W,
                returns a single patch containing all H*W pixels.
            padding_mode: Padding mode for F.pad (default "replicate").
            jitter: Optional sub-pixel shift ``(shift_H, shift_W)`` in
                pixels applied to the image before patch extraction. The
                shift is performed via bilinear sampling so fractional
                values are supported. Out-of-bounds regions are filled
                according to *padding_mode*.

        Returns:
            Image patches (B, P, S, C). S is patch_size**2 normally, or H*W in
            the single-patch fallback.

        Notes:
            - Patch ordering matches ImgUtils.get_patches row-major layout.
            - Fallback behavior matches ImgUtils.extract_patches exactly.
            - Never squeezes batch dimension.
        """
        if patch_size is not None and patch_size < 1:
            raise ValueError("Patch size must be strictly positive integer.")
        pad_mode = PadMode(padding_mode).value

        if jitter is not None:
            j = Offset.from_any(jitter)
            if not j.is_zero:
                B, C, H, W = img.shape
                theta = torch.tensor(
                    [[[1.0, 0.0, 2.0 * j.x / W], [0.0, 1.0, -2.0 * j.y / H]]],
                    device=img.device,
                    dtype=img.dtype,
                ).expand(B, -1, -1)
                grid = F.affine_grid(theta, img.size(), align_corners=False)
                img = F.grid_sample(
                    img,
                    grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=False,
                )

        B, C, H, W = img.shape

        # Fallback: matches extract_patches when patch_size is None or > H and > W
        if patch_size is None or (patch_size > H and patch_size > W):
            return img.permute(0, 2, 3, 1).reshape(B, 1, H * W, C)  # (B, 1, H*W, C)

        S = patch_size * patch_size
        pad_H = (patch_size - (H % patch_size)) % patch_size
        pad_W = (patch_size - (W % patch_size)) % patch_size

        # F.pad order: (left, right, top, bottom) — pad only right/bottom
        padded = F.pad(
            img, Padding(bottom=pad_H, right=pad_W).to_f_pad(), mode=pad_mode
        )  # (B, C, H+pad_H, W+pad_W)

        patches = F.unfold(
            padded, kernel_size=patch_size, stride=patch_size
        )  # (B, C*S, P)
        patches = patches.view(B, C, S, -1).permute(0, 3, 2, 1)  # (B, P, S, C)
        return patches

    @staticmethod
    def coords_pad(
        co: Float[Tensor, "C H W"],
        padding: Padding | tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> Float[Tensor, C (H+pad_top+pad_bottom) (W+pad_left+pad_right)]:
        """Extend a normalized coordinate grid outward by padding.

        Padded rows/columns continue the original grid, extrapolated
        from the edge step.

        Args:
            co: Coordinate grid (2, H, W) from :meth:`gen_px_coords`.
            padding: Outward padding (top, bottom, left, right).

        Returns:
            Coordinate grid (2, H + pt + pb, W + pl + pr).
        """
        p = Padding.from_any(padding)
        if p.is_zero:
            return co
        _, H, W = co.shape
        y_coords = co[0, :, 0]
        x_coords = co[1, 0, :]
        y_step = (
            y_coords[1] - y_coords[0]
            if H > 1
            else torch.tensor(1.0 / H, device=co.device, dtype=co.dtype)
        )
        x_step = (
            x_coords[1] - x_coords[0]
            if W > 1
            else torch.tensor(1.0 / W, device=co.device, dtype=co.dtype)
        )
        y_extra_top = (
            (
                y_coords[0]
                - torch.arange(1, p.top + 1, device=co.device, dtype=co.dtype)
                * y_step
            ).flip(0)
            if p.top > 0
            else torch.empty((0,), device=co.device, dtype=co.dtype)
        )
        y_extra_bottom = (
            (
                y_coords[-1]
                + torch.arange(1, p.bottom + 1, device=co.device, dtype=co.dtype)
                * y_step
            )
            if p.bottom > 0
            else torch.empty((0,), device=co.device, dtype=co.dtype)
        )
        x_extra_left = (
            (
                x_coords[0]
                - torch.arange(1, p.left + 1, device=co.device, dtype=co.dtype)
                * x_step
            ).flip(0)
            if p.left > 0
            else torch.empty((0,), device=co.device, dtype=co.dtype)
        )
        x_extra_right = (
            (
                x_coords[-1]
                + torch.arange(1, p.right + 1, device=co.device, dtype=co.dtype)
                * x_step
            )
            if p.right > 0
            else torch.empty((0,), device=co.device, dtype=co.dtype)
        )
        y_full = torch.cat([y_extra_top, y_coords, y_extra_bottom], dim=0)
        x_full = torch.cat([x_extra_left, x_coords, x_extra_right], dim=0)
        yy, xx = torch.meshgrid(y_full, x_full, indexing="ij")
        return torch.stack([yy, xx], dim=0)

    @staticmethod
    def assemble_patches(
        sampled_patches: Float[Tensor, "P S C"],
        H: int | None = None,
        W: int | None = None,
    ) -> Float[Tensor, "B C H W"]:
        """Assemble sampled patches into full image.

        Args:
            sampled_patches: Sampled patches (P, S, C) where S=patch_size^2.
            H: Output height.
            W: Output width.

        Returns:
            Assembled image (B, C, H, W).
        """
        H, W = Size.from_any(H, W)
        P, S, C = sampled_patches.shape
        patch_size = int(S**0.5)
        # Single-patch fallback (extract_image_patches returns S = H*W when
        # patch_size > H and > W; S is then not necessarily a perfect square,
        # so F.fold cannot reconstruct it). Reshape directly.
        if P == 1 and patch_size * patch_size != S:
            if H is None or W is None:
                raise ValueError(
                    "assemble_patches needs H, W for the single-patch fallback."
                )
            if S != H * W:
                raise ValueError(
                    f"single-patch fallback expects S == H*W, got S={S}, H*W={H * W}."
                )
            return sampled_patches.permute(2, 1, 0).reshape(1, C, H, W)  # (1, C, H, W)
        patches_H = math.ceil(H / patch_size)
        patches_W = math.ceil(W / patch_size)
        output_H = patch_size * patches_H
        output_W = patch_size * patches_W
        # if output_H * output_W != P:
        #     raise Exception(f"patches do not match image output size.")
        folded = F.fold(
            sampled_patches.permute(2, 1, 0).reshape(1, C * S, P),
            output_size=(output_H, output_W),
            kernel_size=patch_size,
            stride=patch_size,
        )
        return folded[:, :, :H, :W]

    @staticmethod
    @torch.no_grad()
    def gaussian_kernel(
        kernel_size: int | Size | Sequence[int],
        sigma: float | Sequence[float],
    ) -> Float[Tensor, "1 1 KH KW"]:
        """Generate 2D Gaussian kernel.

        Args:
            kernel_size: Kernel size (int, ``Size(kH, kW)``, or 1/2-element sequence).
            sigma: Standard deviation (float or 1/2-element sequence).

        Returns:
            Gaussian kernel (1, 1, KH, KW).
        """
        return ConvKernel.gaussian(kernel_size, sigma).tensor

    @staticmethod
    def convolve(
        img: Float[Tensor, "B C H W"],
        kernel: ConvKernel | Float[Tensor, "C G KH KW"],
        match_channels: bool = False,
        stride: int | Size | tuple[int, int] = 1,
        padding: ConvolvePadModeArg = ConvolvePadMode.SAME,
    ) -> Float[Tensor, "B C H W"]:
        """Convolve image with kernel.

        Args:
            img: Input image (B, C, H, W).
            kernel: :class:`ConvKernel` or raw tensor ``(C_out, C_in/groups, KH, KW)``.
            match_channels: If True, expand a single-filter kernel to match
                the image's input channels.
            stride: Convolution stride (int or ``(stride_H, stride_W)``).
            padding: Padding mode ("same" or "valid").

        Returns:
            Convolved output (B, C, H, W).
        """
        k = kernel if isinstance(kernel, ConvKernel) else ConvKernel(kernel)
        return k.apply(
            img, padding=padding, stride=stride, match_channels=match_channels
        )

    @staticmethod
    def SSIM(
        img1: Float[Tensor, "B C H W"],
        img2: Float[Tensor, "B C H W"],
        kernel: ConvKernel | Float[Tensor, "1 1 KH KW"],
        eps1: float = 0.0004,
        eps2: float = 0.0036,
    ) -> Float[Tensor, "B C H W"]:
        """Compute Structural Similarity Index (SSIM).

        Args:
            img1: First image (B, C, H, W).
            img2: Second image (B, C, H, W).
            kernel: Gaussian kernel (1, 1, KH, KW).
            eps1: Stability constant for means.
            eps2: Stability constant for variances.

        Returns:
            SSIM map (B, C, H, W) with values in [-1, 1].
        """
        mux = ImgUtils.convolve(img1, kernel, match_channels=True)
        muy = ImgUtils.convolve(img2, kernel, match_channels=True)
        mu2x = mux**2
        mu2y = muy**2
        sig2x = ImgUtils.convolve(img1**2, kernel, match_channels=True) ** 2 - mu2x
        sig2y = ImgUtils.convolve(img2**2, kernel, match_channels=True) ** 2 - mu2y
        sigxy = (
            ImgUtils.convolve(img1 * img2, kernel, match_channels=True) ** 2 - mux * muy
        )
        return (
            (2 * mux * muy + eps1)
            * (sigxy + eps2)
            / ((mu2x + mu2y + eps2) * (sig2x + sig2y + eps2))
        )

    @staticmethod
    def load_image(path: str, mode: str = "RGBA") -> Float[Tensor, "B C H W"]:
        """Load image from path as tensor.

        Args:
            path: Path to image file (PNG, JPG, etc.).
            mode: Color mode for PIL Image ("RGBA", "RGB", "L", etc.).

        Returns:
            Image tensor (B, C, H, W) with values in [0, 1].
        """
        img = Image.open(path).convert(mode)
        arr = np.array(img).astype(np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0).permute(0, 3, 1, 2)

    @staticmethod
    def img2mask(
        img: Float[Tensor, "B C H W"], min: float = -1.0, max: float = 1.0
    ) -> Float[Tensor, "B 1 H W"]:
        """Reduce an image tensor to a single-channel mask via channel mean.

        Maps the channel mean from ``[min, max]`` to ``[0, 1]``.

        Args:
            img: Image tensor (B, C, H, W).
            min: Lower input bound mapped to 0.
            max: Upper input bound mapped to 1.

        Returns:
            out: Mask tensor (B, 1, H, W). Values outside ``[min, max]``
            extrapolate beyond [0, 1].
        """
        return (img.mean(dim=1).unsqueeze(1) - min) / (max - min)

    @staticmethod
    def load_mask(path: str) -> Float[Tensor, "B 1 H W"]:
        """Load an image file as a single-channel mask.

        Args:
            path: Path to image file.

        Returns:
            Mask tensor (B, 1, H, W).
        """
        return ImgUtils.img2mask(ImgUtils.load_image(path, mode="RGBA"))

    @staticmethod
    def same_size(*imgs: Float[Tensor, "B C H W"]) -> bool:
        """Check whether multiple image tensors share the same H and W.

        Args:
            *imgs: Image tensors (B, C, H, W).

        Returns:
            True if all images have matching H and W.

        Raises:
            ValueError: If fewer than two images are provided.
        """
        if len(imgs) <= 1:
            raise ValueError(
                f"Function requires a minimum of 2 images to compare. Provided {len(imgs)}."
            )
        ref = imgs[0].shape[-2:]
        for i in imgs[1:]:
            if i.shape[-2:] != ref:
                return False
        return True

    @staticmethod
    def uv_sample(
        img: Float[Tensor, "B C H W"],
        uv_co: Float[Tensor, "N 2"],
        padding: Padding | tuple[int, int, int, int] = (0, 0, 0, 0),
    ) -> Float[Tensor, "B N C"]:
        """Bilinearly sample an image at normalized pixel-center coordinates.

        Each axis independently fills ``[0, 1]``, and the pixel index for
        UV ``u`` is ``u * D - 0.5`` where ``D`` is the axis size.

        UVs outside ``[0, 1]`` (e.g. centroids that have drifted past the
        image frame after a split) are clamped to the nearest edge pixel
        via the fractional weights, so they return a valid sample rather
        than extrapolating.

        Implicit padding is treated as already baked into the image:
        ``padding`` (top, bottom, left, right) shifts UV ``[0, 1]`` to the
        logical (unpadded) frame so coordinates falling inside the padded
        border correctly sample those border pixels.

        Args:
            img: Image tensor (B, C, H, W).
            uv_co: Normalized coordinates (N, 2) in pixel-center convention,
                typically produced by :meth:`gen_px_coords` or by
                ``primitive.centroid_coordinates``.
            padding: Implicit padding (top, bottom, left, right) already
                present in ``img``. UV ``[0, 1]`` maps to the logical
                frame; values outside that range sample the padding.

        Returns:
            Sampled values (B, N, C).
        """
        B, C, H, W = img.shape
        N = uv_co.shape[0]

        p = Padding.from_any(padding)
        H_logical = H - p.vertical
        W_logical = W - p.horizontal
        if H_logical < 1 or W_logical < 1:
            raise ValueError(
                f"Padding {padding} leaves no logical image (got "
                f"H_logical={H_logical}, W_logical={W_logical} from "
                f"img shape {(B, C, H, W)})."
            )

        y = uv_co[:, 0] * H_logical - 0.5 + p.top
        x = uv_co[:, 1] * W_logical - 0.5 + p.left

        x0 = x.floor().long().clamp(0, W - 1)
        y0 = y.floor().long().clamp(0, H - 1)
        x1 = (x0 + 1).clamp(0, W - 1)
        y1 = (y0 + 1).clamp(0, H - 1)

        # Clamp fractional weights so out-of-frame UVs clamp cleanly to the
        # nearest edge pixel instead of extrapolating with negative or >1
        # weights.
        fx = (x - x0.float()).clamp(0, 1).view(1, 1, N)
        fy = (y - y0.float()).clamp(0, 1).view(1, 1, N)
        inv_fx = 1 - fx
        inv_fy = 1 - fy

        tl = img[:, :, y0, x0]
        tr = img[:, :, y0, x1]
        bl = img[:, :, y1, x0]
        br = img[:, :, y1, x1]

        vals = (
            tl * (inv_fx * inv_fy)
            + tr * (fx * inv_fy)
            + bl * (inv_fx * fy)
            + br * (fx * fy)
        )
        return vals.permute(0, 2, 1)  # (B, N, C)

    @staticmethod
    @torch.no_grad()
    def sample_px_coords(
        map: Float[Tensor, "B 1 H W"],
        N: int,
        noise: bool = False,
    ) -> Float[Tensor, "N 2"]:
        """Sample N pixel coordinates weighted by a map.

        Args:
            map: Weight map (B, 1, H, W) with non-negative values.
            N: Number of coordinates to sample.
            noise: If True, jitter each sampled coordinate uniformly within
                half a pixel on either side of its pixel center.

        Returns:
            Sampled coordinates (N, 2) in pixel-center convention.

        Notes:
            - Sampling uses ``torch.multinomial`` with replacement, so
              coordinates may repeat.
            - Coordinates follow the pixel-center convention of
              :meth:`gen_px_coords` (centered at ``(i + 0.5) / D``).
            - With ``noise=True``, jitter is uniform in ``[-0.5/H, 0.5/H]`` for
              y and ``[-0.5/W, 0.5/W]`` for x, i.e. exactly one pixel width
              centered on each pixel.
        """
        B, _, H, W = map.shape
        if B != 1:
            raise ValueError(
                f"sample_px_coords expects a single-map batch (B=1), got B={B}."
            )
        weights = map.reshape(-1)  # (H*W,)
        if (weights < 0).any():
            raise ValueError("sample_px_coords expects non-negative map values.")
        indices = torch.multinomial(weights, N, replacement=True)  # (N,)
        co = ImgUtils.gen_px_coords(H, W, map.device)  # (2, H, W)
        co_flat = co.reshape(2, -1).T  # (H*W, 2)
        sampled = co_flat[indices]  # (N, 2)
        if noise:
            sampled = sampled.clone()
            sampled[:, 0].add_((torch.rand(N, device=map.device) - 0.5) / H)
            sampled[:, 1].add_((torch.rand(N, device=map.device) - 0.5) / W)
        return sampled

    @staticmethod
    def _reduce_dists(
        dists: Float[Tensor, "HW Nc"],
        mode: DistanceModeArg = DistanceMode.MIN,
        k: int = 1,
    ) -> Float[Tensor, "HW"]:
        """Reduce a per-pixel distance/delta matrix using a :class:`DistanceMode`."""
        m = DistanceMode(mode)
        Nc = dists.shape[1]
        if k < 1 or k > Nc:
            raise ValueError(f"k must be in [1, {Nc}], got k={k}.")
        if m is DistanceMode.MIN:
            return dists.min(dim=1).values
        if m is DistanceMode.MIN_K:
            return torch.topk(dists, k, largest=False).values.mean(dim=1)
        if m is DistanceMode.MEAN:
            return dists.mean(dim=1)
        if m is DistanceMode.MAX:
            return dists.max(dim=1).values
        return torch.topk(dists, k, largest=True).values.mean(dim=1)

    @staticmethod
    @torch.no_grad()
    def distance_map(
        coords: Float[Tensor, "Nc 2"],
        H: int,
        W: int,
        mode: DistanceModeArg = DistanceMode.MIN,
        k: int = 1,
    ) -> Float[Tensor, "1 1 H W"]:
        """Compute a per-pixel distance map to a set of 2D coordinates.

        Pixel centers follow :meth:`gen_px_coords`; distances are Euclidean.

        Args:
            coords: Coordinates (Nc, 2) in pixel-center convention
                (values in [0, 1]).
            H: Output map height.
            W: Output map width.
            mode: Reduction mode. One of:
                - ``"MIN"``: distance to the closest point.
                - ``"MIN_K"``: mean distance to the ``k`` closest points.
                - ``"MEAN"``: mean distance to all points.
                - ``"MAX"``: distance to the farthest point.
                - ``"MAX_K"``: mean distance to the ``k`` farthest points.
            k: Number of points for ``MIN_K`` / ``MAX_K``; ignored by other
                modes.

        Returns:
            Distance map (1, 1, H, W).

        Raises:
            ValueError: If ``mode`` is unknown, ``Nc == 0``, or ``k`` is not
                in ``[1, Nc]``.

        Notes:
            - Distances are computed in normalized pixel-center space, so
              values lie in ``[0, sqrt(2)]``.
        """
        Nc = coords.shape[0]
        if Nc == 0:
            raise ValueError("distance_map requires at least one coordinate.")

        co_grid = ImgUtils.gen_px_coords(H, W, coords.device)  # (2, H, W)
        co_flat = co_grid.reshape(2, -1).T  # (H*W, 2)
        dists = torch.cdist(co_flat, coords.to(co_flat.dtype))  # (H*W, Nc)

        return ImgUtils._reduce_dists(dists, mode, k).reshape(1, 1, H, W)

    @staticmethod
    @torch.no_grad()
    def delta_map(
        coords: Float[Tensor, "Nc 2"],
        H: int,
        W: int,
        mode: DistanceModeArg = DistanceMode.MIN,
        k: int = 1,
    ) -> tuple[Float[Tensor, "1 1 H W"], Float[Tensor, "1 1 H W"]]:
        """Compute per-axis delta maps to a set of 2D coordinates.

        Same reductions as :meth:`distance_map` but applied independently
        along the y and x axes using **signed** coordinate differences
        (``pixel_axis - coord_axis``) along each axis.

        Args:
            coords: Coordinates (Nc, 2) in pixel-center convention
                (values in [0, 1]). First column is y, second is x.
            H: Output map height.
            W: Output map width.
            mode: Reduction mode. One of:
                - ``"MIN"``: smallest signed delta (per axis).
                - ``"MIN_K"``: mean of the ``k`` smallest signed deltas (per axis).
                - ``"MEAN"``: mean signed delta (per axis).
                - ``"MAX"``: largest signed delta (per axis).
                - ``"MAX_K"``: mean of the ``k`` largest signed deltas (per axis).
            k: Number of points for ``MIN_K`` / ``MAX_K``; ignored by other
                modes.

        Returns:
            Tuple of (y_delta, x_delta). Each map (1, 1, H, W) holds per-axis
            signed delta values in normalized units.

        Raises:
            ValueError: If ``mode`` is unknown, ``Nc == 0``, or ``k`` is not
                in ``[1, Nc]``.
        """
        Nc = coords.shape[0]
        if Nc == 0:
            raise ValueError("delta_map requires at least one coordinate.")

        co_grid = ImgUtils.gen_px_coords(H, W, coords.device)  # (2, H, W)
        y_axis = co_grid[0].reshape(-1).to(coords.dtype)  # (H*W,)
        x_axis = co_grid[1].reshape(-1).to(coords.dtype)  # (H*W,)

        y_diff = y_axis[:, None] - coords[:, 0]  # (H*W, Nc)
        x_diff = x_axis[:, None] - coords[:, 1]  # (H*W, Nc)

        y_delta = ImgUtils._reduce_dists(y_diff, mode, k).reshape(1, 1, H, W)
        x_delta = ImgUtils._reduce_dists(x_diff, mode, k).reshape(1, 1, H, W)
        return y_delta, x_delta

    @staticmethod
    def expand(
        mask: Float[Tensor, "B 1 H W"],
        distance: int,
    ) -> Float[Tensor, "B 1 H W"]:
        """Expand a mask outward or inward via iterative dilation.

        Positive *distance* expands high-value regions outward; negative
        distance expands low-value regions inward (erodes). Each
        iteration dilates with a3×3 max-pool and applies exponential
        decay, producing a smooth gradient from the original boundary.

        Args:
            mask: Input mask tensor ``(B, 1, H, W)``.
            distance: Pixel distance. Positive expands high values
                outward; negative expands low values inward.

        Returns:
            Expanded mask with the same shape and dtype.
        """
        if distance == 0:
            return mask

        invert = distance < 0
        d = abs(distance)
        decay = math.exp(-3.0 / d)

        result = mask.float()
        if invert:
            result = 1.0 - result

        for _ in range(d):
            padded = F.pad(result, (1, 1, 1, 1), mode="replicate")
            pooled = F.max_pool2d(padded, kernel_size=3, stride=1, padding=0)
            result = torch.max(result, pooled * decay)

        if invert:
            result = 1.0 - result

        return result.to(mask.dtype)

    @staticmethod
    def stack(
        *imgs: Float[Tensor, "B C H W"],
        dim: AxisArg,
    ) -> Float[Tensor, "B C H' W'"]:
        """Concatenate images along a spatial axis.

        All tensors must share the same batch and channel dimensions and
        the *other* spatial dimension (i.e. stacking along H requires
        equal W, and vice-versa).

        Args:
            *imgs: Two or more BCHW tensors.
            dim: ``"H"`` to stack vertically (top-to-bottom), ``"W"``
                to stack horizontally (left-to-right).

        Returns:
            Concatenated tensor.

        Raises:
            ValueError: Fewer than two images or mismatched shapes.
        """
        if len(imgs) < 2:
            raise ValueError(f"stack requires at least 2 images, got {len(imgs)}.")
        axis = Axis(dim)
        cat_dim = 2 if axis is Axis.H else 3
        other_dim = 3 if axis is Axis.H else 2
        ref_B, ref_C = imgs[0].shape[:2]
        ref_other = imgs[0].shape[other_dim]
        for i, img in enumerate(imgs):
            if img.shape[0] != ref_B or img.shape[1] != ref_C:
                raise ValueError(
                    f"Image {i} has shape {img.shape}; expected B={ref_B}, C={ref_C}."
                )
            if img.shape[other_dim] != ref_other:
                raise ValueError(
                    f"Image {i} has {dim}={img.shape[other_dim]}; "
                    f"expected {ref_other} (from image 0)."
                )
        return torch.cat(imgs, dim=cat_dim)

    @staticmethod
    def compute_grad(
        img: Float[Tensor, "B C H W"],
        kernel_size: int | Size = 3,
        sigma: float | None = None,
    ) -> tuple[Float[Tensor, "B C H W"], Float[Tensor, "B C H W"]]:
        """Compute per-channel x and y gradients using Sobel kernels.

        Args:
            img: Input image tensor ``(B, C, H, W)``.
            kernel_size: Odd Sobel kernel size >= 3 (int or ``Size(kH, kW)``).
            sigma: Optional Gaussian smoothing sigma applied before
                differentiation.

        Returns:
            ``(grad_x, grad_y)`` — each ``(B, C, H, W)``. *grad_x*
            measures horizontal change (left→right) and *grad_y*
            measures vertical change (top→bottom).
        """
        C = img.shape[1]
        kx, ky = ConvKernel.sobel(kernel_size, sigma)
        kx = kx.depthwise(C).to(device=img.device, dtype=img.dtype)
        ky = ky.depthwise(C).to(device=img.device, dtype=img.dtype)
        padded = F.pad(
            img,
            (kx.W // 2, kx.W // 2, kx.H // 2, kx.H // 2),
            mode="replicate",
        )
        return kx.apply(padded, padding="valid"), ky.apply(padded, padding="valid")

    @staticmethod
    def gradient_magnitude(
        img: Float[Tensor, "B C H W"],
        kernel_size: int | Size = 3,
        sigma: float | None = None,
    ) -> Float[Tensor, "B 1 H W"]:
        """Compute gradient magnitude using Sobel kernels.

        The magnitude is ``sqrt(gx² + gy²)`` averaged across channels,
        yielding a single-channel edge-strength map.

        Args:
            img: Input image tensor ``(B, C, H, W)``.
            kernel_size: Odd Sobel kernel size >= 3 (int or ``Size(kH, kW)``).
            sigma: Optional Gaussian smoothing sigma applied before
                differentiation.

        Returns:
            Gradient magnitude ``(B, 1, H, W)``.
        """
        grad_x, grad_y = ImgUtils.compute_grad(img, kernel_size, sigma)
        mag = torch.sqrt(grad_x**2 + grad_y**2)
        return mag.mean(dim=1, keepdim=True)

    @staticmethod
    def stochastic_sample(
        img: Float[Tensor, "B C H_in W_in"],
        H: int,
        W: int,
    ) -> Float[Tensor, "B C H W"]:
        """Resample an image to ``(H, W)`` via stochastic neighbourhood sampling.

        Each output pixel ``i`` (row) / ``j`` (col) is assigned the source
        neighbourhood ``[(i-0.5)*s_y, (i+0.5)*s_y) x [(j-0.5)*s_x, (j+0.5)*s_x)``
        where ``s = in_size / out_size`` is the per-axis scaling factor, and
        samples the source at a uniformly drawn coordinate inside it using
        bilinear (sub-pixel) interpolation. Downsampling therefore picks a
        random point within each pixel's footprint, while upsampling jitters
        sub-pixel around the corresponding source location. Jitter is drawn
        independently per batch element and spatial position.

        Args:
            img: Input image tensor ``(B, C, H_in, W_in)``.
            H: Target height.
            W: Target width.

        Returns:
            Resampled image ``(B, C, H, W)``.

        Raises:
            ValueError: If ``H`` or ``W`` is not strictly positive.
        """
        if H < 1 or W < 1:
            raise ValueError(f"Target size must be positive, got H={H}, W={W}.")

        B, _, H_in, W_in = img.shape
        device = img.device
        dtype = img.dtype

        scale_y = H_in / H
        scale_x = W_in / W

        y_starts = torch.arange(H, device=device, dtype=dtype) * scale_y
        x_starts = torch.arange(W, device=device, dtype=dtype) * scale_x

        rand_y = torch.rand(B, H, W, device=device, dtype=dtype) * scale_y
        rand_x = torch.rand(B, H, W, device=device, dtype=dtype) * scale_x

        y = y_starts.view(1, H, 1) + rand_y - scale_y / 2
        x = x_starts.view(1, 1, W) + rand_x - scale_x / 2

        gy = (y + 0.5) / H_in * 2.0 - 1.0
        gx = (x + 0.5) / W_in * 2.0 - 1.0

        grid = torch.stack([gx, gy], dim=-1)  # (B, H, W, 2) as (x, y)
        return F.grid_sample(
            img, grid, mode="bilinear", padding_mode="border", align_corners=False
        )

