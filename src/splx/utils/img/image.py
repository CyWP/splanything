"""Cached BCHW image wrapper with lazy format conversion and padding."""

from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float
from PIL import Image
from torch import Tensor

from .conv import ConvKernel
from .img_utils import ImgUtils
from .types import (
    AxisArg,
    ConvolvePadModeArg,
    ImageState,
    MaskMode,
    MaskModeArg,
    Offset,
    Padding,
    PadMode,
    PadModeArg,
    Scale,
    Size,
)

_ImageTensorInput = (
    np.ndarray
    | Image.Image
    | list[Image.Image]
    | tuple[Image.Image, ...]
    | Tensor
    | os.PathLike
    | str
)


class ImageTensor:
    """Cached image wrapper with lazy format conversion and padding.

    Canonical representation is a BCHW torch tensor in [0, 1].
    Conversions to numpy, PIL, and mask are cached on first access and
    invalidated by any mutation.

    Attributes:
        padding (Padding): Logical padding (top, bottom, left, right) in
            pixels. Used by uv_sample to shift coordinates inward.
        state (ImageState): Immutable interpretation metadata.

    Construction:
        ImageTensor(img): Construct from numpy (BHWC), PIL Image or list of
            PIL Images, or torch tensor (BCHW).
    """

    _tensor: Float[Tensor, "B C H W"]
    _padding: Padding
    _state: ImageState
    _img_cache: Float[Tensor, "B C H W"] | None
    _pil_cache: Image.Image | list[Image.Image] | None
    _np_cache: np.ndarray | None
    _mask_cache: dict

    def __init__(
        self,
        img: _ImageTensorInput,
        padding: Padding | tuple[int, int, int, int] = (0, 0, 0, 0),
        force_rgba: bool = True,
        mask_mode: MaskModeArg = MaskMode.MEAN,
        as_mask: bool = False,
        state: ImageState | None = None,
    ) -> None:
        """
        Args:
            img: Source image. Accepted formats:
                - numpy array: BHWC (or HWC, auto-batched).
                - PIL Image or list of PIL Images.
                - torch tensor: BCHW (or HWC, auto-batched).
                - path-like (``str`` or ``os.PathLike``): loaded via
                  :meth:`PIL.Image.open` and converted to a tensor.
            padding: Implicit padding (top, bottom, left, right) already
                present in the image; not added by this constructor.
                Capped by the image's H/W.
            force_rgba: If True, pad multi-channel inputs with fewer than
                4 channels with a constant alpha of ``1`` so the canonical
                tensor is BCHW with C=4. Inputs that arrive as 1-channel
                tensors are treated as masks and kept as-is regardless of
                this flag; ``mask(mode="mean")`` on a forced-alpha image is
                automatically routed through the first 3 channels (RGB) so
                the artificial alpha does not dilute the average.
            mask_mode: Mode used by :meth:`mask` when called
                without an explicit ``mode`` argument. Persists across
                :meth:`update` calls.
            as_mask: If True, the input is reduced to a single-channel
                mask via ``mask_mode`` and stored as the canonical tensor.
                The resulting ImageTensor behaves like a mask-initialized one:
                ``state.is_mask=True``, all tensor ops target the mask, and
                ``mask()`` returns it directly. ``force_rgba`` is bypassed
                in this case. No-op for inputs that are already 1-channel.
            state: Optional pre-resolved :class:`ImageState`. When given,
                ``force_rgba``, ``mask_mode``, and ``as_mask`` are ignored
                and the state is applied as-is to the already-converted
                tensor (used internally to preserve metadata on copies).
        """
        self._img_cache = None
        self._pil_cache = None
        self._np_cache = None
        self._mask_cache = {}
        # Bumped on mutation so PatchedImage can invalidate its patch cache.
        self._version = 0
        self._load_input(img)

        if state is None:
            state = ImageState.resolve(
                self.C,
                force_rgba=force_rgba,
                as_mask=as_mask,
                mask_mode=mask_mode,
            )
        self._state = state

        if as_mask and self.C != 1:
            self._tensor = ImgUtils.tensor2mask(self._tensor, mode=self._state.mask_mode)
        if self._state.forced_alpha:
            self._force_alpha()

        self.set_padding(padding)

    def _load_input(self, img: _ImageTensorInput) -> None:
        if isinstance(img, np.ndarray):
            self._from_numpy(img)
        elif isinstance(img, (Image.Image, list, tuple)):
            self._tensor = ImgUtils.pil2tensor(img)
        elif isinstance(img, Tensor):
            self._from_tensor(img)
        elif isinstance(img, (str, os.PathLike)):
            self._tensor = ImgUtils.pil2tensor(Image.open(img))
        else:
            raise TypeError(
                f"Cannot construct ImageTensor from {type(img).__name__}."
            )

    def _force_alpha(self) -> None:
        B, C, H, W = self.shape
        if C == 4:
            self._state = self._state.with_forced_alpha(False)
            return
        alpha = torch.ones(
            (B, 1, H, W),
            device=self._tensor.device,
            dtype=self._tensor.dtype,
        )
        if C == 1:
            rgb = self._tensor.repeat(1, 3, 1, 1)
            self._tensor = torch.cat([rgb, alpha], dim=1)
        elif C == 3:
            self._tensor = torch.cat([self._tensor, alpha], dim=1)
        else:
            raise ValueError(f"Cannot force RGBA from {C} channels.")
        self._state = self._state.with_forced_alpha(True)

    def _from_numpy(self, arr: np.ndarray) -> None:
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim == 3:
            arr = arr[np.newaxis]
        if arr.ndim != 4:
            raise ValueError(f"Expected 2D-4D numpy array, got shape {arr.shape}.")
        C = arr.shape[3]
        if C not in (1, 3, 4):
            raise ValueError(f"Expected 1, 3, or 4 channels, got {C}.")
        self._tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0

    def _from_tensor(self, t: Tensor) -> None:
        if t.ndim == 2:
            t = t.unsqueeze(0).unsqueeze(0).expand(3, -1, -1, -1)
        if t.ndim == 3:
            C = t.shape[0]
            if C in (1, 3, 4):
                t = t.unsqueeze(0)
            elif t.shape[2] in (1, 3, 4):
                t = t.permute(2, 0, 1).unsqueeze(0)
            else:
                raise ValueError(
                    f"Ambiguous 3D tensor shape {t.shape}; "
                    f"expected CHW or HWC with C in (1, 3, 4)."
                )
        if t.ndim != 4:
            raise ValueError(f"Expected 2D-4D tensor, got shape {t.shape}.")
        C = t.shape[1]
        if C not in (1, 3, 4):
            raise ValueError(f"Expected 1, 3, or 4 channels, got {C}.")
        self._tensor = t.float()

    def _invalidate(self) -> None:
        self._img_cache = None
        self._pil_cache = None
        self._np_cache = None
        self._mask_cache.clear()
        self._version += 1

    def copy(self) -> ImageTensor:
        """Return a deep copy of this ImageTensor.

        The underlying tensor is cloned, padding/mode metadata is
        duplicated, and caches start empty.
        """
        new = ImageTensor.__new__(ImageTensor)
        new._tensor = self._tensor.clone()
        new._padding = self._padding
        new._state = self._state
        new._img_cache = None
        new._pil_cache = None
        new._np_cache = None
        new._mask_cache = {}
        new._version = 0
        return new

    def update(
        self,
        img: _ImageTensorInput,
        padding: Padding | tuple[int, int, int, int] | None = None,
        force_rgba: bool | None = None,
        mask_mode: MaskModeArg | None = None,
        as_mask: bool | None = None,
    ) -> None:
        """Replace the underlying image and invalidate all caches.

        Args:
            img: New image (numpy BHWC, PIL Image, torch BCHW tensor, or path-like).
            padding: Optional implicit padding (top, bottom, left, right)
                for the new image. If None, the current padding is kept.
            force_rgba: If True, pad to 4 channels with alpha=1. If False,
                leave the channel count as-is. If None, use the setting from
                construction.
            mask_mode: Optional override for the default mask
                mode used by :meth:`mask`. If None, the existing setting
                is kept.
            as_mask: If True, reduce the new input to a 1-channel mask via
                ``mask_mode`` and store as the canonical tensor. If None,
                use the setting from construction.
        """
        self._load_input(img)

        if as_mask is None:
            as_mask = self._state.as_mask
        if force_rgba is None:
            force_rgba = self._state.force_rgba
        mode = (
            self._state.mask_mode if mask_mode is None else MaskMode(mask_mode)
        )
        state = ImageState.resolve(
            self.C,
            force_rgba=force_rgba,
            as_mask=as_mask,
            mask_mode=mode,
        )

        if as_mask and self.C != 1:
            self._tensor = ImgUtils.tensor2mask(self._tensor, mode=mode)
        self._state = state
        if state.forced_alpha:
            self._force_alpha()

        self._invalidate()
        if padding is not None:
            self.set_padding(padding)

    @property
    def state(self) -> ImageState:
        """Immutable interpretation metadata for the underlying tensor."""
        return self._state

    @property
    def padding(self) -> Padding:
        """Logical padding (top, bottom, left, right) in pixels."""
        return self._padding

    @padding.setter
    def padding(self, value: Padding | tuple[int, int, int, int]) -> None:
        """Set padding; see :meth:`set_padding` for validation rules."""
        self.set_padding(value)

    def set_padding(self, value: Padding | tuple[int, int, int, int]) -> None:
        """Set implicit padding (top, bottom, left, right).

        The image is **not** padded; this only records metadata so
        :meth:`uv_sample` can correctly interpret coordinates that fall
        inside the border region.

        Args:
            value: Padding (top, bottom, left, right). Each entry is
                clamped to ``[0, dim - 1]`` where ``dim`` is the
                corresponding axis size.

        Raises:
            ValueError: If ``value`` does not have length 4 or has negative
                entries.
        """
        padding = Padding.from_any(value)
        if any(v < 0 for v in padding):
            raise ValueError(f"Padding entries must be non-negative, got {value}.")
        self._padding = padding.clamped(self.H, self.W)

    def _hw_from_cache(self) -> tuple[int, int] | None:
        """Return (H, W) from the first populated cache, else None."""
        if self._img_cache is not None:
            t = self._img_cache
            return t.shape[2], t.shape[3]
        if self._mask_cache:
            t = next(iter(self._mask_cache.values()))
            return t.shape[2], t.shape[3]
        if self._pil_cache is not None:
            pil = self._pil_cache
            first = pil[0] if isinstance(pil, list) else pil
            return first.size[1], first.size[0]
        if self._np_cache is not None:
            arr = self._np_cache
            return arr.shape[1], arr.shape[2]
        return None

    @property
    def H(self) -> int:
        """Image height."""
        hw = self._hw_from_cache()
        if hw is not None:
            return hw[0]
        return self._tensor.shape[2]

    @property
    def W(self) -> int:
        """Image width."""
        hw = self._hw_from_cache()
        if hw is not None:
            return hw[1]
        return self._tensor.shape[3]

    @property
    def C(self) -> int:
        """Number of channels."""
        return self._tensor.shape[1]

    @property
    def size(self) -> Size:
        """Spatial size ``(H, W)``."""
        return Size(self.H, self.W)

    @property
    def logical_size(self) -> Size:
        """Spatial size excluding :attr:`padding` (the unpadded frame)."""
        return Size(
            self.H - self.padding.vertical,
            self.W - self.padding.horizontal,
        )

    @property
    def shape(self) -> tuple[int, int, int, int]:
        """Image shape (B, C, H, W)."""
        return tuple(self._tensor.shape)

    def same_size(self, *others: ImageTensor) -> bool:
        """Check whether this image has the same H and W as the others.

        Uses whatever representation is already cached on each ImageTensor
        (avoiding any new tensor conversion) and falls back to the
        underlying tensor when no cache is populated.

        Args:
            others: Other ImageTensor instances.

        Returns:
            True if all images have matching H and W.

        Raises:
            ValueError: If fewer than two images are provided.
        """
        images = (self, *others)
        if len(images) < 2:
            raise ValueError(
                f"same_size requires a minimum of 2 images to compare, "
                f"got {len(images)}."
            )
        ref = (images[0].H, images[0].W)
        for img in images[1:]:
            if (img.H, img.W) != ref:
                return False
        return True

    def stack(
        self,
        *others: ImageTensor,
        dim: AxisArg,
    ) -> ImageTensor:
        """Concatenate this image with others along a spatial axis.

        All images must share the same batch and channel dimensions and
        the *other* spatial dimension (stacking along H requires equal W,
        and vice-versa).

        Args:
            *others: One or more additional ImageTensor instances.
            dim: ``"H"`` to stack vertically (top-to-bottom), ``"W"``
                to stack horizontally (left-to-right).

        Returns:
            New ImageTensor containing the concatenated result.

        Raises:
            ValueError: Fewer than two total images or mismatched shapes.
        """
        all_imgs = (self, *others)
        tensors = [s._tensor for s in all_imgs]
        stacked = ImgUtils.stack(*tensors, dim=dim)
        return ImageTensor(stacked)

    @property
    def device(self) -> torch.device:
        """Device of the underlying tensor."""
        return self._tensor.device

    @property
    def dtype(self) -> torch.dtype:
        """Dtype of the underlying tensor."""
        return self._tensor.dtype

    def to(self, *args, **kwargs) -> ImageTensor:
        """Move/cast the underlying tensor. Returns a new ImageTensor.

        Forwards all keyword arguments to ``Tensor.to`` (e.g. ``device``,
        ``dtype``, ``non_blocking``, ``memory_format``).

        Returns:
            New ImageTensor with the converted tensor. Padding and
            :attr:`state` are preserved.
        """
        new = ImageTensor.__new__(ImageTensor)
        new._tensor = self._tensor.to(*args, **kwargs)
        new._padding = self._padding
        new._state = self._state
        new._img_cache = None
        new._pil_cache = None
        new._np_cache = None
        new._mask_cache = {}
        new._version = self._version
        return new

    def image(self) -> Float[Tensor, "B C H W"]:
        """Return BCHW tensor. Cached after first call.

        For mask-initialized ImageTensors, returns the canonical 1-channel
        tensor directly (the mask **is** the image).
        """
        if self._img_cache is None:
            self._img_cache = self._tensor
        return self._img_cache

    def mask(self, mode: MaskModeArg | None = None) -> Float[Tensor, "B 1 H W"]:
        """Return single-channel mask. Cached per mode.

        Args:
            mode: Reduction mode ("R", "G", "B", "A", "RGB", or "mean").
                If None, the ``mask_mode`` set at construction is
                used. When the image's alpha was forced by
                ``force_rgba=True`` and the resolved mode is "mean", the
                call is automatically routed through "RGB" so the
                artificial alpha does not dilute the average. For
                mask-initialized ImageTensors, the canonical 1-channel
                tensor is returned directly regardless of ``mode``.
        """
        if self._state.is_mask:
            return self._tensor
        resolved = self._state.mask_mode if mode is None else MaskMode(mode)
        if resolved is MaskMode.MEAN and self._state.forced_alpha:
            resolved = MaskMode.RGB
        if resolved not in self._mask_cache:
            self._mask_cache[resolved] = ImgUtils.tensor2mask(
                self._tensor, mode=resolved
            )
        return self._mask_cache[resolved]

    def to_pil(self) -> Image.Image | list[Image.Image]:
        """Convert to PIL Image(s). Cached after first call."""
        if self._pil_cache is None:
            self._pil_cache = ImgUtils.tensor2pil(self._tensor)
        return self._pil_cache

    def to_numpy(self) -> np.ndarray:
        """Convert to numpy BHWC uint8 array. Cached after first call."""
        if self._np_cache is None:
            img = ImgUtils.tensor2img(self._tensor, clamp=True)
            self._np_cache = (img.cpu().numpy() * 255).astype(np.uint8)
        return self._np_cache

    def show(self) -> None:
        """Display the image via PIL's default viewer.

        For batched images (B > 1), opens each frame in sequence. 1-channel
        tensors are broadcast to RGB for display. The viewer is
        platform-dependent; in headless environments this may raise an error.
        """
        if self.C == 1:
            rgb = self._tensor.repeat(1, 3, 1, 1)
            pil = ImgUtils.tensor2pil(rgb)
        else:
            pil = self.to_pil()
        if isinstance(pil, list):
            for img in pil:
                img.show()
        else:
            pil.show()

    def __add__(self, other: ImageTensorOperand) -> ImageTensor:
        return self._apply_op(other, torch.add)

    def __radd__(self, other: ImageTensorOperand) -> ImageTensor:
        return self._apply_op(other, lambda a, b: torch.add(b, a))

    def __iadd__(self, other: ImageTensorOperand) -> ImageTensor:
        self._tensor = torch.add(self._tensor, self._resolve_tensor(other))
        self._invalidate()
        return self

    def __sub__(self, other: ImageTensorOperand) -> ImageTensor:
        return self._apply_op(other, torch.sub)

    def __rsub__(self, other: ImageTensorOperand) -> ImageTensor:
        return self._apply_op(other, lambda a, b: torch.sub(b, a))

    def __isub__(self, other: ImageTensorOperand) -> ImageTensor:
        self._tensor = torch.sub(self._tensor, self._resolve_tensor(other))
        self._invalidate()
        return self

    def __mul__(self, other: ImageTensorOperand) -> ImageTensor:
        return self._apply_op(other, torch.mul)

    def __rmul__(self, other: ImageTensorOperand) -> ImageTensor:
        return self._apply_op(other, lambda a, b: torch.mul(b, a))

    def __imul__(self, other: ImageTensorOperand) -> ImageTensor:
        self._tensor = torch.mul(self._tensor, self._resolve_tensor(other))
        self._invalidate()
        return self

    def __truediv__(self, other: ImageTensorOperand) -> ImageTensor:
        return self._apply_op(other, torch.div)

    def __rtruediv__(self, other: ImageTensorOperand) -> ImageTensor:
        return self._apply_op(other, lambda a, b: torch.div(b, a))

    def __itruediv__(self, other: ImageTensorOperand) -> ImageTensor:
        self._tensor = torch.div(self._tensor, self._resolve_tensor(other))
        self._invalidate()
        return self

    def _resolve_tensor(self, other: ImageTensorOperand) -> Tensor:
        if isinstance(other, ImageTensor):
            return other._tensor
        return other

    def _apply_op(
        self, other: ImageTensorOperand, op: Callable
    ) -> ImageTensor:
        result = op(self._tensor, self._resolve_tensor(other))
        return ImageTensor(result, padding=self._padding, state=self._state)

    def cos(self) -> ImageTensor:
        """Element-wise cosine. Returns new ImageTensor."""
        return self._unary(torch.cos)

    def cos_(self) -> ImageTensor:
        """Element-wise cosine in-place."""
        return self._unary_(torch.cos)

    def abs(self) -> ImageTensor:
        """Element-wise absolute value. Returns new ImageTensor."""
        return self._unary(torch.abs)

    def abs_(self) -> ImageTensor:
        """Element-wise absolute value in-place."""
        return self._unary_(torch.abs)

    def clamp(self, min: float = 0.0, max: float = 1.0) -> ImageTensor:
        """Clamp values. Returns new ImageTensor."""
        return ImageTensor(
            torch.clamp(self._tensor, min, max),
            padding=self._padding,
            state=self._state,
        )

    def clamp_(self, min: float = 0.0, max: float = 1.0) -> ImageTensor:
        """Clamp values in-place."""
        self._tensor = torch.clamp(self._tensor, min, max)
        self._invalidate()
        return self

    def exp(self) -> ImageTensor:
        """Element-wise exponential. Returns new ImageTensor."""
        return self._unary(torch.exp)

    def exp_(self) -> ImageTensor:
        """Element-wise exponential in-place."""
        return self._unary_(torch.exp)

    def normalize(self) -> ImageTensor:
        """Min-max normalise to [0, 1]. Returns new ImageTensor.

        Rescales so the minimum value maps to 0 and the maximum to 1.
        If the tensor is constant, returns all zeros.
        """
        t = self._tensor
        mn, mx = t.min(), t.max()
        if mn.item() == mx.item():
            new_t = torch.zeros_like(t)
        else:
            new_t = (t - mn) / (mx - mn)
        return ImageTensor(new_t, padding=self._padding, state=self._state)

    def normalize_(self) -> ImageTensor:
        """Min-max normalise to [0, 1] in-place.

        If the tensor is constant, sets it to all zeros.
        """
        t = self._tensor
        mn, mx = t.min(), t.max()
        if mn.item() == mx.item():
            self._tensor = torch.zeros_like(t)
        else:
            self._tensor = (t - mn) / (mx - mn)
        self._invalidate()
        return self

    def _unary(self, fn: Callable) -> ImageTensor:
        return ImageTensor(fn(self._tensor), padding=self._padding, state=self._state)

    def _unary_(self, fn: Callable) -> ImageTensor:
        self._tensor = fn(self._tensor)
        self._invalidate()
        return self

    def blur(self, kernel_size: int, sigma: float | None = None) -> ImageTensor:
        """Apply a Gaussian blur via convolution. Returns new ImageTensor.

        Args:
            kernel_size: Kernel side length. Must be a positive odd integer.
            sigma: Standard deviation for the Gaussian kernel. Defaults to
                ``0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8`` (OpenCV
                heuristic).

        Returns:
            New ImageTensor with blurred tensor. Padding metadata is preserved.
        """
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be positive, got {kernel_size}.")
        if sigma is None:
            sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8
        kernel = ConvKernel.gaussian(kernel_size, sigma)
        blurred = kernel.apply(self._tensor, match_channels=True)
        return ImageTensor(blurred, padding=self._padding, state=self._state)

    def blur_(self, kernel_size: int, sigma: float | None = None) -> ImageTensor:
        """Apply a Gaussian blur in-place.

        Args:
            kernel_size: Kernel side length. Must be a positive odd integer.
            sigma: Standard deviation for the Gaussian kernel. Defaults to
                ``0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8`` (OpenCV
                heuristic).
        """
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be positive, got {kernel_size}.")
        if sigma is None:
            sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8
        kernel = ConvKernel.gaussian(kernel_size, sigma)
        self._tensor = kernel.apply(self._tensor, match_channels=True)
        self._invalidate()
        return self

    def resize(
        self,
        H: int | Size | tuple[int, int],
        W: int | None = None,
        mode: str = "bilinear",
        align_corners: bool | None = None,
        antialias: bool = False,
    ) -> ImageTensor:
        """Resize image. Returns new ImageTensor.

        Args:
            H: Target height, or a ``Size`` / ``(H, W)`` pair (then *W* is omitted).
            W: Target width, when *H* is an int.
            mode: Interpolation mode.
            align_corners: Optional align_corners for F.interpolate.
            antialias: Apply antialiasing on downscaling.
        """
        size = Size.from_any(H, W)
        return ImageTensor(
            ImgUtils.resize(
                self._tensor,
                size,
                mode=mode,
                align_corners=align_corners,
                antialias=antialias,
            ),
            padding=self._padding,
            state=self._state,
        )

    def resize_(
        self,
        H: int | Size | tuple[int, int],
        W: int | None = None,
        mode: str = "bilinear",
        align_corners: bool | None = None,
        antialias: bool = False,
    ) -> ImageTensor:
        """Resize image in-place.

        Args:
            H: Target height, or a ``Size`` / ``(H, W)`` pair (then *W* is omitted).
            W: Target width, when *H* is an int.
            mode: Interpolation mode.
            align_corners: Optional align_corners for F.interpolate.
            antialias: Apply antialiasing on downscaling.
        """
        self._tensor = ImgUtils.resize(
            self._tensor,
            Size.from_any(H, W),
            mode=mode,
            align_corners=align_corners,
            antialias=antialias,
        )
        self._invalidate()
        return self

    def scale(
        self,
        factor: float | Scale | tuple[float, float],
        mode: str = "bilinear",
        align_corners: bool | None = None,
        antialias: bool = False,
    ) -> ImageTensor:
        """Scale image by a factor. Returns new ImageTensor.

        Args:
            factor: Uniform scale (single float) or ``Scale`` / ``(scale_H, scale_W)``
                for non-uniform scaling. Values > 1 enlarge, < 1 shrink.
            mode: Interpolation mode.
            align_corners: Optional align_corners for F.interpolate.
            antialias: Apply antialiasing on downscaling.

        Returns:
            New ImageTensor at the scaled resolution.
        """
        size = self.size.scaled(Scale.from_any(factor))
        return self.resize(
            size, mode=mode, align_corners=align_corners, antialias=antialias
        )

    def scale_(
        self,
        factor: float | Scale | tuple[float, float],
        mode: str = "bilinear",
        align_corners: bool | None = None,
        antialias: bool = False,
    ) -> ImageTensor:
        """Scale image in-place.

        Args:
            factor: Uniform scale (single float) or ``Scale`` / ``(scale_H, scale_W)``
                for non-uniform scaling.
            mode: Interpolation mode.
            align_corners: Optional align_corners for F.interpolate.
            antialias: Apply antialiasing on downscaling.

        Returns:
            ``self``, with the tensor replaced by the scaled result.
        """
        size = self.size.scaled(Scale.from_any(factor))
        return self.resize_(
            size, mode=mode, align_corners=align_corners, antialias=antialias
        )

    def stochastic_sample(
        self, H: int | Size | tuple[int, int], W: int | None = None
    ) -> ImageTensor:
        """Resample to ``(H, W)`` via stochastic neighbourhood sampling.

        Each output pixel samples the source at a uniformly drawn
        coordinate within its assigned neighbourhood (see
        :meth:`ImgUtils.stochastic_sample`). Jitter is drawn
        independently per batch element and spatial position.

        Args:
            H: Target height, or a ``Size`` / ``(H, W)`` pair (then *W* is omitted).
            W: Target width, when *H* is an int.

        Returns:
            New ImageTensor at the target resolution.
        """
        size = Size.from_any(H, W)
        return ImageTensor(
            ImgUtils.stochastic_sample(self._tensor, size.height, size.width),
            padding=self._padding,
            state=self._state,
        )

    def convolve(
        self,
        kernel: ConvKernel | Float[Tensor, "C G KH KW"],
        match_channels: bool = False,
        stride: int | Size = 1,
        padding: ConvolvePadModeArg = "same",
    ) -> ImageTensor:
        """Convolve with kernel. Returns new ImageTensor.

        Args:
            kernel: Convolution kernel.
            match_channels: Expand kernel to match input channels.
            stride: Convolution stride.
            padding: Padding mode ("same" or "valid").
        """
        return ImageTensor(
            ImgUtils.convolve(
                self._tensor,
                kernel,
                match_channels=match_channels,
                stride=stride,
                padding=padding,
            ),
            padding=self._padding,
            state=self._state,
        )

    def SSIM(
        self,
        other: ImageTensor,
        kernel: ConvKernel | Float[Tensor, "1 1 KH KW"],
        eps1: float = 0.0004,
        eps2: float = 0.0036,
    ) -> Float[Tensor, "B C H W"]:
        """Compute SSIM between this and another ImageTensor.

        Args:
            other: Other image.
            kernel: Gaussian kernel.
            eps1: Stability constant for means.
            eps2: Stability constant for variances.

        Returns:
            SSIM map (B, C, H, W).
        """
        return ImgUtils.SSIM(self._tensor, other._tensor, kernel, eps1=eps1, eps2=eps2)

    def image_sample(
        self,
        uv_co: Float[Tensor, "N 2"],
    ) -> Float[Tensor, "B N C"]:
        """Bilinearly sample the full image at normalized coordinates.

        UV ``[0, 1]`` maps to the logical (unpadded) frame; values outside
        that range sample the implicit padding region.

        Args:
            uv_co: Normalized coordinates (N, 2) in pixel-center convention.

        Returns:
            Sampled values (B, N, C).
        """
        return ImgUtils.uv_sample(self._tensor, uv_co, padding=self._padding)

    def mask_sample(
        self,
        uv_co: Float[Tensor, "N 2"],
        mode: MaskModeArg | None = None,
    ) -> Float[Tensor, "B N 1"]:
        """Bilinearly sample the mask at normalized coordinates.

        UV ``[0, 1]`` maps to the logical (unpadded) frame; values outside
        that range sample the implicit padding region.

        Args:
            uv_co: Normalized coordinates (N, 2) in pixel-center convention.
            mode: Reduction mode passed to :meth:`mask`. If None, uses the
                instance's ``mask_mode``.

        Returns:
            Sampled mask values (B, N, 1).
        """
        mask = self.mask(mode)
        sampled = ImgUtils.uv_sample(mask, uv_co, padding=self._padding)
        return sampled

    @torch.no_grad()
    def sample_px_coords(
        self,
        N: int,
        mode: MaskModeArg | None = None,
        noise: bool = False,
    ) -> Float[Tensor, "N 2"]:
        """Sample N pixel coordinates weighted by the mask.

        Args:
            N: Number of coordinates to sample.
            mode: Reduction mode passed to :meth:`mask`. If None, uses the
                instance's ``mask_mode``.
            noise: If True, jitter each sampled coordinate uniformly within
                half a pixel on either side of its pixel center.

        Returns:
            Sampled coordinates (N, 2) in pixel-center convention.

        Notes:
            - Sampling uses ``torch.multinomial`` with replacement, so
              coordinates may repeat.
            - Coordinates follow the pixel-center convention of
              :meth:`ImgUtils.gen_px_coords` (centered at ``(i + 0.5) / D``).
            - With ``noise=True``, jitter is uniform in ``[-0.5/H, 0.5/H]``
              for y and ``[-0.5/W, 0.5/W]`` for x.
        """
        return ImgUtils.sample_px_coords(self.mask(mode), N, noise=noise)

    @torch.no_grad()
    def sample_points(
        self,
        num_points: int,
        mode: MaskModeArg | None = None,
        noise: bool = False,
    ) -> Float[Tensor, "B num_points 2"]:
        """Sample point coordinates per batch element from the mask.

        Each pixel is treated as a Bernoulli trial whose success
        probability is the mask value. ``num_points`` coordinates are
        sampled per batch element (with replacement) and returned in the
        pixel-center convention used by :meth:`ImgUtils.gen_px_coords`.

        Args:
            num_points: Number of coordinates to sample per batch element.
            mode: Reduction mode passed to :meth:`mask`. If None, uses the
                instance's ``mask_mode``.
            noise: If True, jitter each sampled coordinate uniformly
                within half a pixel on either side of its center.

        Returns:
            Sampled coordinates (B, ``num_points``, 2) in pixel-center
            convention.

        Raises:
            ValueError: If the resolved mask contains negative values.
        """
        mask = self.mask(mode)  # (B, 1, H, W)
        B, _, H, W = self.shape
        if (mask < 0).any():
            raise ValueError("sample_points expects non-negative mask values.")
        weights = mask.reshape(B, -1)  # (B, H*W)
        indices = torch.multinomial(
            weights, num_points, replacement=True
        )  # (B, num_points)
        co = ImgUtils.gen_px_coords(H, W, mask.device)  # (2, H, W)
        co_flat = co.reshape(2, -1).T  # (H*W, 2)
        sampled = co_flat[indices]  # (B, num_points, 2)
        if noise:
            sampled = sampled.clone()
            sampled[..., 0].add_(
                (torch.rand(B, num_points, device=mask.device) - 0.5) / H
            )
            sampled[..., 1].add_(
                (torch.rand(B, num_points, device=mask.device) - 0.5) / W
            )
        return sampled

    def extract_image_patches(
        self,
        patch_size: int | None,
        padding_mode: PadModeArg = "replicate",
        jitter: Offset | tuple[float, float] | None = None,
    ) -> Float[Tensor, "B P S C"]:
        """Extract non-overlapping patches.

        Args:
            patch_size: Patch size. None falls back to a single patch.
            padding_mode: Padding mode for F.pad.
            jitter: Optional sub-pixel shift ``(shift_H, shift_W)`` in
                pixels applied before extraction.

        Returns:
            Image patches (B, P, S, C).
        """
        return ImgUtils.extract_image_patches(
            self._tensor,
            patch_size,
            padding_mode=padding_mode,
            jitter=jitter,
        )

    def pad(
        self,
        padding: Padding | tuple[int, int, int, int],
        mode: PadModeArg = "replicate",
    ) -> ImageTensor:
        """Pad the image and update padding metadata. Returns new ImageTensor.

        Args:
            padding: Padding to add (top, bottom, left, right).
            mode: Padding mode passed to ``F.pad``. One of ``"constant"``,
                ``"reflect"``, ``"replicate"``, ``"circular"``.

        Returns:
            New ImageTensor with the padded tensor and updated padding.
        """
        p = Padding.from_any(padding)
        padded = F.pad(self._tensor, p.to_f_pad(), mode=PadMode(mode).value)
        return ImageTensor(
            padded,
            padding=self._padding.composed_with(p),
            state=self._state,
        )

    def pad_(
        self,
        padding: Padding | tuple[int, int, int, int],
        mode: PadModeArg = "replicate",
    ) -> ImageTensor:
        """Pad the image in-place and update padding metadata.

        Args:
            padding: Padding to add (top, bottom, left, right).
            mode: Padding mode passed to ``F.pad``. One of ``"constant"``,
                ``"reflect"``, ``"replicate"``, ``"circular"``.
        """
        p = Padding.from_any(padding)
        self._tensor = F.pad(self._tensor, p.to_f_pad(), mode=PadMode(mode).value)
        self._padding = self._padding.composed_with(p)
        self._invalidate()
        return self

    def erode(self, padding: Padding | tuple[int, int, int, int]) -> ImageTensor:
        """Crop the image by (top, bottom, left, right). Returns new ImageTensor.

        The inverse of :meth:`pad`: each entry trims that many pixels off
        the corresponding edge and the metadata is reduced accordingly.

        Args:
            padding: Amount to erode (top, bottom, left, right). Each
                entry must be ``>= 0`` and not exceed the current
                dimension minus the other axis entries.

        Raises:
            ValueError: If any entry is negative or exceeds the available
                pixels.
        """
        p = Padding.from_any(padding)
        H, W = self.H, self.W
        if any(v < 0 for v in p):
            raise ValueError(f"erode entries must be non-negative, got {padding}.")
        if p.vertical >= H:
            raise ValueError(
                f"Vertical erode {p.vertical} would consume the entire height {H}."
            )
        if p.horizontal >= W:
            raise ValueError(
                f"Horizontal erode {p.horizontal} would consume the entire width {W}."
            )
        cropped = self._tensor[:, :, p.top : H - p.bottom, p.left : W - p.right]
        return ImageTensor(
            cropped,
            padding=self._padding.eroded_by(p),
            state=self._state,
        )

    def erode_(self, padding: Padding | tuple[int, int, int, int]) -> ImageTensor:
        """Erode in-place.

        Args:
            padding: Amount to erode (top, bottom, left, right). Each
                entry must be ``>= 0`` and not exceed the current
                dimension minus the other axis entries.

        Raises:
            ValueError: If any entry is negative or exceeds the available
                pixels.
        """
        p = Padding.from_any(padding)
        H, W = self.H, self.W
        if any(v < 0 for v in p):
            raise ValueError(f"erode entries must be non-negative, got {padding}.")
        if p.vertical >= H:
            raise ValueError(
                f"Vertical erode {p.vertical} would consume the entire height {H}."
            )
        if p.horizontal >= W:
            raise ValueError(
                f"Horizontal erode {p.horizontal} would consume the entire width {W}."
            )
        self._tensor = self._tensor[:, :, p.top : H - p.bottom, p.left : W - p.right]
        self._padding = self._padding.eroded_by(p)
        self._invalidate()
        return self

    def expand(
        self,
        distance: int,
    ) -> ImageTensor:
        """Expand the mask outward or inward. Returns new ImageTensor.

        Positive *distance* expands high-value regions outward; negative
        distance expands low-value regions inward (erodes).

        Args:
            distance: Pixel distance. Positive expands outward; negative
                expands inward (erodes).

        Returns:
            New ImageTensor with the expanded mask.
        """
        new_mask = ImgUtils.expand(self.mask(), distance)
        return ImageTensor(
            new_mask,
            padding=self._padding,
            state=self._state.as_mask_tensor(),
        )

    def expand_(
        self,
        distance: int,
    ) -> ImageTensor:
        """Expand the mask in-place.

        Args:
            distance: Pixel distance. Positive expands outward; negative
                expands inward (erodes).

        Returns:
            ``self``, with the tensor replaced by the expanded mask.
        """
        self._tensor = ImgUtils.expand(self.mask(), distance)
        self._state = self._state.as_mask_tensor()
        self._invalidate()
        return self

    def grad(
        self,
        stack: bool = False,
        kernel_size: int | Size = 3,
        sigma: float | None = None,
    ) -> tuple[Float[Tensor, "B C H W"], Float[Tensor, "B C H W"]] | Float[Tensor, "B 2C H W"]:
        """Compute per-channel x/y gradients via Sobel kernels.

        Args:
            stack: If True, concatenate grad_x and grad_y along the
                channel dimension, returning ``(B, 2*C, H, W)``. If
                False (default), return the ``(grad_x, grad_y)`` tuple.
            kernel_size: Odd Sobel kernel size >= 3 (int or ``Size(kH, kW)``).
            sigma: Optional Gaussian smoothing sigma applied before
                differentiation.

        Returns:
            Gradient tensors.
        """
        gx, gy = ImgUtils.compute_grad(self._tensor, kernel_size, sigma)
        if stack:
            return torch.cat([gx, gy], dim=1)
        return gx, gy

    def grad_mag(
        self, kernel_size: int | Size = 3, sigma: float | None = None
    ) -> Float[Tensor, "B 1 H W"]:
        """Compute gradient magnitude via Sobel kernels.

        Args:
            kernel_size: Odd Sobel kernel size >= 3 (int or ``Size(kH, kW)``).
            sigma: Optional Gaussian smoothing sigma applied before
                differentiation.

        Returns:
            Gradient magnitude ``(B, 1, H, W)``.
        """
        return ImgUtils.gradient_magnitude(self._tensor, kernel_size, sigma)


ImageTensorOperand = ImageTensor | float | Tensor
"""Operand accepted by :class:`ImageTensor` element-wise arithmetic operators."""


Splimage = ImageTensor
"""Backwards-compatible alias for :class:`ImageTensor`."""
