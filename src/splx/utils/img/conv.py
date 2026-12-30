"""Convolution kernel value object and factories."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from .types import ConvolvePadMode, ConvolvePadModeArg, Size


def _sobel_size(kernel_size: int | Size) -> Size:
    """Validate a Sobel kernel size, returning ``(kH, kW)``."""
    if isinstance(kernel_size, Size):
        size = kernel_size
    elif isinstance(kernel_size, int) and not isinstance(kernel_size, bool):
        size = Size(kernel_size, kernel_size)
    else:
        raise TypeError(
            f"Sobel kernel_size must be an int or Size, got {type(kernel_size).__name__}."
        )
    if (
        size.height < 3
        or size.width < 3
        or size.height % 2 == 0
        or size.width % 2 == 0
    ):
        raise ValueError(
            f"Sobel kernel dimensions must be odd and >= 3, got {size}."
        )
    return size


def _pascal(n: int) -> list[float]:
    """Return binomial smoothing weights of length ``n`` (e.g. [1, 2, 1])."""
    row = [1.0]
    for _ in range(n - 1):
        row = [a + b for a, b in zip([0.0] + row, row + [0.0])]
    return row


def _central_diff(n: int) -> list[float]:
    """Return a central-difference derivative vector of length ``n``."""
    return [-1.0] + [0.0] * (n - 2) + [1.0]


class ConvKernel:
    """2D convolution kernel in PyTorch layout ``(C_out, C_in/groups, kH, kW)``.

    Wraps the kernel tensor together with its convolution ``groups`` so
    channel expansion, depthwise application, and device/dtype movement are
    explicit. Factories return single-filter ``(1, 1, kH, kW)`` kernels;
    :meth:`match_channels` and :meth:`depthwise` adapt them to an image's
    channel count.
    """

    def __init__(
        self, tensor: Float[Tensor, "C_out C_in kH kW"], groups: int = 1
    ) -> None:
        if tensor.ndim != 4:
            raise ValueError(
                f"ConvKernel expects a 4D (C_out, C_in, kH, kW) tensor, "
                f"got shape {tuple(tensor.shape)}."
            )
        C_out, C_in = tensor.shape[:2]
        if C_out < 1 or C_in < 1:
            raise ValueError(
                f"ConvKernel channel dimensions must be positive, "
                f"got C_out={C_out}, C_in={C_in}."
            )
        if groups < 1 or C_out % groups != 0:
            raise ValueError(
                f"groups must be positive and divide C_out={C_out}, got {groups}."
            )
        self._tensor = tensor
        self.groups = groups

    @property
    def tensor(self) -> Float[Tensor, "C_out C_in kH kW"]:
        """Underlying kernel tensor."""
        return self._tensor

    @property
    def depth(self) -> int:
        """Number of filters (``C_out``)."""
        return self._tensor.shape[0]

    @property
    def out_channels(self) -> int:
        """Alias for :attr:`depth`."""
        return self.depth

    @property
    def in_channels_per_group(self) -> int:
        """Input channels per group (``C_in / groups``)."""
        return self._tensor.shape[1]

    @property
    def in_channels(self) -> int:
        """Total input channels expected by ``F.conv2d``."""
        return self.in_channels_per_group * self.groups

    @property
    def H(self) -> int:
        """Kernel height."""
        return self._tensor.shape[2]

    @property
    def W(self) -> int:
        """Kernel width."""
        return self._tensor.shape[3]

    @property
    def size(self) -> Size:
        """Kernel spatial size ``(H, W)``."""
        return Size(self.H, self.W)

    @property
    def shape(self) -> tuple[int, int, int, int]:
        """Kernel shape ``(C_out, C_in/groups, H, W)``."""
        return tuple(self._tensor.shape)

    @property
    def device(self) -> torch.device:
        """Device of the kernel tensor."""
        return self._tensor.device

    @property
    def dtype(self) -> torch.dtype:
        """Dtype of the kernel tensor."""
        return self._tensor.dtype

    def to(self, *args, **kwargs) -> ConvKernel:
        """Move/cast the kernel tensor. Returns a new ``ConvKernel``."""
        return ConvKernel(self._tensor.to(*args, **kwargs), groups=self.groups)

    def _require_single_filter(self) -> None:
        if self.depth != 1 or self.in_channels_per_group != 1 or self.groups != 1:
            raise ValueError(
                "Channel expansion requires a single (1, 1, kH, kW) kernel "
                f"with groups=1, got shape {self.shape}, groups={self.groups}."
            )

    def match_channels(self, channels: int) -> ConvKernel:
        """Expand a single filter to a dense ``(channels, channels, kH, kW)`` kernel.

        Used with ``groups=1`` so each output channel sees all input channels.
        """
        self._require_single_filter()
        return ConvKernel(
            self._tensor.expand(channels, channels, self.H, self.W), groups=1
        )

    def depthwise(self, channels: int) -> ConvKernel:
        """Expand a single filter to a depthwise ``(channels, 1, kH, kW)`` kernel.

        Used with ``groups=channels`` so each input channel gets its own filter.
        """
        self._require_single_filter()
        return ConvKernel(
            self._tensor.expand(channels, 1, self.H, self.W), groups=channels
        )

    def apply(
        self,
        img: Float[Tensor, "B C H W"],
        *,
        padding: ConvolvePadModeArg = ConvolvePadMode.SAME,
        stride: int | Size | tuple[int, int] = 1,
        match_channels: bool = False,
    ) -> Float[Tensor, "B C_out H' W'"]:
        """Convolve a BCHW image with this kernel.

        Args:
            img: Input image tensor (B, C, H, W).
            padding: ``"same"`` or ``"valid"``.
            stride: Convolution stride (int or ``(stride_H, stride_W)``).
            match_channels: Expand a single-filter kernel via
                :meth:`match_channels` to the image's channel count.

        Returns:
            Convolved image (B, C_out, H', W').
        """
        kernel = self.match_channels(img.shape[1]) if match_channels else self
        pad_mode = ConvolvePadMode(padding).value
        stride_val = tuple(stride) if isinstance(stride, (Size, tuple)) else stride
        k = kernel.tensor.to(device=img.device, dtype=img.dtype)
        return F.conv2d(img, k, stride=stride_val, padding=pad_mode, groups=kernel.groups)

    @classmethod
    def from_array(
        cls, values: Sequence[Sequence[float]], dtype: torch.dtype = torch.float32
    ) -> ConvKernel:
        """Create a single-filter kernel from a 2D numeric array."""
        if not values or not values[0]:
            raise ValueError("ConvKernel.from_array expects a non-empty 2D array.")
        kH, kW = len(values), len(values[0])
        if any(len(row) != kW for row in values):
            raise ValueError("Kernel rows must all have the same length.")
        tensor = torch.tensor(values, dtype=dtype).reshape(1, 1, kH, kW)
        return cls(tensor)

    @classmethod
    def gaussian(
        cls,
        kernel_size: int | Size | Sequence[int],
        sigma: float | Sequence[float],
    ) -> ConvKernel:
        """Create a normalized 2D Gaussian kernel ``(1, 1, kH, kW)``.

        Args:
            kernel_size: Kernel size (int, ``Size(kH, kW)``, or 1/2-element sequence).
            sigma: Standard deviation (float or 1/2-element sequence).
        """
        if isinstance(kernel_size, Size):
            kH, kW = kernel_size
        elif isinstance(kernel_size, int):
            kH = kW = kernel_size
        elif len(kernel_size) == 1:
            kH = kW = kernel_size[0]
        elif len(kernel_size) == 2:
            kH, kW = kernel_size
        else:
            raise ValueError(
                f"2D gaussian kernel cannot accept more than 2 axes. "
                f"Kernel '{kernel_size}' is too long."
            )
        if isinstance(sigma, (int, float)):
            sH = sW = float(sigma)
        elif len(sigma) == 1:
            sH = sW = float(sigma[0])
        elif len(sigma) == 2:
            sH, sW = float(sigma[0]), float(sigma[1])
        else:
            raise ValueError(
                f"2D gaussian kernel cannot accept more than 2 axes. "
                f"Sigmas '{sigma}' are too many."
            )
        if kH < 1 or kW < 1:
            raise ValueError(f"Gaussian kernel size must be positive, got {(kH, kW)}.")
        if sH <= 0 or sW <= 0:
            raise ValueError(f"Gaussian sigma must be positive, got {(sH, sW)}.")

        sq2pi = (2 * math.pi) ** 0.5
        muH = (kH - 1) / 2
        xH = torch.exp(-0.5 * ((torch.linspace(0, kH - 1, kH) - muH) / sH) ** 2) / (
            sH * sq2pi
        )
        if kH == kW and sH == sW:
            xW = xH
        else:
            muW = (kW - 1) / 2
            xW = torch.exp(-0.5 * ((torch.linspace(0, kW - 1, kW) - muW) / sW) ** 2) / (
                sW * sq2pi
            )
        return cls((xH.unsqueeze(1) @ xW.unsqueeze(0)).unsqueeze(0).unsqueeze(0))

    @classmethod
    def _smoothed(
        cls, kernel: ConvKernel, sigma: float, size: Size
    ) -> ConvKernel:
        """Convolve a kernel with a symmetric Gaussian of the given sigma."""
        if sigma <= 0:
            raise ValueError(f"Gaussian sigma must be positive, got {sigma}.")
        g_size = max(size.height, size.width, 2 * math.ceil(3 * sigma) + 1)
        if g_size % 2 == 0:
            g_size += 1
        g = cls.gaussian(g_size, sigma).tensor
        # Cross-correlation with a symmetric Gaussian equals convolution.
        combined = F.conv2d(
            kernel.tensor,
            g.to(device=kernel.device, dtype=kernel.dtype),
            padding=g_size // 2,
        )
        return cls(combined)

    @classmethod
    def sobel_x(
        cls, kernel_size: int | Size = 3, sigma: float | None = None
    ) -> ConvKernel:
        """Create a horizontal Sobel kernel (left→right gradient).

        The kernel is the outer product of binomial smoothing along y and
        central difference along x, so ``kernel_size=3`` yields the classic
        ``[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]`` Sobel filter.

        Args:
            kernel_size: Odd kernel width/height >= 3; an int makes a square
                kernel, a ``Size(kH, kW)`` allows different axes.
            sigma: If given, convolve with a Gaussian of this standard
                deviation to smooth before differentiating.
        """
        size = _sobel_size(kernel_size)
        smooth_y = torch.tensor(_pascal(size.height))
        diff_x = torch.tensor(_central_diff(size.width))
        kernel = cls(torch.outer(smooth_y, diff_x).unsqueeze(0).unsqueeze(0))
        return cls._smoothed(kernel, sigma, size) if sigma is not None else kernel

    @classmethod
    def sobel_y(
        cls, kernel_size: int | Size = 3, sigma: float | None = None
    ) -> ConvKernel:
        """Create a vertical Sobel kernel (top→bottom gradient).

        Args:
            kernel_size: Odd kernel width/height >= 3; an int makes a square
                kernel, a ``Size(kH, kW)`` allows different axes.
            sigma: If given, convolve with a Gaussian of this standard
                deviation to smooth before differentiating.
        """
        size = _sobel_size(kernel_size)
        diff_y = torch.tensor(_central_diff(size.height))
        smooth_x = torch.tensor(_pascal(size.width))
        kernel = cls(torch.outer(diff_y, smooth_x).unsqueeze(0).unsqueeze(0))
        return cls._smoothed(kernel, sigma, size) if sigma is not None else kernel

    @classmethod
    def sobel(
        cls, kernel_size: int | Size = 3, sigma: float | None = None
    ) -> tuple[ConvKernel, ConvKernel]:
        """Return ``(sobel_x, sobel_y)`` for the given size and smoothing."""
        return cls.sobel_x(kernel_size, sigma), cls.sobel_y(kernel_size, sigma)

    @classmethod
    def box(
        cls, kernel_size: int | Size | Sequence[int] = 3
    ) -> ConvKernel:
        """Create a normalized box (mean) kernel."""
        if isinstance(kernel_size, Size):
            kH, kW = kernel_size
        elif isinstance(kernel_size, int):
            kH = kW = kernel_size
        elif len(kernel_size) == 2:
            kH, kW = kernel_size
        else:
            raise ValueError(f"Box kernel expects an int or (kH, kW), got {kernel_size}.")
        if kH < 1 or kW < 1:
            raise ValueError(f"Box kernel size must be positive, got {(kH, kW)}.")
        return cls(torch.ones(1, 1, kH, kW) / (kH * kW))
