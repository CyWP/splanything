"""Named types for image geometry, state, and representation modes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Literal, NamedTuple


class MaskMode(str, Enum):
    """Channel reduction used to derive a single-channel mask."""

    R = "R"
    G = "G"
    B = "B"
    A = "A"
    RGB = "RGB"
    MEAN = "mean"


class PadMode(str, Enum):
    """Padding mode accepted by ``F.pad``."""

    CONSTANT = "constant"
    REFLECT = "reflect"
    REPLICATE = "replicate"
    CIRCULAR = "circular"


class ConvolvePadMode(str, Enum):
    """Padding mode accepted by ``F.conv2d``."""

    SAME = "same"
    VALID = "valid"


class DistanceMode(str, Enum):
    """Reduction over coordinates in ``distance_map`` / ``delta_map``."""

    MIN = "MIN"
    MIN_K = "MIN_K"
    MEAN = "MEAN"
    MAX = "MAX"
    MAX_K = "MAX_K"


class Axis(str, Enum):
    """Spatial axis of a BCHW image."""

    H = "H"
    W = "W"


MaskModeArg = MaskMode | Literal["R", "G", "B", "A", "RGB", "mean"]
PadModeArg = PadMode | Literal["constant", "reflect", "replicate", "circular"]
ConvolvePadModeArg = ConvolvePadMode | Literal["same", "valid"]
DistanceModeArg = (
    DistanceMode | Literal["MIN", "MIN_K", "MEAN", "MAX", "MAX_K"]
)
AxisArg = Axis | Literal["H", "W"]


class _PaddingFields(NamedTuple):
    top: int
    bottom: int
    left: int
    right: int


class Padding(_PaddingFields):
    """Outward image padding in canonical ``(top, bottom, left, right)`` order.

    Being a ``NamedTuple``, instances support named attribute access
    (``pad.top``, ``pad.bottom``, ``pad.left``, ``pad.right``), unpacking,
    indexing, and equality with plain 4-tuples. This fixes the ordering
    convention once so callers never have to guess between ``(t, b, l, r)``
    and PyTorch's ``F.pad`` order ``(l, r, t, b)``.

    Entries may be negative (used by :class:`~splx.rendering.Sampler` to
    shrink the rendered canvas); image-level APIs that require non-negative
    padding validate or clamp accordingly.
    """

    def __new__(
        cls, top: int = 0, bottom: int = 0, left: int = 0, right: int = 0
    ) -> Padding:
        for name, value in zip(
            ("top", "bottom", "left", "right"), (top, bottom, left, right)
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(
                    f"Padding.{name} must be an int, got {type(value).__name__}."
                )
        return super().__new__(cls, top, bottom, left, right)

    @classmethod
    def from_any(cls, value: Padding | Sequence[int]) -> Padding:
        """Coerce a ``Padding`` or 4-element sequence into a ``Padding``."""
        if isinstance(value, cls):
            return value
        if len(value) != 4:
            raise ValueError(f"Padding must have length 4, got {value}.")
        try:
            return cls(*value)
        except TypeError as e:
            raise TypeError(f"Padding entries must be ints, got {value}.") from e

    @classmethod
    def zero(cls) -> Padding:
        """Return zero padding on all sides."""
        return cls(0, 0, 0, 0)

    @classmethod
    def uniform(cls, vertical: int, horizontal: int | None = None) -> Padding:
        """Return symmetric padding for each axis.

        Args:
            vertical: Padding on both top and bottom.
            horizontal: Padding on both left and right; defaults to *vertical*.
        """
        if horizontal is None:
            horizontal = vertical
        return cls(vertical, vertical, horizontal, horizontal)

    @classmethod
    def from_f_pad(cls, left: int, right: int, top: int, bottom: int) -> Padding:
        """Construct from ``F.pad`` / ``F.conv2d`` argument order ``(l, r, t, b)``."""
        return cls(top, bottom, left, right)

    @property
    def vertical(self) -> int:
        """Total vertical padding (``top + bottom``)."""
        return self.top + self.bottom

    @property
    def horizontal(self) -> int:
        """Total horizontal padding (``left + right``)."""
        return self.left + self.right

    @property
    def is_zero(self) -> bool:
        """Whether all four sides are zero."""
        return self == (0, 0, 0, 0)

    def to_f_pad(self) -> tuple[int, int, int, int]:
        """Convert to ``F.pad`` argument order ``(left, right, top, bottom)``."""
        return (self.left, self.right, self.top, self.bottom)

    def clamped(self, H: int, W: int) -> Padding:
        """Clamp padding so at least one logical pixel remains on each axis.

        Matches the validation used by the image wrapper's ``set_padding``:
        top and bottom are capped against ``H``, left and right against ``W``.
        """
        top = min(max(self.top, 0), max(H - 1, 0))
        bottom = min(max(self.bottom, 0), max(H - top - 1, 0))
        left = min(max(self.left, 0), max(W - 1, 0))
        right = min(max(self.right, 0), max(W - left - 1, 0))
        return Padding(top, bottom, left, right)

    def composed_with(self, other: Padding | Sequence[int]) -> Padding:
        """Add two paddings side by side (e.g. when stacking ``pad`` calls)."""
        o = Padding.from_any(other)
        return Padding(
            self.top + o.top,
            self.bottom + o.bottom,
            self.left + o.left,
            self.right + o.right,
        )

    def eroded_by(self, other: Padding | Sequence[int]) -> Padding:
        """Subtract another padding side by side, clamping each side at zero."""
        o = Padding.from_any(other)
        return Padding(
            max(self.top - o.top, 0),
            max(self.bottom - o.bottom, 0),
            max(self.left - o.left, 0),
            max(self.right - o.right, 0),
        )


class _SizeFields(NamedTuple):
    height: int
    width: int


class Size(_SizeFields):
    """Spatial dimensions in canonical ``(height, width)`` / ``(H, W)`` order.

    Tuple-compatible like :class:`Padding`, with named ``height``/``width``
    (and ``H``/``W``) access to prevent accidental transposition.
    """

    def __new__(cls, height: int = 0, width: int = 0) -> Size:
        for name, value in zip(("height", "width"), (height, width)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(
                    f"Size.{name} must be an int, got {type(value).__name__}."
                )
            if value < 0:
                raise ValueError(f"Size.{name} must be non-negative, got {value}.")
        return super().__new__(cls, height, width)

    @classmethod
    def from_any(
        cls,
        height: Size | int | Sequence[int],
        width: int | None = None,
    ) -> Size:
        """Coerce ``Size``, ``(H, W)``, or separate ``H, W`` into a ``Size``."""
        if isinstance(height, cls):
            if width is not None and width != height.width:
                raise ValueError(
                    f"Conflicting width: {width} and Size.width={height.width}."
                )
            return height
        if isinstance(height, int) and not isinstance(height, bool):
            if width is None:
                raise ValueError("Size.from_any needs width when height is an int.")
            return cls(height, width)
        if width is not None:
            raise TypeError("Cannot pass width alongside a Size or sequence.")
        if len(height) != 2:
            raise ValueError(f"Size must have length 2, got {height}.")
        return cls(*height)

    @property
    def H(self) -> int:
        """Alias for :attr:`height`."""
        return self.height

    @property
    def W(self) -> int:
        """Alias for :attr:`width`."""
        return self.width

    @property
    def numel(self) -> int:
        """Number of pixels."""
        return self.height * self.width

    @property
    def aspect(self) -> float:
        """Width-to-height aspect ratio."""
        return self.width / self.height if self.height else float("inf")

    def padded(self, padding: Padding | Sequence[int]) -> Size:
        """Return dimensions after applying outward *padding*."""
        p = Padding.from_any(padding)
        return Size(self.height + p.vertical, self.width + p.horizontal)

    def scaled(self, scale: Scale | float | tuple[float, float]) -> Size:
        """Return dimensions scaled by *scale*, clamped to at least 1."""
        s = Scale.from_any(scale)
        return Size(
            max(1, round(self.height * s.vertical)),
            max(1, round(self.width * s.horizontal)),
        )


class _ScaleFields(NamedTuple):
    vertical: float
    horizontal: float


class Scale(_ScaleFields):
    """Per-axis scale factors in canonical ``(vertical, horizontal)`` order."""

    def __new__(cls, vertical: float = 1.0, horizontal: float | None = None) -> Scale:
        if horizontal is None:
            horizontal = vertical
        return super().__new__(cls, float(vertical), float(horizontal))

    @classmethod
    def from_any(cls, value: Scale | float | Sequence[float]) -> Scale:
        """Coerce a ``Scale``, scalar, or ``(vertical, horizontal)`` pair."""
        if isinstance(value, cls):
            return value
        if isinstance(value, (int, float)):
            return cls(float(value))
        if len(value) != 2:
            raise ValueError(f"Scale must have length 2, got {value}.")
        return cls(value[0], value[1])

    @property
    def sy(self) -> float:
        """Alias for :attr:`vertical` (y / H scale)."""
        return self.vertical

    @property
    def sx(self) -> float:
        """Alias for :attr:`horizontal` (x / W scale)."""
        return self.horizontal

    @property
    def is_uniform(self) -> bool:
        """Whether both axes share the same scale."""
        return self.vertical == self.horizontal


class _OffsetFields(NamedTuple):
    y: float
    x: float


class Offset(_OffsetFields):
    """Signed 2D offset/shift in canonical ``(y, x)`` / ``(H, W)`` order.

    Used for sub-pixel jitter as well as general per-axis shifts; named fields
    remove ambiguity with ``(x, y)`` conventions used by ``grid_sample``.
    """

    def __new__(cls, y: float = 0.0, x: float | None = None) -> Offset:
        if x is None:
            x = y
        return super().__new__(cls, float(y), float(x))

    @classmethod
    def from_any(cls, value: Offset | float | Sequence[float]) -> Offset:
        """Coerce an ``Offset``, scalar, or ``(y, x)`` pair."""
        if isinstance(value, cls):
            return value
        if isinstance(value, (int, float)):
            return cls(float(value))
        if len(value) != 2:
            raise ValueError(f"Offset must have length 2, got {value}.")
        return cls(value[0], value[1])

    @property
    def dy(self) -> float:
        """Alias for :attr:`y`."""
        return self.y

    @property
    def dx(self) -> float:
        """Alias for :attr:`x`."""
        return self.x

    @property
    def is_zero(self) -> bool:
        """Whether both components are zero."""
        return self.y == 0.0 and self.x == 0.0


Jitter = Offset


@dataclass(frozen=True)
class ImageState:
    """Immutable interpretation metadata for an :class:`ImageTensor`.

    Construction settings (``force_rgba``, ``as_mask``, ``mask_mode``) persist
    across ``update`` calls; runtime facts (``is_mask``, ``forced_alpha``)
    describe the canonical BCHW tensor currently stored.
    """

    is_mask: bool = False
    forced_alpha: bool = False
    force_rgba: bool = True
    as_mask: bool = False
    mask_mode: MaskMode = MaskMode.MEAN

    @classmethod
    def resolve(
        cls,
        channels: int,
        *,
        force_rgba: bool = True,
        as_mask: bool = False,
        mask_mode: MaskModeArg = MaskMode.MEAN,
    ) -> ImageState:
        """Compute runtime state for a tensor with *channels* channels.

        Single-channel tensors are always masks; ``as_mask`` reduces
        multi-channel tensors to a single channel; otherwise ``force_rgba``
        appends an artificial alpha of 1 to non-4-channel tensors.
        """
        mode = MaskMode(mask_mode)
        settings = {"force_rgba": force_rgba, "as_mask": as_mask, "mask_mode": mode}
        if as_mask and channels != 1:
            return cls(is_mask=True, forced_alpha=False, **settings)
        if channels == 1:
            return cls(is_mask=True, forced_alpha=False, **settings)
        return cls(is_mask=False, forced_alpha=force_rgba and channels != 4, **settings)

    def with_forced_alpha(self, value: bool = True) -> ImageState:
        """Return a copy with ``forced_alpha`` set."""
        return ImageState(
            is_mask=self.is_mask,
            forced_alpha=value,
            force_rgba=self.force_rgba,
            as_mask=self.as_mask,
            mask_mode=self.mask_mode,
        )

    def as_mask_tensor(self) -> ImageState:
        """Return a copy marking the current tensor as a single-channel mask."""
        return ImageState(
            is_mask=True,
            forced_alpha=False,
            force_rgba=self.force_rgba,
            as_mask=self.as_mask,
            mask_mode=self.mask_mode,
        )

    def with_mask_mode(self, mode: MaskModeArg) -> ImageState:
        """Return a copy with ``mask_mode`` set."""
        return ImageState(
            is_mask=self.is_mask,
            forced_alpha=self.forced_alpha,
            force_rgba=self.force_rgba,
            as_mask=self.as_mask,
            mask_mode=MaskMode(mode),
        )
