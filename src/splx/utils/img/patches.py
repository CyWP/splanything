"""Patch-grid geometry, coordinates, and patched images."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from jaxtyping import Float, Integer
from torch import Tensor

from ..hilbert import hilbert_order
from .image import ImageTensor
from .img_utils import ImgUtils
from .types import Padding, PadModeArg, Size


@dataclass(frozen=True)
class PatchSpec:
    """Patch-grid geometry for a padded image.

    Holds the logical image :class:`Size`, square ``patch_size``, and outward
    :class:`Padding`. ``patch_size=None`` (the default) yields a single patch
    covering the whole padded image.
    """

    size: Size
    patch_size: int | None = None
    padding: Padding = field(default_factory=Padding)

    def __post_init__(self) -> None:
        if self.patch_size is not None and self.patch_size < 1:
            raise ValueError(
                f"Patch size must be strictly positive integer, got {self.patch_size}."
            )

    @property
    def padded_size(self) -> Size:
        """Image dimensions including padding."""
        return self.size.padded(self.padding)

    @property
    def grid_size(self) -> Size:
        """Number of patches along each axis ``(patches_H, patches_W)``."""
        ph, pw = self.padded_size
        ps = self.patch_size
        if ps is None or ps > max(ph, pw):
            return Size(1, 1)
        return Size((ph + ps - 1) // ps, (pw + ps - 1) // ps)

    @property
    def num_patches(self) -> int:
        """Total number of patches in the grid."""
        return self.grid_size.numel

    @property
    def patch_shape(self) -> Size:
        """Spatial size of an assembled patch.

        ``(patch_size, patch_size)`` normally, or ``padded_size`` for the
        single-patch fallback.
        """
        ph, pw = self.padded_size
        ps = self.patch_size
        if ps is None or ps > max(ph, pw):
            return Size(ph, pw)
        return Size(ps, ps)


@dataclass(frozen=True, eq=False)
class PatchedCoords:
    """Immutable patch coordinate grid shared by images, samplers, and losses.

    Built once from a :class:`PatchSpec`, holding the normalized coordinate
    patches, their centers, the patch traversal order, and the per-patch
    dimensions used for primitive culling. Consumers can share an instance
    or check :meth:`matches` to confirm two grids agree.
    """

    spec: PatchSpec
    co_patches: Float[Tensor, "P S 2"]
    co_centers: Float[Tensor, "P 2"]
    order: tuple[int, ...]
    patch_sides: Integer[Tensor, "P"]
    patch_hs: Integer[Tensor, "P"]
    patch_ws: Integer[Tensor, "P"]

    def matches(self, other: object) -> bool:
        """Compare geometry, coordinates, order and culling dimensions.

        Tensors on different devices are compared after moving *other* onto
        this grid's device, so CPU and CUDA copies of the same grid match.
        """
        if not isinstance(other, PatchedCoords):
            return False
        if self.spec != other.spec or self.order != other.order:
            return False
        dev = self.co_patches.device

        def equal(a: Tensor, b: Tensor) -> bool:
            return torch.equal(a, b if b.device == dev else b.to(dev))

        return (
            equal(self.co_patches, other.co_patches)
            and equal(self.co_centers, other.co_centers)
            and equal(self.patch_sides, other.patch_sides)
            and equal(self.patch_hs, other.patch_hs)
            and equal(self.patch_ws, other.patch_ws)
        )

    @classmethod
    def from_size(
        cls,
        size: Size | tuple[int, int],
        *,
        patch_size: int | None = None,
        padding: Padding | tuple[int, int, int, int] = Padding(),
        device: torch.device | None = None,
        hilbert: bool = True,
    ) -> PatchedCoords:
        """Build a coordinate grid from logical image dimensions.

        Args:
            size: Logical image size ``(H, W)``.
            patch_size: Side length of square patches; ``None`` for one patch.
            padding: Outward padding ``(top, bottom, left, right)``.
            device: Device for coordinate tensors; defaults to CPU.
            hilbert: If True, traverse patches in Hilbert order.

        Returns:
            Coordinate grid for the padded image.
        """
        logical = Size.from_any(size)
        pad = Padding.from_any(padding)
        spec = PatchSpec(logical, patch_size=patch_size, padding=pad)
        dev = torch.device("cpu") if device is None else device
        co_patches, co_centers = ImgUtils.get_patches(
            logical.height, logical.width, dev, patch_size=patch_size, padding=pad
        )
        P, S, _ = co_patches.shape
        grid_h, grid_w = spec.grid_size
        order = (
            tuple(hilbert_order(grid_h, grid_w).tolist())
            if hilbert
            else tuple(range(P))
        )
        side = S if P == 1 else int(S**0.5)
        patch_sides = torch.full((P,), side, dtype=torch.long, device=dev)
        patch_hs = torch.full((P,), logical.height, dtype=torch.long, device=dev)
        patch_ws = torch.full((P,), logical.width, dtype=torch.long, device=dev)
        return cls(
            spec=spec,
            co_patches=co_patches,
            co_centers=co_centers,
            order=order,
            patch_sides=patch_sides,
            patch_hs=patch_hs,
            patch_ws=patch_ws,
        )

    @classmethod
    def from_image(
        cls,
        image: ImageTensor,
        *,
        patch_size: int | None = None,
        padding: Padding | tuple[int, int, int, int] | None = None,
        device: torch.device | None = None,
        hilbert: bool = True,
    ) -> PatchedCoords:
        """Build a coordinate grid matching an :class:`ImageTensor`.

        Args:
            image: Image whose padding metadata and spatial size define the grid.
            patch_size: Side length of square patches; ``None`` for one patch.
            padding: Outward padding; defaults to ``image.padding``.
            device: Device for coordinate tensors; defaults to ``image.device``.
            hilbert: If True, traverse patches in Hilbert order.

        Returns:
            Coordinate grid for the image's padded dimensions.
        """
        pad = image.padding if padding is None else Padding.from_any(padding)
        dev = image.device if device is None else device
        return cls.from_size(
            image.logical_size,
            patch_size=patch_size,
            padding=pad,
            device=dev,
            hilbert=hilbert,
        )

    @property
    def device(self) -> torch.device:
        """Device of the coordinate tensors."""
        return self.co_patches.device

    @property
    def grid_size(self) -> Size:
        """Number of patches along each axis."""
        return self.spec.grid_size

    @property
    def padded_size(self) -> Size:
        """Padded image dimensions."""
        return self.spec.padded_size

    @property
    def patch_shape(self) -> Size:
        """Spatial size of an assembled patch."""
        return self.spec.patch_shape

    @property
    def num_patches(self) -> int:
        """Total number of patches."""
        return self.co_patches.shape[0]

    @property
    def side(self) -> int:
        """Number of flat coordinate rows per patch."""
        return self.co_patches.shape[1]

    def co(self, patch_id: int) -> Float[Tensor, "S 2"]:
        """Normalized coordinates for one patch."""
        return self.co_patches[patch_id]

    def center(self, patch_id: int) -> Float[Tensor, "2"]:
        """Normalized center coordinate for one patch."""
        return self.co_centers[patch_id]

    def to(self, device: torch.device) -> PatchedCoords:
        """Return a copy with coordinate tensors moved to *device*."""
        return PatchedCoords(
            spec=self.spec,
            co_patches=self.co_patches.to(device),
            co_centers=self.co_centers.to(device),
            order=self.order,
            patch_sides=self.patch_sides.to(device),
            patch_hs=self.patch_hs.to(device),
            patch_ws=self.patch_ws.to(device),
        )


class PatchedImage:
    """An :class:`ImageTensor` paired with its patching contract.

    The :attr:`coords` grid defines both the image patches extracted here and
    the coordinate patches used for rendering and losses. An image without
    explicit patching is a single patch covering the full padded image.

    Args:
        image: Source image, already at padded dimensions.
        patch_size: Side length of square patches; ``None`` for one patch.
        padding: Outward padding metadata; defaults to ``image.padding``.
        hilbert: If True, traverse patches in Hilbert order.
        device: Device for :attr:`coords`; defaults to ``image.device``.
        coords: Optional prebuilt :class:`PatchedCoords` to share directly.
        patch_pad_mode: Padding mode for bottom/right divisibility padding.
    """

    def __init__(
        self,
        image: ImageTensor,
        patch_size: int | None = None,
        padding: Padding | tuple[int, int, int, int] | None = None,
        *,
        hilbert: bool = True,
        device: torch.device | None = None,
        coords: PatchedCoords | None = None,
        patch_pad_mode: PadModeArg = "replicate",
    ):
        if coords is None:
            pad = image.padding if padding is None else Padding.from_any(padding)
            if pad != image.padding:
                raise ValueError(
                    f"Padding {pad} does not match image padding {image.padding}."
                )
            coords = PatchedCoords.from_image(
                image,
                patch_size=patch_size,
                padding=pad,
                device=device,
                hilbert=hilbert,
            )
        elif coords.spec.padded_size != image.size:
            raise ValueError(
                f"Coords padded size {coords.spec.padded_size} does not match "
                f"image size {image.size}."
            )
        self.image = image
        self.coords = coords
        self.patch_pad_mode = patch_pad_mode
        self._cache_key = None
        self._patches: Float[Tensor, "B P S C"] | None = None

    @property
    def num_patches(self) -> int:
        """Number of patches."""
        return self.coords.num_patches

    @property
    def patches(self) -> Float[Tensor, "B P S C"]:
        """Flat patches ``(B, P, S, C)`` aligned with :attr:`coords`."""
        key = (self.image._version, self.image.device, self.image.dtype)
        if self._patches is None or self._cache_key != key:
            self._patches = ImgUtils.extract_image_patches(
                self.image.image(),
                self.coords.spec.patch_size,
                padding_mode=self.patch_pad_mode,
            )
            self._cache_key = key
        return self._patches

    def patch(self, patch_id: int) -> ImageTensor:
        """Assembled BCHW image for one patch, aligned with its coordinates.

        Args:
            patch_id: Index into :attr:`coords`.

        Returns:
            ``ImageTensor`` of shape ``(B, C, Hp, Wp)`` where
            ``(Hp, Wp) = coords.patch_shape``.
        """
        B, C = self.image.shape[:2]
        Hp, Wp = self.coords.patch_shape
        flat = self.patches[:, patch_id]  # (B, S, C)
        tensor = flat.reshape(B, Hp, Wp, C).permute(0, 3, 1, 2)
        return ImageTensor(tensor, state=self.image.state)

    def with_image(self, other: ImageTensor) -> PatchedImage:
        """Wrap another image (e.g. a mask or weight map) with the same coords."""
        return PatchedImage(
            other, coords=self.coords, patch_pad_mode=self.patch_pad_mode
        )

    def assemble(self) -> ImageTensor:
        """Reconstruct the full padded image from its patches.

        Raises:
            ValueError: If the wrapped image has batch size greater than one.
        """
        if self.image.shape[0] != 1:
            raise ValueError("assemble requires a single-image ImageTensor.")
        H, W = self.coords.padded_size
        tensor = ImgUtils.assemble_patches(self.patches[0], H, W)
        return ImageTensor(tensor, padding=self.image.padding, state=self.image.state)

    def to(self, device: torch.device) -> PatchedImage:
        """Return a copy with image and coords moved to *device*."""
        return PatchedImage(
            self.image.to(device),
            coords=self.coords.to(device),
            patch_pad_mode=self.patch_pad_mode,
        )
