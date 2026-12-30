"""Patch-grid geometry for sampler-based rendering."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..utils.img.types import Padding, Size


@dataclass(frozen=True)
class PatchSpec:
    """Patch-grid geometry for a padded image.

    Holds the logical image :class:`Size`, square ``patch_size``, and outward
    :class:`Padding` in one place so padded dimensions, grid counts, and
    coordinate extraction cannot drift apart. Traversal order (e.g. Hilbert)
    belongs to the sampler, not to this value object.
    """

    size: Size
    patch_size: int | None = 32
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
