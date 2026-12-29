"""Star-shaped primitive with angular ray falloff."""

from __future__ import annotations

import math

import torch
from jaxtyping import Bool, Float, Integer
from torch import Tensor

from .base import ParamDef, Primitive, primitive_property


class StarPrimitive(Primitive):
    """Star-shaped primitive with exponential radial falloff.

    Each instance is an oriented star: ``thetas`` rotates a pair of
    perpendicular axes, and the radial falloff range varies with the
    angle to the nearest star axis, producing ``n_axes`` pointed rays.

    Attributes:
        centroids: Center positions (N, 2).
        thetas: Rotation of each star in radians (N,).
        range_1: Extent along the first axis (N,).
        range_2: Extent along the second axis (N,).
        color: Per-primitive color (N, 3).
        alphas: Opacity (N,).
        n_axes: Number of star points.

    Construction:
        StarPrimitive(size, n_axes=2, **kwargs): ``n_axes`` sets the
        number of star points; other kwargs are forwarded to
        ``Primitive.__init__``.
    """

    def __init__(
        self,
        size: int = 1,
        n_axes: int = 2,
        **kwargs,
    ):
        """Initialize the primitive.

        Args:
            size: Number of primitives.
            n_axes: Number of star points.
            **kwargs: Forwarded to ``Primitive.__init__``.
        """
        self._n_axes = n_axes
        super().__init__(size=size, **kwargs)

    @property
    def default_params(self) -> dict[str, ParamDef]:
        """Parameter definitions for this primitive."""
        return dict(
            centroids=ParamDef(True, True, (2,), 0.5),
            thetas=ParamDef(True, True, None),
            range_1=ParamDef(True, True, None, scalable=True),
            range_2=ParamDef(True, True, None, scalable=True),
            color=ParamDef(True, True, (3,)),
            alphas=ParamDef(True, True, None),
        )

    @primitive_property(per_splat=True, cached=True)
    def ranges(self) -> tuple[Float[Tensor, "B N"], Float[Tensor, "B N"]]:
        """Sorted absolute extents per primitive.

        Returns:
            Tuple of (rng_min, rng_max), each (N,).
        """
        rng_1, rng_2 = self.range_1.abs(), self.range_2.abs()
        rng_mask = rng_1 < rng_2
        rng_min = torch.where(rng_mask, rng_1, rng_2)
        rng_max = torch.where(rng_mask, rng_2, rng_1)
        return rng_min, rng_max

    @primitive_property(per_splat=True, cached=True)
    def rng_1(self) -> tuple[Float[Tensor, "B N"]]:
        """Minimum of the two absolute ranges (N,)."""
        return self.ranges[0]

    @primitive_property(per_splat=True, cached=True)
    def rng_2(self) -> tuple[Float[Tensor, "B N"]]:
        """Maximum of the two absolute ranges (N,)."""
        return self.ranges[1]

    @primitive_property(per_splat=True, cached=True)
    def axes(self) -> tuple[Float[Tensor, "B N 2"], Float[Tensor, "B N 2"]]:
        """Perpendicular axes from the star rotation.

        Returns:
            Tuple of (ax_1, ax_2), each (N, 2); ax_2 is ax_1 rotated
            90 degrees counterclockwise.
        """
        c = torch.cos(self.thetas)
        s = torch.sin(self.thetas)
        ax_1 = torch.stack([c, s], dim=-1)
        ax_2 = torch.stack([-s, c], dim=-1)
        return ax_1, ax_2

    @primitive_property(per_splat=True, cached=True)
    def axis_angles(self) -> Float[Tensor, "B N A"]:
        """Angles of the star's axis directions.

        Returns:
            Angles (N, n_axes), evenly spaced over 2*pi starting at
            ``thetas``.
        """
        n = self._n_axes
        return (
            self.thetas[..., None]
            + torch.linspace(
                0, 2 * math.pi, n + 1, device=self.device, dtype=self.thetas.dtype
            )[:-1][None, :]
        )

    @primitive_property(per_splat=True, cached=True)
    def areas(self) -> Float[Tensor, "B N"]:
        """Approximate area of each primitive (2 * |range_1 * range_2|)."""
        return (2 * self.range_1 * self.range_2).abs()

    @primitive_property(per_splat=True, cached=True)
    def scales(self) -> tuple[Float[Tensor, "B N"], Float[Tensor, "B N"]]:
        """Scale parameters used by refinement/splitting.

        Returns:
            Tuple of (range_1, range_2), each (N,).
        """
        return (self.range_1, self.range_2)

    @torch.no_grad()
    def _raw_patch_mask(
        self,
        centers: Float[Tensor, "P 2"],
        patch_sizes: Integer[Tensor, P],
        H: Integer[Tensor, P],
        W: Integer[Tensor, P],
    ) -> Bool[Tensor, "P N"]:
        rng = torch.maximum(self.range_1[0], self.range_2[0])
        unit_patches = patch_sizes / torch.minimum(H, W)
        dists = (centers[:, None, :] - self.centroids[0][None, :, :]).norm(dim=2)
        return dists - unit_patches[:, None] < rng[None, :]

    def _sample_rgb(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np 3"]:
        """Sample per-primitive colors at coordinates.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            RGB tensor (B, Nc, Np, 3): each primitive's constant color.
        """
        B, Nc, _ = co.shape
        color = self.color  # (B, Np, 3)
        return color[:, None, :, :].expand(B, Nc, -1, -1)

    def _sample_weights(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np"]:
        """Sample per-primitive weights at coordinates.

        Exponential falloff of the radial distance over an angle-dependent
        range alternating between the two ranges across ``n_axes`` rays,
        scaled by alpha.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            Weights tensor (B, Nc, Np).
        """
        centroids = self.centroids
        alpha = self.alphas
        thetas = self.thetas
        # Recompute extents on per-splat params (the cached `ranges` property is
        # 1D for regularizers and cannot be indexed by per-row subsets).
        r1, r2 = self.range_1.abs(), self.range_2.abs()
        rng_min = torch.where(r1 < r2, r1, r2)
        rng_max = torch.where(r1 < r2, r2, r1)
        deltas = co[:, :, None, :] - centroids[:, None, :, :]  # (B, Nc, Np, 2)
        dist = deltas.norm(dim=-1)

        angles = (
            torch.atan2(deltas[..., 1], deltas[..., 0]) - thetas[:, None, :]
        ) % (torch.pi / self._n_axes) - (torch.pi / self._n_axes / 2)
        range_weights = 1 - 2 * torch.sin(angles**2) / torch.pi
        angular_ranges = (
            range_weights * rng_min[:, None, :]
            + (1 - range_weights) * rng_max[:, None, :]
        )
        weights = torch.exp(-(dist) / angular_ranges.clamp(min=1e-6))
        return weights * alpha[:, None, :]
