"""Regular polygon primitive with axis-projection Gaussian falloff."""

from __future__ import annotations

import math

import torch
from jaxtyping import Bool, Float, Integer
from torch import Tensor

from .base import ParamDef, Primitive, primitive_property
from .initializers.base import (
    InitCtx,
    Initializer,
    init_param,
    rand_alphas,
    rand_angles,
    rand_scales,
    rand_uniform,
)


class PolygonInitializer(Initializer):
    """Initializer for polygon primitives."""

    @init_param
    def thetas(self, ctx: InitCtx): return rand_angles(ctx, "thetas")

    @init_param
    def sigma(self, ctx: InitCtx): return rand_scales(ctx, "sigma")

    @init_param
    def color(self, ctx: InitCtx): return rand_uniform(ctx, "color")

    @init_param
    def alphas(self, ctx: InitCtx): return rand_alphas(ctx, "alphas")


class PolygonPrimitive(Primitive):
    """Regular polygon primitive: Gaussian falloff on the nearest-axis projection.

    Each instance derives ``n_sides`` unit axes from ``thetas`` by rotating a
    reference axis ``(cos(thetas), sin(thetas))`` in regular ``2*pi/n_sides``
    steps around the circle. The weight at a coordinate is a Gaussian falloff
    of the centroid-to-coordinate offset projected onto the axis it most
    closely aligns with — the maximum dot product over the axes, which is
    always the positive-aligned projection. Level sets of that projection are
    regular polygons (intersections of half-planes), so the falloff forms a
    smooth regular polygon.

    Attributes:
        centroids: Center positions in normalized coordinates (B, N, 2).
        thetas: Rotation of the reference axis in radians (B, N).
        sigma: Falloff scale; inradius of the ``exp(-0.5)`` weight level set (B, N).
        color: Per-primitive RGB color (B, N, 3).
        alphas: Peak opacity, attained at the centroid (B, N).
        n_sides: Number of sides (and axes) of each polygon (construction argument).

    Construction:
        PolygonPrimitive(size, n_sides=6, **kwargs): ``n_sides`` sets the polygon
        order (>= 3); other kwargs are forwarded to ``Primitive.__init__``.

    Notes:
        - ``sigma`` is shared by all axes (regular, equiangular polygons).
        - Level set at weight ``w`` is a regular ``n_sides``-gon with
          inradius ``sigma * sqrt(2 * ln(1 / w))`` and circumradius
          ``inradius / cos(pi / n_sides)``; vertices point along the
          bisectors between adjacent axes.
    """

    _sigma_cutoff = 2.5

    def __init__(
        self,
        size: int = 1,
        n_sides: int = 6,
        **kwargs,
    ):
        """Initialize the primitive.

        Args:
            size: Number of primitives.
            n_sides: Number of sides (and axes); must be >= 3.
            **kwargs: Forwarded to ``Primitive.__init__``.

        Raises:
            ValueError: If ``n_sides`` < 3.
        """
        if n_sides < 3:
            raise ValueError(f"n_sides must be >= 3 for a polygon, got {n_sides}.")
        self._n_sides = n_sides
        super().__init__(size=size, **kwargs)

    @property
    def default_initializer(self) -> Initializer:
        """Default initializer: ``PolygonInitializer``."""
        return PolygonInitializer()

    @property
    def default_params(self) -> dict[str, ParamDef]:
        """Parameter definitions for this primitive."""
        return dict(
            centroids=ParamDef(True, True, (2,), 0.5),
            thetas=ParamDef(True, True, None),
            sigma=ParamDef(True, True, None, scalable=True),
            color=ParamDef(True, True, (3,)),
            alphas=ParamDef(True, True, None),
        )

    @primitive_property(per_splat=True, cached=True)
    def axes(self) -> Float[Tensor, "B N A 2"]:
        """Unit axes of each polygon with leading batch axis."""
        steps = torch.arange(
            self._n_sides, device=self.device, dtype=self.thetas.dtype
        )  # (A,)
        angles = self.thetas[..., None] + steps * (2 * math.pi / self._n_sides)
        return torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)

    @primitive_property(per_splat=True, cached=True)
    def circumradii(self) -> Float[Tensor, "B N"]:
        """Circumradius of the ``exp(-0.5)`` weight level set of each polygon.

        Returns:
            out: Circumradii (B, N) = ``sigma / cos(pi / n_sides)``.
        """
        return self.sigma / math.cos(math.pi / self._n_sides)

    @primitive_property(per_splat=True, cached=True)
    def scales(self) -> tuple[Float[Tensor, "B N"], Float[Tensor, "B N"]]:
        """Scale parameters used by refinement/splitting.

        Returns:
            out: Tuple of (sigma * _sigma_cutoff, sigma * _sigma_cutoff),
            each (B, N); the polygon is isotropic so both entries match.
        """
        s = self.sigma * self._sigma_cutoff
        return (s, s)

    @primitive_property(per_splat=True, cached=True)
    def areas(self) -> Float[Tensor, "B N"]:
        """Approximate area of each primitive.

        Returns:
            out: Tensor of shape (B, N) with the area of the cutoff level
            set: ``n_sides * (sigma * _sigma_cutoff)**2 * tan(pi / n_sides)``
            (regular polygon area from its inradius).
        """
        r = self._sigma_cutoff * self.sigma
        return self._n_sides * r**2 * math.tan(math.pi / self._n_sides)

    @torch.no_grad()
    def _raw_patch_mask(
        self,
        centers: Float[Tensor, "P 2"],
        patch_sizes: Integer[Tensor, P],
        H: Integer[Tensor, P],
        W: Integer[Tensor, P],
    ) -> Bool[Tensor, "P N"]:
        """Compute mask for valid patches at given centers.

        Args:
            centers: Patch center coordinates (P, 2).
            patch_sizes: Size of patches (P,).
            H: Image heights (P,).
            W: Image widths (P,).

        Returns:
            out: Bool tensor (P, N) indicating which primitives are valid
            for a given patch, using the cutoff-level circumradius as extent.
        """
        circum = (
            self._sigma_cutoff * self.sigma[0] / math.cos(math.pi / self._n_sides)
        )  # (N,)
        unit_patches = patch_sizes / torch.minimum(H, W)  # (P,)
        dists = (centers[:, None, :] - self.centroids[0][None, :, :]).norm(dim=2)
        return dists - unit_patches[:, None] < circum[None, :]

    def _sample_rgb(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np 3"]:
        """Sample per-primitive colors at coordinates.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            out: RGB tensor (B, Nc, Np, 3): each primitive's constant color.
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

        Gaussian falloff of the offset's projection onto the most closely
        aligned axis (maximum dot product over the ``n_sides`` axes, always
        the positive-aligned projection), scaled by alpha.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            out: Weights tensor (B, Nc, Np).
        """
        centroids = self.centroids
        sigma = self.sigma
        alpha = self.alphas
        axes = self.axes  # (B, Np, A, 2)
        deltas = co[:, :, None, :] - centroids[:, None, :, :]  # (B, Nc, Np, 2)
        dots = torch.einsum("bcpi,bpai->bcpa", deltas, axes)  # (B, Nc, Np, A)
        proj = dots.amax(dim=-1)  # (B, Nc, Np) positive-aligned projection
        weights = torch.exp(-(proj**2) / (2 * sigma[:, None, :] ** 2 + 1e-8))
        return weights * alpha[:, None, :]
