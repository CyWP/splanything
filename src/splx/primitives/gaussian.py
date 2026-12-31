"""Anisotropic 2D Gaussian primitive."""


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
from .splitters.base import SplitCtx, Splitter, split_param, split_prop


class GaussianSplitter(Splitter):
    """Splitter splitting Gaussians along their dominant axis.

    Halves the dominant sigma, keeps the other, and displaces child
    centroids by a quarter of the dominant axis extent; other parameters
    are split by copying.
    """

    @split_prop
    def dom(self, ctx: SplitCtx) -> Bool[Tensor, "N_split"]:
        """Which sigma is dominant for each split instance."""
        return ctx.primitive.sigma_1 > ctx.primitive.sigma_2

    @split_prop
    def disp(self, ctx: SplitCtx) -> Float[Tensor, "N_split 2"]:
        """Centroid displacement along the dominant axis."""
        ax_1, ax_2 = ctx.primitive.axes
        s_1, s_2 = ctx.primitive.sigma_1, ctx.primitive.sigma_2
        return torch.where(self.dom[:, None], ax_1 * s_1[:, None], ax_2 * s_2[:, None]) / 4

    @split_param
    def centroids(self, ctx: SplitCtx):
        c = ctx.copy["centroids"]
        return c + self.disp, c - self.disp

    @split_param
    def sigma_1(self, ctx: SplitCtx):
        new = torch.where(self.dom, ctx.copy["sigma_1"] / 2, ctx.copy["sigma_1"])
        return new, new

    @split_param
    def sigma_2(self, ctx: SplitCtx):
        new = torch.where(self.dom, ctx.copy["sigma_2"], ctx.copy["sigma_2"] / 2)
        return new, new


class GaussianInitializer(Initializer):
    """Initializer for Gaussian primitives."""

    @init_param
    def thetas(self, ctx: InitCtx): return rand_angles(ctx, "thetas")

    @init_param
    def sigma_1(self, ctx: InitCtx): return rand_scales(ctx, "sigma_1")

    @init_param
    def sigma_2(self, ctx: InitCtx): return rand_scales(ctx, "sigma_2")

    @init_param
    def color(self, ctx: InitCtx): return rand_uniform(ctx, "color")

    @init_param
    def alphas(self, ctx: InitCtx): return rand_alphas(ctx, "alphas")

    @init_param
    def ref_axis(self, ctx: InitCtx): return torch.tensor([-1.0, 0.0])


class GaussianPrimitive(Primitive):
    """Anisotropic 2D Gaussian splat with a constant per-splat color.

    Weight at coordinate ``co`` is ``alpha * exp(-dot1**2 / (2*sigma_1**2))
    * exp(-dot2**2 / (2*sigma_2**2))``, where ``dot1``/``dot2`` are the
    absolute projections of ``co - centroids`` onto the two rotated axes.
    ``R`` rotates ``ref_axis`` by ``2 * pi * thetas``.

    Attributes:
        thetas: Rotation parameter; ``R`` uses angle ``2 * pi * thetas`` (B, N).
        centroids: Center positions in normalized coordinates (B, N, 2).
        sigma_1: Standard deviation along the first axis (B, N).
        sigma_2: Standard deviation along the second axis (B, N).
        color: Per-primitive RGB color (B, N, 3).
        alphas: Peak opacity (B, N).
        ref_axis: Fixed global reference axis (2,), rotated by ``thetas``.
    """

    _sigma_cutoff = 2.5

    @property
    def default_params(self) -> dict[str, ParamDef]:
        """Parameter definitions for this primitive."""
        return dict(
            thetas=ParamDef(True, True, None),
            centroids=ParamDef(True, True, (2,), 0.5),
            sigma_1=ParamDef(True, True, None, scalable=True),
            sigma_2=ParamDef(True, True, None, scalable=True),
            color=ParamDef(True, True, (3,)),
            alphas=ParamDef(True, True, None),
            ref_axis=ParamDef(False, False, (2,)),
        )

    @property
    def default_initializer(self) -> Initializer:
        """Default initializer: ``GaussianInitializer``."""
        return GaussianInitializer()

    @property
    def default_splitter(self) -> Splitter:
        """Default splitter: ``GaussianSplitter``."""
        return GaussianSplitter()

    @primitive_property(per_splat=True, cached=True)
    def scales(self) -> tuple[Float[Tensor, "B N"], Float[Tensor, "B N"]]:
        """Scale parameters used by refinement/splitting.

        Returns:
            Tuple of (sigma_1, sigma_2), each (B, N).
        """
        return (self.sigma_1, self.sigma_2)

    @primitive_property(per_splat=True, cached=True)
    def R(self) -> Float[Tensor, "B N 2 2"]:
        """2D rotation matrices ``R`` from ``2 * pi * thetas``, shape (B, N, 2, 2)."""
        thetas = self.thetas  # (B, N)
        angle = 2 * torch.pi * thetas
        cos, sin = torch.cos(angle), torch.sin(angle)
        return torch.stack([cos, -sin, sin, cos], dim=-1).view(*thetas.shape, 2, 2)

    @primitive_property(per_splat=True, cached=True)
    def axes(self) -> tuple[Float[Tensor, "B N 2"], Float[Tensor, "B N 2"]]:
        """Axes ``(ax_1, ax_2)`` from ``R @ ref_axis`` and its 90-degree rotation, each (B, N, 2)."""
        ax_1 = self.R @ self.ref_axis  # (*, N, 2)
        ax_2 = torch.stack([ax_1[..., 1], -ax_1[..., 0]], dim=-1)
        return ax_1, ax_2

    @primitive_property(per_splat=True, cached=True)
    def areas(self) -> Float[Tensor, "B N"]:
        """Area of the ``_sigma_cutoff``-sigma ellipse, shape (B, N).

        Equals ``sigma_1 * sigma_2 * _sigma_cutoff**2 * pi``.
        """
        return self.sigma_1 * self.sigma_2 * self._sigma_cutoff**2 * torch.pi

    @torch.no_grad()
    def _raw_patch_mask(
        self,
        centers: Float[Tensor, "P 2"],
        patch_sizes: Integer[Tensor, "P"],
        H: Integer[Tensor, "P"],
        W: Integer[Tensor, "P"],
    ) -> Bool[Tensor, "P N"]:
        sig = torch.maximum(self.sigma_1[0], self.sigma_2[0])
        unit_patches = patch_sizes / torch.minimum(H, W)
        dists = (centers[:, None, :] - self.centroids[0][None, :, :]).norm(dim=2)
        return dists - unit_patches[:, None] < self._sigma_cutoff * sig[None, :]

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

        Anisotropic Gaussian falloff along the rotated axes, scaled by
        alpha.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            Weights tensor (B, Nc, Np).
        """
        centroids = self.centroids  # (B, Np, 2)
        sigma_1 = self.sigma_1
        sigma_2 = self.sigma_2
        alpha = self.alphas
        ax_1, ax_2 = self.axes
        deltas = co[:, :, None, :] - centroids[:, None, :, :]  # (B, Nc, Np, 2)
        dot1 = (deltas * ax_1[:, None, :, :]).sum(dim=-1).abs()
        dot2 = (deltas * ax_2[:, None, :, :]).sum(dim=-1).abs()
        return (
            torch.exp(-(dot1**2) / (2 * sigma_1[:, None, :] ** 2 + 1e-8))
            * torch.exp(-(dot2**2) / (2 * sigma_2[:, None, :] ** 2 + 1e-8))
            * alpha[:, None, :]
        )
