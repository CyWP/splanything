"""Cubic fan primitive: oriented two-color gradient fans."""

from __future__ import annotations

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


class CubicFanSplitter(Splitter):
    """Splitter splitting cubic fans along their dominant axis.

    Halves the dominant range, keeps the other range, and displaces child
    centroids by a quarter of the dominant axis extent; other parameters
    are split by copying.
    """

    @split_prop
    def dom(self, ctx: SplitCtx) -> Bool[Tensor, "N_split"]:
        """Which range is dominant for each split instance."""
        return ctx.primitive.range_1 > ctx.primitive.range_2

    @split_prop
    def disp(self, ctx: SplitCtx) -> Float[Tensor, "N_split 2"]:
        """Centroid displacement along the dominant axis."""
        ax_1, ax_2 = ctx.primitive.axes
        r_1, r_2 = ctx.primitive.range_1, ctx.primitive.range_2
        return torch.where(self.dom[:, None], ax_1 * r_1[:, None], ax_2 * r_2[:, None]) / 4

    @split_param
    def centroids(self, ctx: SplitCtx):
        c = ctx.copy["centroids"]
        return c + self.disp, c - self.disp

    @split_param
    def range_1(self, ctx: SplitCtx):
        new = torch.where(self.dom, ctx.copy["range_1"] / 2, ctx.copy["range_1"])
        return new, new

    @split_param
    def range_2(self, ctx: SplitCtx):
        new = torch.where(self.dom, ctx.copy["range_2"], ctx.copy["range_2"] / 2)
        return new, new


class CubicFanInitializer(Initializer):
    """Initializer for cubic fan primitives."""

    @init_param
    def thetas(self, ctx: InitCtx): return rand_angles(ctx, "thetas")

    @init_param
    def range_1(self, ctx: InitCtx): return rand_scales(ctx, "range_1")

    @init_param
    def range_2(self, ctx: InitCtx): return rand_scales(ctx, "range_2")

    @init_param
    def color_1(self, ctx: InitCtx): return rand_uniform(ctx, "color_1")

    @init_param
    def color_2(self, ctx: InitCtx): return rand_uniform(ctx, "color_2")

    @init_param
    def alphas(self, ctx: InitCtx): return rand_alphas(ctx, "alphas")

    @init_param
    def ref_axis(self, ctx: InitCtx): return torch.tensor([-1.0, 0.0])


class CubicFanPrimitive(Primitive):
    """Oriented two-color gradient fan.

    ``R`` rotates ``ref_axis`` by ``2 * pi * thetas`` to get two
    perpendicular axes. A coordinate takes ``color_1`` or ``color_2``
    depending on which axis has the larger absolute projection of
    ``co - centroids``. Its weight is the square of the clamped product
    of the linear radial falloff ``1 - |dot| / range`` and the squared
    angular alignment ``(|dot| / ||delta||)**2``, using the dominant
    axis's ``dot`` and ``range``.

    Attributes:
        thetas: Rotation parameter; ``R`` uses angle ``2 * pi * thetas`` (B, N).
        centroids: Center positions in normalized coordinates (B, N, 2).
        range_1: Falloff extent along the first axis (B, N).
        range_2: Falloff extent along the second axis (B, N).
        color_1: Color of the first axis half (B, N, 3).
        color_2: Color of the second axis half (B, N, 3).
        alphas: Opacity (B, N).
        ref_axis: Fixed global reference axis (2,), rotated by ``thetas``.
    """

    @property
    def default_params(self) -> dict[str, ParamDef]:
        """Parameter definitions for this primitive."""
        return dict(
            thetas=ParamDef(True, True, None),
            centroids=ParamDef(True, True, (2,), 0.5),
            range_1=ParamDef(True, True, None, scalable=True),
            range_2=ParamDef(True, True, None, scalable=True),
            color_1=ParamDef(True, True, (3,)),
            color_2=ParamDef(True, True, (3,)),
            alphas=ParamDef(True, True, None),
            ref_axis=ParamDef(False, False, (2,)),
        )

    @property
    def default_initializer(self) -> Initializer:
        """Default initializer: ``CubicFanInitializer``."""
        return CubicFanInitializer()

    @property
    def default_splitter(self) -> Splitter:
        """Default splitter: ``CubicFanSplitter``."""
        return CubicFanSplitter()

    @primitive_property(per_splat=True, cached=True)
    def axes(self) -> tuple[Float[Tensor, "B N 2"], Float[Tensor, "B N 2"]]:
        """Axes ``(ax_1, ax_2)`` from ``R @ ref_axis`` and its 90-degree rotation, each (B, N, 2)."""
        ax_1 = self.R @ self.ref_axis  # (*, N, 2)
        ax_2 = torch.stack([ax_1[..., 1], -ax_1[..., 0]], dim=-1)
        return ax_1, ax_2

    @primitive_property(per_splat=True, cached=True)
    def R(self) -> Float[Tensor, "B N 2 2"]:
        """2D rotation matrices ``R`` from ``2 * pi * thetas``, shape (B, N, 2, 2)."""
        thetas = self.thetas  # (B, N)
        angle = 2 * torch.pi * thetas
        cos, sin = torch.cos(angle), torch.sin(angle)
        return torch.stack([cos, -sin, sin, cos], dim=-1).view(*thetas.shape, 2, 2)

    @primitive_property(per_splat=True, cached=True)
    def areas(self) -> Float[Tensor, "B N"]:
        """Approximate area of each primitive for normalization, shape (B, N).

        Equals ``max(range_1, range_2)**2 * 4`` (the bounding square of the
        dominant-axis support).
        """
        return torch.maximum(self.range_1, self.range_2) ** 2 * 4

    @primitive_property(per_splat=True, cached=True)
    def scales(self) -> tuple[Float[Tensor, "B N"], Float[Tensor, "B N"]]:
        """Scale parameters used by refinement/splitting.

        Returns:
            Tuple of (range_1, range_2), each (B, N).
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
        range_max = torch.maximum(self.range_1[0], self.range_2[0])
        unit_patches = patch_sizes / torch.minimum(H, W)
        dists = (centers[:, None, :] - self.centroids[0][None, :, :]).norm(dim=2)
        return dists - unit_patches[:, None] < range_max[None, :]

    def _sample_rgb(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np 3"]:
        """Sample per-primitive colors at coordinates.

        Returns ``color_1`` or ``color_2`` per primitive depending on
        which gradient axis the coordinate aligns with.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            RGB tensor (B, Nc, Np, 3).
        """
        ax_1, ax_2 = self.axes
        centroids = self.centroids
        color_1 = self.color_1
        color_2 = self.color_2
        deltas = co[:, :, None, :] - centroids[:, None, :, :]  # (B, Nc, Np, 2)
        dot1 = (deltas * ax_1[:, None, :, :]).sum(dim=-1).abs()
        dot2 = (deltas * ax_2[:, None, :, :]).sum(dim=-1).abs()
        axmask = dot1 > dot2
        return torch.where(
            axmask[..., None], color_1[:, None, :, :], color_2[:, None, :, :]
        )

    def _sample_weights(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np"]:
        """Sample per-primitive weights at coordinates.

        Linear falloff from the centroid along the dominant axis over its
        range, times an angular-alignment factor, all squared.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            Weights tensor (B, Nc, Np).
        """
        ax_1, ax_2 = self.axes
        centroids = self.centroids
        range_1 = self.range_1
        range_2 = self.range_2
        deltas = co[:, :, None, :] - centroids[:, None, :, :]  # (B, Nc, Np, 2)
        dists = deltas.norm(dim=-1)
        dot1 = (deltas * ax_1[:, None, :, :]).sum(dim=-1).abs()
        dot2 = (deltas * ax_2[:, None, :, :]).sum(dim=-1).abs()
        axmask = dot1 > dot2
        dots = torch.where(axmask, dot1, dot2)
        ranges = torch.where(axmask, range_1[:, None, :], range_2[:, None, :])
        return (
            (1 - dots / (ranges.abs() + 1e-6)).clamp(0, 1)
            * ((dots / dists.clamp(min=1e-6)) ** 2).clamp(min=1e-6)
        ) ** 2
