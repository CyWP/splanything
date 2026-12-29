"""Cubic fan primitive: oriented two-color gradient fans."""

from __future__ import annotations

import torch
from jaxtyping import Bool, Float, Integer
from torch import Tensor

from .base import ParamDef, Primitive, primitive_property
from .splitters.base import Splitter


class CubicFanSplitter(Splitter):
    """Splitter splitting cubic fans along their dominant axis.

    Halves the dominant range, keeps the other range, and displaces child
    centroids by a quarter of the dominant axis extent; other parameters
    fall back to ``Splitter.split_vals``.
    """

    def split_vals(
        self, name: str, primitive: Primitive, split_param: Float[Tensor, "N_split ..."]
    ) -> tuple[Float[Tensor, "N_split ..."], Float[Tensor, "N_split ..."]]:
        """Compute child parameter values for instances being split.

        Args:
            name: Parameter name being split.
            primitive: Primitive being split, with the split instances
                masked in.
            split_param: Parameter values of the instances being split.

        Returns:
            Tuple of two tensors (N_split, ...): values for the retained
            rows and the appended split rows.
        """
        if name not in ("range_1", "range_2", "centroids"):
            return super().split_vals(name, primitive, split_param)
        p = primitive
        r_mask = p.range_1 > p.range_2
        if name == "range_1":
            new_param = torch.where(r_mask, split_param / 2, split_param)
            return new_param, new_param
        if name == "range_2":
            new_param = torch.where(r_mask, split_param, split_param / 2)
            return new_param, new_param
        if name == "centroids":
            ax_1, ax_2 = p.axes
            ax_1 = ax_1 * p.range_1[:, None]
            ax_2 = ax_2 * p.range_2[:, None]
            disp = torch.where(r_mask[:, None].repeat(1, 2), ax_1, ax_2) / 4
            return split_param + disp, split_param - disp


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
    def default_splitters(self) -> dict[str, Splitter]:
        """Default splitter: ``CubicFanSplitter`` for all parameters."""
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
