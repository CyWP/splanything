"""Anisotropic 2D Gaussian primitive."""


import torch
from jaxtyping import Bool, Float, Integer
from torch import Tensor

from .base import ParamDef, Primitive, primitive_property
from .splitters.base import Splitter


class GaussianSplitter(Splitter):
    """Splitter splitting Gaussians along their dominant axis.

    Halves the dominant sigma, keeps the other, and displaces child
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
        if name not in ("sigma_1", "sigma_2", "centroids"):
            return super().split_vals(name, primitive, split_param)
        p = primitive
        s_mask = p.sigma_1 > p.sigma_2
        if name == "centroids":
            ax_1, ax_2 = p.axes
            ax_1 = ax_1 * p.sigma_1[:, None]
            ax_2 = ax_2 * p.sigma_2[:, None]
            disp = torch.where(s_mask, ax_1, ax_2) / 4
            return split_param + disp, split_param - disp
        if name == "sigma_1":
            new_param = torch.where(s_mask, split_param / 2, split_param)
            return new_param, new_param
        if name == "sigma_2":
            new_param = torch.where(s_mask, split_param, split_param / 2)
            return new_param, new_param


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
    def default_splitters(self) -> dict[str, Splitter]:
        """Default splitter: ``GaussianSplitter`` for all parameters."""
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
