"""Radial-frequency splat primitive with angular ray modulation."""

import math

import torch
from jaxtyping import Bool, Float, Integer
from torch import Tensor

from .base import ParamDef, Primitive, primitive_property
from .initializers.base import Initializer


class RadialFreqInitializer(Initializer):
    """Initializer sampling ``freq`` and ``floor`` for radial frequency splats."""

    def init_param(
        self, name: str, param_shape: tuple[int], per_splat: bool
    ) -> Float[Tensor, "N ..."]:
        """Initialize a parameter tensor.

        Args:
            name: Parameter name.
            param_shape: Shape of the parameter tensor.
            per_splat: Whether the parameter has a per-primitive first dimension.

        Returns:
            Initialized tensor; ``freq`` is scaled by pi, ``floor`` is
            standard normal; other names fall back to ``Initializer``.
        """
        if name == "freq":
            return (torch.randn(param_shape)) * torch.pi
        if name == "floor":
            return torch.randn(param_shape)
        return super().init_param(name, param_shape, per_splat)


class RadialFreqPrimitive(Primitive):
    """Radial-frequency splat: an isotropic Gaussian with angular ray modulation.

    The weight is ``exp(-d**2 / (2*sigma**2)) * modulation * alphas``, where
    ``d = ||co - centroids||`` and
    ``modulation = floor + (1 - floor) * (0.5 * sin(thetas + freq * angle) + 0.5)``
    with ``floor = sigmoid(self.floor)`` and ``angle = atan2(dy, dx)``.
    ``freq`` controls the number of rays and ``thetas`` their phase. The RGB
    color interpolates by the fractional ray phase ``(thetas + angle / pi) % 1``:
    ``color_1 * phase + color_2 * (1 - phase)``.

    Attributes:
        thetas: Phase offset added to ``freq * angle`` (B, N).
        centroids: Center positions in normalized coordinates (B, N, 2).
        sigma: Radial Gaussian scale (B, N).
        floor: Minimum ray modulation before ``sigmoid`` (B, N).
        freq: Angular frequency of the ray modulation (B, N).
        color_1: Color at phase 1 (B, N, 3).
        color_2: Color at phase 0 (B, N, 3).
        alphas: Peak opacity (B, N).
    """

    _sigma_cutoff = 2.5

    @property
    def default_params(self) -> dict[str, ParamDef]:
        """Parameter definitions for this primitive."""
        return dict(
            thetas=ParamDef(True, True, None),
            centroids=ParamDef(True, True, (2,), 0.5),
            sigma=ParamDef(True, True, None, scalable=True),
            floor=ParamDef(True, True, None, scalable=True),
            freq=ParamDef(True, True, None),
            color_1=ParamDef(True, True, (3,)),
            color_2=ParamDef(True, True, (3,)),
            alphas=ParamDef(True, True, None),
        )

    @property
    def default_initializers(self) -> dict[str, Initializer] | Initializer:
        """Default initializer: ``RadialFreqInitializer`` for all parameters."""
        return RadialFreqInitializer()

    @primitive_property(per_splat=True, cached=True)
    def scales(self) -> tuple[Float[Tensor, "B N"], Float[Tensor, "B N"]]:
        """Scale parameters used by refinement/splitting.

        Returns:
            Tuple of (sigma * _sigma_cutoff, sigma * _sigma_cutoff), each (B, N).
        """
        s = self.sigma * self._sigma_cutoff
        return (s, s)

    @primitive_property(per_splat=True, cached=True)
    def areas(self) -> Float[Tensor, "B N"]:
        """Area of the ``_sigma_cutoff``-sigma disc, shape (B, N).

        Equals ``(sigma * _sigma_cutoff)**2 * pi``.
        """
        return (self.sigma * self._sigma_cutoff) ** 2 * math.pi

    @primitive_property(per_splat=True, cached=True)
    def orientations(self) -> Float[Tensor, "B 2 N"]:
        """Unit direction vectors along each primitive's ray phase offset.

        Returns:
            Direction vectors (B, 2, N) computed from thetas as
            ``(cos(2*pi*thetas), sin(2*pi*thetas))``.
        """
        ang = 2 * math.pi * self.thetas
        return torch.stack([torch.cos(ang), torch.sin(ang)], dim=1)

    @torch.no_grad()
    def _raw_patch_mask(
        self,
        centers: Float[Tensor, "P 2"],
        patch_sizes: Integer[Tensor, "P"],
        H: Integer[Tensor, "P"],
        W: Integer[Tensor, "P"],
    ) -> Bool[Tensor, "P N"]:
        unit_patches = patch_sizes / torch.minimum(H, W)
        dists = (centers[:, None, :] - self.centroids[0][None, :, :]).norm(dim=2)
        return (
            dists - unit_patches[:, None] < self._sigma_cutoff * self.sigma[0][None, :]
        )

    def _sample_rgb(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np 3"]:
        """Sample per-primitive colors at coordinates.

        Color interpolates between ``color_1`` and ``color_2`` with the
        ray phase of the coordinate relative to its centroid.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            RGB tensor (B, Nc, Np, 3).
        """
        centroids = self.centroids
        color_1 = self.color_1
        color_2 = self.color_2
        thetas = self.thetas
        deltas = co[:, :, None, :] - centroids[:, None, :, :]  # (B, Nc, Np, 2)
        angles = torch.atan2(deltas[..., 1], deltas[..., 0]) / torch.pi
        phase = (thetas[:, None, :] + angles)[..., None] % 1.0
        return color_1[:, None, :, :] * phase + color_2[:, None, :, :] * (1 - phase)

    def _sample_weights(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> Float[Tensor, "B Nc Np"]:
        """Sample modulated weights at coordinates.

        Computes an isotropic Gaussian falloff on radial distance and
        modulates it by ``sin(thetas + freq * atan2(dy, dx))`` with a
        ``sigmoid(floor)`` floor, then scales by alpha.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            Weights tensor (B, Nc, Np).
        """
        centroids = self.centroids
        sigma = self.sigma
        alpha = self.alphas
        freq = self.freq
        floor = torch.sigmoid(self.floor)
        thetas = self.thetas
        deltas = co[:, :, None, :] - centroids[:, None, :, :]  # (B, Nc, Np, 2)
        dists = deltas.norm(dim=-1)
        angles = torch.atan2(deltas[..., 1], deltas[..., 0])
        phase = thetas[:, None, :] + freq[:, None, :] * angles
        modulation = (0.5 * torch.sin(phase) + 0.5) * (1 - floor[:, None, :]) + floor[:, None, :]
        gauss = torch.exp(-(dists**2) / (2 * sigma[:, None, :] ** 2 + 1e-8))
        return gauss * modulation * alpha[:, None, :]
