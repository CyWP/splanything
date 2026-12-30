"""Weighted blending of multiple rasterizers."""


import torch
from jaxtyping import Float
from torch import Tensor

from ...utils.img import ImageTensor
from ..sample_output import SampleOutput
from .base import Rasterizer


class MultiRasterizer(Rasterizer):
    """Blends multiple rasterizers with per-coordinate weights.

    Each sub-rasterizer's RGBA output is weighted either by a scalar or
    by per-coordinate weights sampled from a ImageTensor mask at the sample
    coordinates, then summed (optionally normalized by the weight sum).
    """

    def __init__(
        self,
        rasterizers: list[tuple[Rasterizer, float | ImageTensor]],
        normalize_weights: bool = False,
    ):
        """Initialize the rasterizer.

        Args:
            rasterizers: List of (rasterizer, weight) pairs; weight is a
                float or a ImageTensor mask sampled at the sample coordinates.
            normalize_weights: If True, divide the blended output by the
                summed weights per coordinate.
        """
        self._rasterizers = [r for r, _ in rasterizers]
        self._weights = [w for _, w in rasterizers]
        self._normalize_weights = normalize_weights

    def rasterize(self, sample: SampleOutput, **kwargs) -> Float[Tensor, "B Nc 4"]:
        """Blend sub-rasterizer outputs by their weights.

        Args:
            sample: SampleOutput with rgb (B, Nc, Np, 3),
                weights (B, Nc, Np), co (B, Nc, 2).

        Returns:
            RGBA tensor (B, Nc, 4) blended across sub-rasterizers.
        """
        B, Nc = sample.co.shape[:2]
        out = torch.zeros(
            (B, Nc, 4), device=sample.rgb.device, dtype=sample.rgb.dtype
        )
        if self._normalize_weights:
            cum_weights = torch.zeros(
                (B, Nc, 1), device=sample.rgb.device, dtype=sample.rgb.dtype
            )
        for r, w in zip(self._rasterizers, self._weights):
            rasterized = r(sample)
            if isinstance(w, ImageTensor):
                weight = (
                    w.mask_sample(sample.co.reshape(B * Nc, 2))
                    .squeeze(0)
                    .squeeze(-1)
                    .view(B, Nc, 1)
                )
            else:
                weight = w
            out += weight * rasterized
            if self._normalize_weights:
                cum_weights += weight
        if self._normalize_weights:
            out /= cum_weights
        return out
