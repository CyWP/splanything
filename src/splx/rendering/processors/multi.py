"""Weighted blending of multiple sample processors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ...utils.img import ImageTensor
from ..sample_output import SampleOutput
from .base import SampleProcessor

if TYPE_CHECKING:
    from ...primitives.base import Primitive


class MultiSampleProcessor(SampleProcessor):
    """Blends multiple sample processors with per-coordinate weights.

    Each processor's output RGB and weights are weighted either by a
    scalar or by per-coordinate weights sampled from a ImageTensor mask at
    the sample coordinates, then summed (optionally normalized by the
    weight sum).
    """

    def __init__(
        self,
        processors: list[tuple[SampleProcessor, float | ImageTensor]],
        normalize_weights: bool = False,
    ):
        """Initialize the processor.

        Args:
            processors: List of (processor, weight) pairs; weight is a
                float or a ImageTensor mask sampled at the sample coordinates.
            normalize_weights: If True, divide the blended outputs by the
                summed weights per coordinate.
        """
        self._processors = [p for p, _ in processors]
        self._weights = [w for _, w in processors]
        self._normalize_weights = normalize_weights

    def process(
        self,
        sample: SampleOutput,
        primitive: Primitive,
    ) -> SampleOutput:
        """Blend processor outputs by their weights.

        Args:
            sample: SampleOutput to transform.
            primitive: Primitive the sample was generated from.

        Returns:
            Transformed SampleOutput blended across processors.
        """
        rgb = torch.zeros_like(sample.rgb)
        weights = torch.zeros_like(sample.weights)
        B, Nc = sample.co.shape[:2]
        if self._normalize_weights:
            cum_weights = torch.zeros(
                (B, Nc, 1),
                device=sample.rgb.device,
                dtype=sample.rgb.dtype,
            )
        for proc, w in zip(self._processors, self._weights):
            processed = proc(sample, primitive)
            if isinstance(w, ImageTensor):
                weight = (
                    w.mask_sample(sample.co.reshape(B * Nc, 2))
                    .squeeze(0)
                    .squeeze(-1)
                    .view(B, Nc, 1)
                )
            else:
                weight = torch.tensor(
                    w, device=sample.rgb.device, dtype=sample.rgb.dtype
                )
            rgb += weight[..., None] * processed.rgb
            weights += weight * processed.weights
            if self._normalize_weights:
                cum_weights += weight
        if self._normalize_weights:
            rgb /= cum_weights[..., None]
            weights /= cum_weights
        return SampleOutput(rgb=rgb, weights=weights, co=sample.co)
