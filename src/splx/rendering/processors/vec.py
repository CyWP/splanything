"""Axis-distance-based weight modulation processor."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from jaxtyping import Float
from torch import Tensor

from ..sample_output import SampleOutput
from .base import SampleProcessor, centroid_diffs

if TYPE_CHECKING:
    from ...primitives.base import Primitive


class VecSampleProcessor(SampleProcessor):
    """Modulates weights using per-axis distances to primitive centroids.

    Computes centroid-to-coordinate difference vectors (optionally against
    fixed reference coordinates) and delegates to ``proc_fn`` with their
    dx/dy components, or falls back to a Gaussian falloff on the minimum
    squared axis distance.
    """

    def __init__(
        self,
        processor: SampleProcessor,
        proc_fn: Callable[[SampleOutput, Primitive, Float[Tensor, "B Nc Np"], Float[Tensor, "B Nc Np"]], SampleOutput] | None = None,
        ref_coords: Float[Tensor, "Nc 2"] | None = None,
    ):
        """Initialize the processor.

        Args:
            processor: Upstream processor applied before this one.
            proc_fn: Optional custom (sample, primitive, dx, dy) ->
                SampleOutput; defaults to Gaussian falloff on the minimum
                squared axis distance.
            ref_coords: Optional fixed reference coordinates (Nc, 2);
                defaults to the sample's own coordinates.
        """
        self._processor = processor
        self._proc_fn = proc_fn
        self._ref_coords = ref_coords

    def process(
        self,
        sample: SampleOutput,
        primitive: Primitive,
    ) -> SampleOutput:
        """Apply the upstream processor, then modulate weights by axis distances.

        Args:
            sample: SampleOutput to transform.
            primitive: Primitive the sample was generated from.

        Returns:
            Transformed SampleOutput.
        """
        diff = centroid_diffs(primitive, sample, self._ref_coords)
        dx = diff[..., 0]
        dy = diff[..., 1]
        return self.process_vec(self._processor(sample, primitive), primitive, dx, dy)

    def process_vec(
        self,
        sample: SampleOutput,
        primitive: Primitive,
        dx: Float[Tensor, "B Nc Np"],
        dy: Float[Tensor, "B Nc Np"],
    ) -> SampleOutput:
        """Modulate weights with precomputed dx/dy components.

        Args:
            sample: SampleOutput to transform.
            primitive: Primitive the sample was generated from.
            dx: Per-primitive x-distance components.
            dy: Per-primitive y-distance components.

        Returns:
            Transformed SampleOutput; by default weights are scaled by
            exp(-min_c(dx^2 + dy^2)) per primitive and batch row.
        """
        if self._proc_fn is not None:
            return self._proc_fn(sample, primitive, dx, dy)
        dists = dx**2 + dy**2
        return SampleOutput(
            rgb=sample.rgb,
            weights=torch.exp(-dists.min(dim=1).values)[:, None, :] * sample.weights,
            co=sample.co,
        )
