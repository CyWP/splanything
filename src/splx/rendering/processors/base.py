"""SampleProcessor interface for transforming SampleOutputs before rasterization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from jaxtyping import Float
from torch import Tensor

from ..sample_output import SampleOutput

if TYPE_CHECKING:
    from ...primitives.base import Primitive


def centroid_diffs(
    primitive: Primitive,
    sample: SampleOutput,
    ref_coords: Float[Tensor, "Nc 2"] | None = None,
) -> Float[Tensor, "B Nc Np 2"]:
    """Centroid-to-coordinate difference vectors in a broadcast context."""
    B = sample.co.shape[0]
    centroids = primitive.centroids  # (B, Np, 2)
    co = sample.co if ref_coords is None else ref_coords
    if co.ndim == 2:
        co = co.unsqueeze(0).expand(B, -1, -1)
    return centroids[:, None, :, :] - co[:, :, None, :]  # (B, Nc, Np, 2)


class SampleProcessor(ABC):
    """
    Callback function for processing SampleOutputs before rasterization.
    """

    @abstractmethod
    def process(
        self,
        sample: SampleOutput,
        primitive: Primitive,
    ) -> SampleOutput:
        """Transform a SampleOutput.

        Args:
            sample: SampleOutput to transform.
            primitive: Primitive the sample was generated from.

        Returns:
            Transformed SampleOutput.
        """

    def __call__(
        self,
        sample: SampleOutput,
        primitive: Primitive,
    ) -> SampleOutput:
        """Dispatch to ``process``.

        Args:
            sample: SampleOutput to transform.
            primitive: Primitive the sample was generated from.

        Returns:
            Transformed SampleOutput.
        """
        return self.process(sample, primitive)
