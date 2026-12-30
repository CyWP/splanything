"""ImageTensor-mask-modulated weight processor."""

from __future__ import annotations

from collections.abc import Callable

from jaxtyping import Float
from torch import Tensor

from ...utils.img import ImageTensor
from .base import SampleOutput, SampleProcessor


class MappedSampleProcessor(SampleProcessor):
    """Scales weights by per-primitive lookups of a ImageTensor map.

    Samples a ImageTensor map at each primitive's coordinates (attribute
    selectable) and multiplies the sample weights by the sampled values.
    """

    def __init__(
        self,
        processor: SampleProcessor,
        proc_map: ImageTensor,
        proc_fn: Callable[[SampleOutput, Primitive, Float[Tensor, Np]], SampleOutput] | None = None,
        coords_attr: str = "adjusted_coords",
    ):
        """Initialize the processor.

        Args:
            processor: Upstream processor applied before this one.
            proc_map: ImageTensor map sampled at the primitive coordinates.
            proc_fn: Optional custom (sample, primitive, sampled_vals) ->
                SampleOutput; defaults to multiplying weights by the
                sampled values.
            coords_attr: Primitive attribute providing coordinates (N, 2)
                for sampling ``proc_map``.
        """
        self._processor = processor
        self._map = proc_map
        self._proc_fn = proc_fn
        self._coords_attr = coords_attr

    def process(
        self,
        sample: SampleOutput,
        primitive: Primitive,
    ) -> SampleOutput:
        """Apply the upstream processor, then scale weights by the map lookup.

        Args:
            sample: SampleOutput to transform.
            primitive: Primitive the sample was generated from.

        Returns:
            Transformed SampleOutput.
        """
        coords = primitive.parameter(self._coords_attr)
        if coords.ndim == 3:
            B, Np, _ = coords.shape
            sampled = (
                self._map.mask_sample(coords.reshape(B * Np, 2))
                .squeeze(0)
                .squeeze(-1)
                .view(B, Np)
            )
        else:
            sampled = self._map.mask_sample(coords).squeeze(0).squeeze(-1)
        return self.process_map(self._processor(sample, primitive), primitive, sampled)

    def process_map(
        self,
        sample: SampleOutput,
        primitive: Primitive,
        sampled_vals: Float[Tensor, Np],
    ) -> SampleOutput:
        """Scale weights by per-primitive sampled map values.

        Args:
            sample: SampleOutput to transform.
            primitive: Primitive the sample was generated from.
            sampled_vals: Per-primitive map samples (Np,).

        Returns:
            Transformed SampleOutput with weights scaled per primitive.
        """
        if self._proc_fn is not None:
            return self._proc_fn(sample, primitive, sampled_vals)
        scale = (
            sampled_vals
            if sampled_vals.ndim == 1
            else sampled_vals[:, None, :]
        )
        return SampleOutput(
            rgb=sample.rgb, weights=sample.weights * scale, co=sample.co
        )
