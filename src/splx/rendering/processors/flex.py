"""Callable-based sample processor."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..sample_output import SampleOutput
from .base import SampleProcessor

if TYPE_CHECKING:
    from ...primitives.base import Splat


class FlexibleSampleProcessor(SampleProcessor):
    """Sample processor wrapping a plain (sample, primitive) callable."""

    def __init__(self, proc_func: Callable[[SampleOutput, Splat], SampleOutput]):
        """Initialize the processor.

        Args:
            proc_func: Callable (sample, primitive) -> SampleOutput.
        """
        self.proc = proc_func

    def process(
        self,
        sample: SampleOutput,
        primitive: Splat,
    ) -> SampleOutput:
        """Apply the wrapped callable.

        Args:
            sample: SampleOutput to transform.
            primitive: Splat the sample was generated from.

        Returns:
            Transformed SampleOutput.
        """
        return self.proc(sample, primitive)
