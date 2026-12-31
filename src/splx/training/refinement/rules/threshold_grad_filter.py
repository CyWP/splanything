"""Filter rule thresholding an attribute's gradient magnitude."""

from __future__ import annotations

from typing import Literal

from jaxtyping import Bool, Float
from torch import Tensor

from ....primitives.base import Primitive
from ..base import CriterionProcessor, FilterRule


class ThresholdGradFilter(FilterRule):
    """Filter primitives by thresholding the gradient magnitude of a named attribute.

    Reads the gradient of ``attr_name`` from the primitive, computes its
    absolute magnitude, then applies the same threshold logic as
    ``ThresholdFilter``.

    Attributes:
        attr_name: Attribute whose gradient is evaluated (e.g. ``"alphas"``).
        threshold: Scalar threshold for the gradient magnitude.
        comparison: ``"OVER"`` (grad_mag > threshold) or ``"UNDER"`` (grad_mag < threshold).
        method: ``"ALL"`` or ``"ANY"`` for trailing dimensions of the gradient.
        interval: Fire every N invocations.
    """

    def __init__(
        self,
        attr_name: str,
        threshold: float | Float[Tensor, ...],
        comparison: Literal["OVER", "UNDER"] = "OVER",
        method: Literal["ALL", "ANY"] = "ALL",
        interval: int = 10,
        processors: list[CriterionProcessor] | None = None,
    ):
        """Store the threshold configuration.

        Args:
            attr_name: Attribute whose gradient is evaluated.
            threshold: Scalar or per-dimension threshold tensor.
            comparison: ``"OVER"`` or ``"UNDER"`` comparison direction.
            method: ``"ALL"`` or ``"ANY"`` reduction over trailing dims.
            interval: Fire every N invocations of ``__call__``.
            processors: Optional processors applied to the criterion before
                judgement.
        """
        super().__init__(interval=interval, processors=processors)
        self.attr_name = attr_name
        self.threshold = threshold
        self.comparison = comparison
        self.method = method

    def criterion(self, primitive: Primitive, **kwargs) -> Float[Tensor, "N ..."]:
        """Read the absolute gradient of the named attribute.

        Args:
            primitive: Primitive to evaluate.

        Returns:
            Gradient magnitudes (N, ...).
        """
        grad = primitive.parameter(self.attr_name).grad
        return grad.abs()

    def judge(self, criterion: Float[Tensor, "N ..."]) -> Bool[Tensor, N] | None:
        """Threshold the criterion and reduce trailing dimensions.

        Args:
            criterion: Per-primitive gradient magnitudes (N, ...).

        Returns:
            keep: Boolean mask (N,). True = KEEP, False = REMOVE.
        """
        if self.comparison == "OVER":
            result: Bool[Tensor, "N ..."] = criterion > self.threshold
        else:
            result = criterion < self.threshold
        if result.ndim == 1:
            return result
        reduce_dims = tuple(range(1, result.ndim))
        if self.method == "ALL":
            return result.all(dim=reduce_dims)
        return result.any(dim=reduce_dims)
