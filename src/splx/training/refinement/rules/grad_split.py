"""Split rule based on aggregated parameter gradient magnitudes."""

from __future__ import annotations

from typing import Literal

import torch
from jaxtyping import Bool, Float
from torch import Tensor

from ....primitives.base import Primitive
from ..base import CriterionProcessor, SplitRule


class GradSplit(SplitRule):
    """Split primitives with high gradient magnitude.

    Aggregates the absolute gradient of one or more named attributes
    (summing over trailing dimensions per attribute, then summing across
    attributes), multiplies by ``alphas`` and an optional area-based weight,
    and splits primitives with large values (indicating high-detail regions).

    Attributes:
        threshold: Split threshold on the aggregated gradient.
        attr_names: Attribute(s) whose gradient is evaluated. A single string
            or a list of strings. When ``None``, aggregates gradients from
            all per-splat parameters.
        weight_by: Optional area weighting applied before thresholding:
            ``"none"`` (default), ``"extent"`` (``areas ** 0.5``), or
            ``"area"`` (``areas``).
        interval: Fire every N invocations.
    """

    def __init__(
        self,
        threshold: float = 0.05,
        attr_names: str | list[str] | None = None,
        weight_by: Literal["none", "extent", "area"] = "none",
        interval: int = 10,
        processors: list[CriterionProcessor] | None = None,
    ):
        """Store the split configuration.

        Args:
            threshold: Split threshold on the aggregated gradient.
            attr_names: Attribute name(s) whose gradients are aggregated;
                ``None`` aggregates all per-splat parameter gradients.
            weight_by: Area weighting mode (default ``"none"``).
            interval: Fire every N invocations.
            processors: Optional processors applied to the criterion before
                judgement.

        Raises:
            ValueError: If ``weight_by`` is not a supported mode.
        """
        super().__init__(interval=interval, processors=processors)
        if weight_by not in ("none", "extent", "area"):
            raise ValueError(
                f"Unknown weight_by '{weight_by}'; expected 'none', 'extent', or 'area'."
            )
        self.threshold = threshold
        if isinstance(attr_names, str):
            attr_names = [attr_names]
        self.attr_names = attr_names
        self.weight_by = weight_by

    def _area_weight(self, primitive: Primitive) -> Float[Tensor, "N"]:
        """Return the configured area weight, defaulting to ones."""
        n = len(primitive)
        one = torch.ones((n,), device=primitive.device, dtype=primitive.dtype)
        if self.weight_by == "none" or not hasattr(primitive, "areas"):
            return one
        areas = primitive.parameter("areas")
        return areas if self.weight_by == "area" else areas**0.5

    def criterion(self, primitive: Primitive, **kwargs) -> Float[Tensor, "N"]:
        """Aggregate absolute gradient magnitudes, scaled by alpha and area weight.

        Args:
            primitive: Primitive to evaluate.

        Returns:
            Per-primitive aggregated gradient magnitude (N,).
        """
        grad_mag = torch.zeros(
            (len(primitive),), device=primitive.device, dtype=primitive.dtype
        )
        if self.attr_names is not None:
            for name in self.attr_names:
                param = primitive.parameter(name)
                if param.grad is None:
                    continue
                g = param.grad.abs()
                if g.ndim > 1:
                    g = g.sum(dim=tuple(range(1, g.ndim)))
                grad_mag += g
        else:
            for named, grad in primitive.per_splat_grads():
                g = grad.abs()
                if g.ndim > 1:
                    g = g.sum(dim=tuple(range(1, g.ndim)))
                grad_mag += g
        return grad_mag * primitive.alphas * self._area_weight(primitive)

    def judge(self, criterion: Float[Tensor, "N"]) -> Bool[Tensor, "N"]:
        """Split primitives whose aggregated gradient exceeds the threshold.

        Args:
            criterion: Per-primitive gradient magnitudes (N,).

        Returns:
            split: Boolean mask (N,). True = SPLIT, False = IGNORE.
        """
        return criterion > self.threshold
