"""Split rule sampling a spatial probability map at primitive coordinates."""

from __future__ import annotations

import torch
from jaxtyping import Bool, Float
from torch import Tensor

from ....primitives.base import Primitive
from ....utils.img import ImageTensor
from ..base import CriterionProcessor, SplitRule, sample_single_map, validate_single_map


class MapSplit(SplitRule):
    """Split primitives by sampling a spatial probability map at coordinates.

    The single-image map (1, 1, H, W) is bilinearly sampled at each
    primitive's coordinate (default: ``"centroids"``). Each primitive is
    independently split or ignored via a Bernoulli draw against its sampled
    probability.

    Attributes:
        map: Probability map (1, 1, H, W) with values in [0, 1].
        coords_attr: Attribute name for sampling coordinates
            (default ``"centroids"``).
        interval: Fire every N invocations.
    """

    def __init__(
        self,
        map: ImageTensor,
        coords_attr: str = "centroids",
        interval: int = 1,
        processors: list[CriterionProcessor] | None = None,
    ):
        """
        Args:
            map: Probability map (1, 1, H, W), values in [0, 1].
            coords_attr: Attribute name for sampling coordinates
                (default ``"centroids"``).
            interval: Fire every N invocations (default 1).
            processors: Optional processors applied to the criterion before
                judgement.
        """
        super().__init__(interval=interval, processors=processors)
        self.map = validate_single_map(map)
        self.coords_attr = coords_attr

    def criterion(self, primitive: Primitive, **kwargs) -> Float[Tensor, N]:
        """Sample the probability map at each primitive's coordinates.

        Args:
            primitive: Primitive whose coordinates define sample locations.

        Returns:
            Per-primitive probabilities (N,).
        """
        return sample_single_map(self.map, primitive.parameter(self.coords_attr))

    def judge(self, criterion: Float[Tensor, N]) -> Bool[Tensor, N]:
        """Decide which primitives to split.

        Args:
            criterion: Per-primitive probabilities (N,) in [0, 1].

        Returns:
            split: Boolean mask (N,). True = SPLIT, False = IGNORE.
        """
        return torch.bernoulli(criterion).bool()
