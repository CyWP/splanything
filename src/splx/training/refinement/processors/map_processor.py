"""Criterion processor sampling a spatial map at primitive coordinates."""

from collections.abc import Callable

from jaxtyping import Float
from torch import Tensor

from ....primitives.base import Primitive
from ....utils.img import ImageTensor
from ..base import CriterionProcessor, RefinementRule, sample_single_map, validate_single_map


class MapCriterionProcessor(CriterionProcessor):
    """Modify a refinement criterion by sampling a spatial map.

    The single-image map (1, 1, H, W) is bilinearly sampled at each
    primitive's coordinate (default: ``"centroids"``), reshaped to match
    the criterion shape, and combined via ``proc_fn`` (default: element-wise
    multiplication).

    Attributes:
        map: Spatial map (1, 1, H, W).
        coords_attr: Attribute name for sampling coordinates
            (default ``"centroids"``).
        proc_fn: Callable ``(map_values, criterion) -> modified_criterion``.
            Defaults to element-wise multiplication.
    """

    def __init__(
        self,
        map: ImageTensor,
        coords_attr: str = "centroids",
        proc_fn: Callable[
            [Float[Tensor, "N"], Float[Tensor, "N ..."]], Float[Tensor, "N ..."]
        ]
        | None = None,
    ):
        """
        Args:
            map: Spatial map (1, 1, H, W).
            coords_attr: Attribute name for sampling coordinates
                (default ``"centroids"``).
            proc_fn: Combination function ``(map, criterion) -> criterion``.
                Defaults to ``map * criterion``.
        """
        self.map = validate_single_map(map)
        self.coords_attr = coords_attr
        self.proc_fn = lambda x, y: x * y if proc_fn is None else proc_fn

    def apply(
        self,
        primitive: Primitive,
        rule: RefinementRule,
        criterion: Float[Tensor, "N ..."],
        **kwargs,
    ) -> Float[Tensor, "N ..."]:
        """Sample map and combine with the criterion.

        Args:
            primitive: Primitive whose coordinates define sample locations.
            rule: Parent refinement rule (unused by default).
            criterion: Per-primitive criterion (N, ...).

        Returns:
            Modified criterion (N, ...).
        """
        sampled = sample_single_map(
            self.map, primitive.parameter(self.coords_attr)
        ).view(criterion.shape)
        return self.proc_fn(sampled, criterion)
