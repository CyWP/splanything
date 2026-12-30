"""Regularizer base class for primitive parameters."""


from jaxtyping import Float
from torch import Tensor, nn

from ...primitives.base import Primitive
from ...utils.img import ImageTensor


class Regularizer(nn.Module):
    """Base class for primitive regularizers.

    A Regularizer computes a scalar value penalising some structural
    property of a ``Primitive``'s parameters (e.g., per-attribute
    spread or attribute range).

    Notes:
        - Subclasses must implement ``compute(primitive)`` returning a
          per-primitive tensor of shape ``Float[Tensor, " N"]`` (one
          value per primitive). ``forward`` reduces to a scalar by
          averaging across primitives (after the optional
          ``weight_map`` sampling).
        - Optional spatial weighting via ``weight_map``: when set, the
          map is sampled at the primitive's centroids (or at an
          explicit ``co`` if provided) and the sampled values
          multiply the result. Useful when regularization strength
          should vary spatially (e.g., encourage proximity more in
          detailed regions).
        - Regularizer weighting (scalar) is the responsibility of the
          caller; subclasses carry no scalar ``weight`` argument or
          attribute.
    """

    def __init__(
        self,
        weight_map: ImageTensor | None = None,
        coords_attr: str = "adjusted_coords",
    ):
        """Initialize the regularizer.

        Args:
            weight_map: Optional spatial map (B, 1, H, W) sampled at
                the primitive's centroids (or at the ``co`` passed to
                ``forward``) to spatially weight the regularization.
                Not premultiplied by any scalar weight.
        """
        super().__init__()
        self.weight_map = weight_map
        self._coords_attr = coords_attr

    @staticmethod
    def _attr(primitive: Primitive, name: str) -> Tensor:
        """Fetch a per-splat parameter or property with the leading axis removed.

        Both per-splat parameters and properties always carry a leading
        sampling axis ``B``, so ``[0]`` is unambiguous for either.
        """
        return primitive.parameter(name)[0]

    def compute(self, primitive: Primitive) -> Float[Tensor, " N"]:
        """Compute unweighted per-primitive regularization values.

        Args:
            primitive: Primitive whose parameters are evaluated.

        Returns:
            Per-primitive regularization tensor of shape ``(N,)``.
            ``forward`` reduces this to a scalar by averaging across
            primitives (after the optional ``weight_map`` sampling).
        """
        raise NotImplementedError()

    def forward(
        self,
        primitive: Primitive,
        co: Float[Tensor, "N 2"] | None = None,
        weight_map: ImageTensor | None = None,
        **kwargs,
    ) -> Float[Tensor, ""]:
        """Compute the regularization, optionally weighted by ``weight_map``.

        Args:
            primitive: Primitive whose parameters are evaluated.
            co: Optional coordinates used to sample ``weight_map``.
                Defaults to ``primitive.centroids`` when ``weight_map``
                is set and ``co`` is not provided.
            **kwargs: Accepted for call-site compatibility; unused by
                the base implementation.

        Returns:
            Regularization value (scalar when ``weight_map`` is
            unused; otherwise broadcasted against the sampled weight
            tensor).
        """
        out = self.compute(primitive)
        if self.weight_map is not None:
            sample_at = (
                self._attr(primitive, self._coords_attr) if co is None else co
            )
            out = out * self.weight_map.mask_sample(sample_at)[0].squeeze(-1)
        return out.mean()
