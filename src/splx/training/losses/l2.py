"""L2 (squared error) loss."""

from jaxtyping import Float
from torch import Tensor

from .base import ReconstructionLoss


class L2Loss(ReconstructionLoss):
    """L2 (Squared Error) loss between the target and the model output."""

    def compute_map(
        self,
        target: Float[Tensor, "B C H W"],
        x: Float[Tensor, "B C H W"],
    ) -> Float[Tensor, "B C H W"]:
        """Return per-pixel squared error.

        Args:
            target: Reference tensor matching *x*.
            x: Model output (B, C, H, W).

        Returns:
            Per-pixel squared error (B, C, H, W).
        """
        return (target - x) ** 2
