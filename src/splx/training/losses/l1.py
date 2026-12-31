"""L1 (absolute error) loss."""

import torch
from jaxtyping import Float
from torch import Tensor

from .base import ReconstructionLoss


class L1Loss(ReconstructionLoss):
    """L1 (Absolute Error) loss between the target and the model output."""

    def compute_map(
        self,
        target: Float[Tensor, "B C H W"],
        x: Float[Tensor, "B C H W"],
    ) -> Float[Tensor, "B C H W"]:
        """Return per-pixel absolute error.

        Args:
            target: Reference tensor matching *x*.
            x: Model output (B, C, H, W).

        Returns:
            Per-pixel absolute error (B, C, H, W).
        """
        return torch.abs(target - x)
