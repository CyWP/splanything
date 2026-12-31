"""SSIM loss."""

from typing import Literal

from jaxtyping import Float
from torch import Tensor

from ...utils.img import ImageTensor, ImgUtils, PatchedImage
from .base import ReconstructionLoss


class SSIMLoss(ReconstructionLoss):
    """Structural Similarity Index (SSIM) loss.

    Computes ``1 - SSIM`` per-pixel, where SSIM ∈ [-1, 1] against the
    loss's own target. Loss ∈ [0, 2] (0 = identical). A
    :class:`PatchedImage` target is selected by ``patch_id``; a plain
    :class:`ImageTensor` is resized to the output resolution.

    Attributes:
        kernel_size (int): Gaussian kernel side length.
        sigma (float): Gaussian kernel standard deviation.

    Notes:
        - The Gaussian kernel is registered as a buffer so it moves
          with the module's device automatically.
    """

    def __init__(
        self,
        target: ImageTensor | PatchedImage,
        weight_map: ImageTensor | PatchedImage | None = None,
        reduction: Literal["mean", "sum", "none"] = "mean",
        kernel_size: int = 11,
        sigma: float = 1.5,
    ):
        """Initialize the loss.

        Args:
            target: Reference image the output is compared against.
            weight_map: Optional spatial weight map.
            reduction: Reduction mode — ``"mean"``, ``"sum"``, or ``"none"``.
            kernel_size: Gaussian kernel side length.
            sigma: Gaussian kernel standard deviation.
        """
        super().__init__(target=target, weight_map=weight_map, reduction=reduction)
        self.kernel_size = kernel_size
        self.sigma = sigma
        kernel = ImgUtils.gaussian_kernel(kernel_size, [sigma, sigma])
        self.register_buffer("kernel", kernel)

    def compute_map(
        self,
        target: Float[Tensor, "B C H W"],
        x: Float[Tensor, "B C H W"],
    ) -> Float[Tensor, "B C H W"]:
        """Return per-pixel ``1 - SSIM``.

        Args:
            target: Reference tensor matching *x*.
            x: Model output (B, C, H, W).

        Returns:
            Per-pixel ``1 - SSIM`` (B, C, H, W).
        """
        return 1.0 - ImgUtils.SSIM(x, target, self.kernel)
