"""Base classes for image-level loss functions."""

from typing import Literal

from jaxtyping import Float
from torch import Tensor, nn

from ...utils.img import ImageTensor, PatchedImage


class Loss(nn.Module):
    """Base class for image-level loss functions operating on BCHW tensors.

    Subclasses implement ``compute`` to return a per-pixel loss map.
    The base ``forward`` accepts an ``ImageTensor`` or BCHW tensor plus an
    optional ``patch_id``, applies spatial weighting via a resized or
    patch-selected ``weight_map``, and reduces the result to a scalar.

    Subclasses own their own reference targets when needed; the base
    class makes no assumptions about or provisions for a target.

    Attributes:
        weight_map (Optional[ImageTensor | PatchedImage]): Spatial weight map.
        reduction (str): Reduction applied after weighting —
            ``"mean"``, ``"sum"``, or ``"none"``.

    Notes:
        - Subclasses must implement
          ``compute(x, *, patch_id=None) -> Float[Tensor, "B C H W"]``.
        - A :class:`PatchedImage` target or ``weight_map`` is selected by
          ``patch_id``; a plain :class:`ImageTensor` is treated as a single
          patch and resized to the output resolution.
        - Loss weighting (scalar) is the responsibility of the caller;
          subclasses carry no scalar ``weight`` argument or attribute.
    """

    def __init__(
        self,
        weight_map: ImageTensor | PatchedImage | None = None,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ):
        """Initialize the loss.

        Args:
            weight_map: Optional spatial map resized or patch-selected to
                match the loss map before multiplication.
            reduction: How to reduce the weighted loss map —
                ``"mean"`` (default), ``"sum"``, or ``"none"``.
        """
        super().__init__()
        self.weight_map = weight_map
        self.reduction = reduction

    def _resolve_ref(
        self,
        ref: ImageTensor | PatchedImage,
        x: Float[Tensor, "B C H W"],
        patch_id: int | None,
    ) -> Float[Tensor, "B C H W"]:
        """Resolve a target or weight map for the current output patch.

        Args:
            ref: Reference image or patched image.
            x: Rendered output (B, C, H, W).
            patch_id: Patch index into ``ref.coords``.

        Returns:
            Reference tensor on ``x``'s device, matching *x*'s batch and
            spatial dimensions (channels may broadcast, e.g. 1-channel maps).

        Raises:
            ValueError: If a ``PatchedImage`` is used without ``patch_id``,
                or the reference's batch/spatial/channel shape is incompatible
                with *x*.
        """
        if isinstance(ref, PatchedImage):
            if patch_id is None:
                raise ValueError("PatchedImage reference requires a patch_id.")
            tensor = ref.patch(patch_id).to(x.device).image()
        else:
            tensor = ref.to(x.device).resize(*x.shape[-2:]).image()
        if (
            tensor.shape[0] != x.shape[0]
            or tensor.shape[-2:] != x.shape[-2:]
            or tensor.shape[1] not in (1, x.shape[1])
        ):
            raise ValueError(
                f"Reference shape {tuple(tensor.shape)} does not match "
                f"output shape {tuple(x.shape)}."
            )
        return tensor

    def compute(
        self,
        x: Float[Tensor, "B C H W"],
        *,
        patch_id: int | None = None,
    ) -> Float[Tensor, "B C H W"]:
        """Compute per-pixel loss map.

        Args:
            x: Model output (B, C, H, W).
            patch_id: Optional patch index for patch-selected targets.

        Returns:
            Unreduced loss map (B, C, H, W).
        """
        raise NotImplementedError()

    def _reduce(self, x: Tensor) -> Tensor:
        """Apply the configured reduction.

        Args:
            x: Tensor to reduce.

        Returns:
            Reduced tensor (scalar for ``mean``/``sum``, same shape for ``none``).
        """
        if self.reduction == "mean":
            return x.mean()
        if self.reduction == "sum":
            return x.sum()
        return x

    def forward(
        self,
        x: ImageTensor | Float[Tensor, "B C H W"],
        *,
        patch_id: int | None = None,
    ) -> Tensor:
        """Compute the loss, optionally weighted and reduced.

        Args:
            x: Model output as an ``ImageTensor`` or BCHW tensor.
            patch_id: Optional patch index for patch-selected references.

        Returns:
            Loss value (scalar for ``mean``/``sum`` reductions,
            (B, C, H, W) for ``none``).
        """
        tensor = x.image() if isinstance(x, ImageTensor) else x
        out = self.compute(tensor, patch_id=patch_id)
        if self.weight_map is not None:
            w = self._resolve_ref(self.weight_map, tensor, patch_id)
            out = out * w
        return self._reduce(out)


class ReconstructionLoss(Loss):
    """Base for losses comparing the output against an owned reference image.

    The target is selected by ``patch_id`` when it is a :class:`PatchedImage`;
    a plain :class:`ImageTensor` is resized to the output resolution.
    Subclasses implement :meth:`compute_map` on the resolved target and output.
    """

    def __init__(
        self,
        target: ImageTensor | PatchedImage,
        weight_map: ImageTensor | PatchedImage | None = None,
        reduction: Literal["mean", "sum", "none"] = "mean",
    ):
        """Initialize the loss with its reference target.

        Args:
            target: Reference image compared against the model output.
            weight_map: Optional spatial weight map.
            reduction: Reduction mode — ``"mean"``, ``"sum"``, or ``"none"``.
        """
        super().__init__(weight_map=weight_map, reduction=reduction)
        self.target = target

    def compute(
        self,
        x: Float[Tensor, "B C H W"],
        *,
        patch_id: int | None = None,
    ) -> Float[Tensor, "B C H W"]:
        """Resolve the target and delegate to :meth:`compute_map`.

        Args:
            x: Model output (B, C, H, W).
            patch_id: Patch index for a :class:`PatchedImage` target.

        Returns:
            Unreduced loss map (B, C, H, W).
        """
        target = self._resolve_ref(self.target, x, patch_id)
        return self.compute_map(target, x)

    def compute_map(
        self,
        target: Float[Tensor, "B C H W"],
        x: Float[Tensor, "B C H W"],
    ) -> Float[Tensor, "B C H W"]:
        """Compute the per-pixel loss map from resolved target and output.

        Args:
            target: Reference tensor matching *x* in shape and device.
            x: Model output (B, C, H, W).

        Returns:
            Unreduced loss map (B, C, H, W).
        """
        raise NotImplementedError()
