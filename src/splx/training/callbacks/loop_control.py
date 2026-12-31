"""Epoch-count loop control with optional tqdm progress bar."""


from ..trainer import Trainer
from .base import Callback


class LoopControl(Callback):
    """Training loop control with epoch counting and optional progress bar.

    Manages training duration and, when ``verbose`` is True and ``epochs``
    is positive, updates a tqdm progress bar.
    """

    def __init__(self, epochs: int | None = None, verbose: bool = False):
        """Initialize loop control.

        Args:
            epochs: Optional max epochs. If None, runs until interrupted.
            verbose: If True, display a tqdm progress bar.
        """
        self.epochs = epochs
        self.verbose = verbose
        self._pbar = None

    def _get_pbar(self):
        """Lazy initialization of tqdm progress bar."""
        if (
            self.verbose
            and self._pbar is None
            and self.epochs is not None
            and self.epochs > 0
        ):
            try:
                from tqdm import tqdm

                self._pbar = tqdm(total=self.epochs, desc="Training")
            except ImportError:
                pass
        return self._pbar

    def epoch_end(self, trainer: Trainer) -> None:
        """Update the progress bar if enabled and stop training at the epoch limit."""
        pbar = self._get_pbar()
        if pbar is not None:
            pbar.update(1)
            if hasattr(trainer, "last_loss") and trainer.last_loss is not None:
                pbar.set_postfix({"loss": f"{trainer.last_loss.item():.4f}"})
        if trainer.epoch == self.epochs:
            trainer.stop()
