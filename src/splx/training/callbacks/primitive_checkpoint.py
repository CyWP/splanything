"""Callback saving primitive checkpoints at a fixed epoch interval."""

import logging

from ..trainer import Trainer
from .base import Callback

_logger = logging.getLogger(__name__)


class PrimitiveCheckpoint(Callback):
    """Save primitive checkpoint at specified interval.

    Saves the primitive's state_dict to the trainer's run folder
    at regular intervals during training.
    """

    def __init__(self, interval: int = 10):
        """Initialize primitive checkpoint callback.

        Args:
            interval: Save checkpoint every N epochs (default: 10).
        """
        self.interval = max(interval, 1)

    def epoch_end(self, trainer: Trainer) -> None:
        """Save checkpoint if epoch matches interval."""
        if trainer.epoch % self.interval == 0:
            trainer.save_checkpoint(epoch=trainer.epoch)
