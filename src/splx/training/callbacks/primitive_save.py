"""Callback saving the primitive state at end of training."""

import logging

import torch

from ..trainer import Trainer
from .base import Callback

_logger = logging.getLogger(__name__)


class PrimitiveSave(Callback):
    """Save primitive state at end of training.

    Saves the primitive's state_dict to a file when training completes.
    """

    def __init__(self, path: str):
        """Initialize primitive save callback.

        Args:
            path: File path to save state to.
        """
        self.path = path

    def train_end(self, trainer: Trainer) -> None:
        """Save primitive state."""
        try:
            torch.save(trainer.primitive.state_dict(), self.path)
            _logger.info(f"Primitive saved to {self.path}")
        except Exception as e:
            _logger.error(f"Failed to save primitive: {e}")
