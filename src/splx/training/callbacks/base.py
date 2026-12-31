"""Callback base class with one hook per training stage."""

from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..trainer import Trainer


class Callback(ABC):
    """Base class for training callbacks.

    Override the methods for the stages at which the callback should act;
    all other hooks are no-ops.
    """

    def train_start(self, trainer: Trainer) -> None:
        """Called when training starts."""

    def train_end(self, trainer: Trainer) -> None:
        """Called when training ends."""

    def epoch_start(self, trainer: Trainer) -> None:
        """Called at the start of each epoch."""

    def epoch_end(self, trainer: Trainer) -> None:
        """Called at the end of each epoch."""

    def pre_step(self, trainer: Trainer) -> None:
        """Called before the optimizer step."""

    def batch_start(self, trainer: Trainer) -> None:
        """Called at the start of a batch."""

    def batch_end(self, trainer: Trainer) -> None:
        """Called at the end of a batch."""
