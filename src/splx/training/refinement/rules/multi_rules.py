"""Rules combining multiple filter/split rules via logical modes."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import Literal

import torch
from jaxtyping import Bool, Float
from torch import Tensor

from ....primitives.base import Primitive
from ..base import CriterionProcessor, FilterRule, SplitRule

_logger = logging.getLogger(__name__)

_MODE_FNS: dict[str, Callable] = {
    "AND": lambda masks: functools.reduce(lambda a, b: a & b, masks),
    "OR": lambda masks: functools.reduce(lambda a, b: a | b, masks),
    "XOR": lambda masks: functools.reduce(lambda a, b: a ^ b, masks),
    "NAND": lambda masks: ~functools.reduce(lambda a, b: a & b, masks),
    "NOR": lambda masks: ~functools.reduce(lambda a, b: a | b, masks),
    "XNOR": lambda masks: ~functools.reduce(lambda a, b: a ^ b, masks),
}


class MultiFilterRule(FilterRule):
    """Combine multiple ``FilterRule`` s via a logical mode.

    Each child rule is invoked when the parent fires; their keep masks
    are combined using the chosen mode.

    Modes:
        ``"AND"``  — keep if ALL children keep.
        ``"OR"``   — keep if ANY child keeps.
        ``"XOR"``  — keep if an odd number of children keep.
        ``"NAND"`` — keep unless ALL children keep.
        ``"NOR"`` — keep unless ANY child keeps.
        ``"XNOR"`` — keep if an even number of children keep.

    Attributes:
        rules: Child filter rules.
        mode: Logical combination mode.
        interval: Fire every N invocations of ``__call__``.
    """

    def __init__(
        self,
        rules: list[FilterRule],
        mode: Literal["AND", "OR", "XOR", "NAND", "NOR", "XNOR"] = "AND",
        interval: int = 1,
        processors: list[CriterionProcessor] | None = None,
    ):
        """Store child rules and combination mode.

        Args:
            rules: Child filter rules to combine.
            mode: Logical combination mode (see class docstring).
            interval: Fire every N invocations of ``__call__``.
            processors: Optional processors forwarded to every child rule.
        """
        super().__init__(interval=interval)
        self.rules = list(rules)
        self._mode_fn = _MODE_FNS[mode]
        self.mode = mode
        for processor in processors or []:
            self.add_processor(processor)

    def add_processor(self, processor: CriterionProcessor) -> None:
        """Append a processor to this rule and to every child rule."""
        super().add_processor(processor)
        for rule in self.rules:
            rule.add_processor(processor)

    def register(self, primitive: Primitive) -> None:
        """Register the primitive on this rule and all children.

        Args:
            primitive: Primitive to register.
        """
        super().register(primitive)
        for rule in self.rules:
            rule.register(primitive)

    def unregister(self, primitive: Primitive) -> None:
        """Remove the primitive from this rule and all children.

        Args:
            primitive: Primitive to unregister.
        """
        super().unregister(primitive)
        for rule in self.rules:
            rule.unregister(primitive)

    def criterion(self, primitive: Primitive, **kwargs) -> Float[Tensor, N]:
        """Placeholder criterion; combination happens in ``apply``.

        Args:
            primitive: Primitive to evaluate.

        Returns:
            All-True keep mask (N,).
        """
        return torch.ones(len(primitive), device=primitive.device, dtype=torch.bool)

    def judge(self, criterion: Float[Tensor, N]) -> Bool[Tensor, N] | None:
        """Return the criterion unchanged (unused by ``apply``)."""
        return criterion

    def apply(self, primitive: Primitive, **kwargs) -> Bool[Tensor, N] | None:
        """Invoke child rules and combine their keep masks.

        Args:
            primitive: Primitive to evaluate.

        Returns:
            Combined keep mask (N,), or None if no child fired.
        """
        masks: list[Bool[Tensor, N]] = []
        for rule in self.rules:
            mask = rule(primitive, **kwargs)
            if mask is not None:
                masks.append(mask)
        if not masks:
            return None
        return self._mode_fn(masks)


class MultiSplitRule(SplitRule):
    """Combine multiple ``SplitRule`` s via a logical mode.

    Each child rule is invoked when the parent fires; their split masks
    are combined using the chosen mode.

    Modes:
        ``"AND"``  — split if ALL children split.
        ``"OR"``   — split if ANY child splits.
        ``"XOR"``  — split if an odd number of children split.
        ``"NAND"`` — split unless ALL children split.
        ``"NOR"`` — split unless ANY child splits.
        ``"XNOR"`` — split if an even number of children split.

    Attributes:
        rules: Child split rules.
        mode: Logical combination mode.
        interval: Fire every N invocations of ``__call__``.
    """

    def __init__(
        self,
        rules: list[SplitRule],
        mode: Literal["AND", "OR", "XOR", "NAND", "NOR", "XNOR"] = "OR",
        interval: int = 1,
        processors: list[CriterionProcessor] | None = None,
    ):
        """Store child rules and combination mode.

        Args:
            rules: Child split rules to combine.
            mode: Logical combination mode (see class docstring).
            interval: Fire every N invocations of ``__call__``.
            processors: Optional processors forwarded to every child rule.
        """
        super().__init__(interval=interval)
        self.rules = list(rules)
        self._mode_fn = _MODE_FNS[mode]
        self.mode = mode
        for processor in processors or []:
            self.add_processor(processor)

    def add_processor(self, processor: CriterionProcessor) -> None:
        """Append a processor to this rule and to every child rule."""
        super().add_processor(processor)
        for rule in self.rules:
            rule.add_processor(processor)

    def register(self, primitive: Primitive) -> None:
        """Register the primitive on this rule and all children.

        Args:
            primitive: Primitive to register.
        """
        super().register(primitive)
        for rule in self.rules:
            rule.register(primitive)

    def unregister(self, primitive: Primitive) -> None:
        """Remove the primitive from this rule and all children.

        Args:
            primitive: Primitive to unregister.
        """
        super().unregister(primitive)
        for rule in self.rules:
            rule.unregister(primitive)

    def criterion(self, primitive: Primitive, **kwargs) -> Float[Tensor, N]:
        """Placeholder criterion; combination happens in ``apply``.

        Args:
            primitive: Primitive to evaluate.

        Returns:
            All-True mask (N,).
        """
        return torch.ones(len(primitive), device=primitive.device, dtype=torch.bool)

    def judge(self, criterion: Float[Tensor, N]) -> Bool[Tensor, N]:
        """Return the criterion unchanged (unused by ``apply``)."""
        return criterion > 0

    def apply(self, primitive: Primitive, **kwargs) -> Bool[Tensor, N]:
        """Invoke child rules and combine their split masks.

        Args:
            primitive: Primitive to evaluate.

        Returns:
            Combined split mask (N,); all-False if no child fired.
        """
        masks: list[Bool[Tensor, N]] = []
        for rule in self.rules:
            mask = rule(primitive, **kwargs)
            if mask is not None:
                masks.append(mask)
        if not masks:
            return torch.zeros(
                len(primitive), dtype=torch.bool, device=primitive.device
            )
        return self._mode_fn(masks)
