"""Structured boolean masks for refinement judgements over a primitive tree."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any

from jaxtyping import Bool
from torch import Tensor

SUBPARAM_SEP = "$$"
CHILD_SEP = "^^"


def join_path(path: tuple[str, ...], name: str) -> str:
    """Encode a child path and parameter name into a flat string key."""
    return SUBPARAM_SEP.join((*path, name))


def split_path(key: str) -> tuple[str, str] | None:
    """Split a ``<child>$$<param>`` key into its child path and parameter name."""
    if SUBPARAM_SEP not in key:
        return None
    child_path, name = key.split(SUBPARAM_SEP, 1)
    return child_path, name


class RefinementMask(ABC):
    """Boolean judgement over full, unmasked splat rows of a primitive tree.

    A leaf holds a 1D mask for one ``Splat``'s rows; a branch holds one
    submask per child primitive. Masks are always sized to the full parameter
    set, independent of any active sampling mask.
    """

    @staticmethod
    def coerce(value: Any) -> RefinementMask | None:
        """Wrap a raw bool tensor, dict of submasks, or existing mask.

        Args:
            value: ``None``, a 1D bool tensor, a dict keyed by child name,
                or a :class:`RefinementMask`.

        Returns:
            The corresponding mask, or None if nothing is covered.
        """
        if value is None:
            return None
        if isinstance(value, RefinementMask):
            return value
        if isinstance(value, Tensor):
            return LeafMask(value)
        if isinstance(value, dict):
            children = {}
            for name, sub in value.items():
                mask = RefinementMask.coerce(sub)
                if mask is not None:
                    children[name] = mask
            return BranchMask(children) if children else None
        raise TypeError(f"Unsupported refinement mask: {type(value).__name__}")

    @abstractmethod
    def reindex(self, keep: RefinementMask | None) -> RefinementMask:
        """Re-index this judgement into post-filter row space.

        Args:
            keep: Filter mask applied before this judgement was executed, or
                None if no rows were filtered.

        Returns:
            Mask indexed by ``keep`` wherever covered.
        """

    @abstractmethod
    def for_group(self, path: tuple[str, ...]) -> Bool[Tensor, "N"] | None:
        """Return the leaf mask covering an optimizer group path, if any.

        Args:
            path: Child keys from the mask root followed by the final
                parameter name.

        Returns:
            Leaf bool tensor, or None when this mask does not cover ``path``.
        """

    @abstractmethod
    def as_leaf(self) -> Bool[Tensor, "N"]:
        """Return the leaf bool tensor, raising if this is a branch."""


class LeafMask(RefinementMask):
    """Judgement over the rows of one ``Splat``."""

    def __init__(self, mask: Bool[Tensor, "N"]):
        """Store a 1D boolean mask."""
        self.mask = mask

    def reindex(self, keep: RefinementMask | None) -> LeafMask:
        """Index this mask by the leaf keep mask, passing through on mismatch."""
        if keep is None or not isinstance(keep, LeafMask):
            return self
        return LeafMask(self.mask[keep.mask])

    def for_group(self, path: tuple[str, ...]) -> Bool[Tensor, "N"] | None:
        """Return this mask for its own primitive's parameter paths."""
        return self.mask if len(path) <= 1 else None

    def as_leaf(self) -> Bool[Tensor, "N"]:
        """Return the stored boolean mask."""
        return self.mask


class BranchMask(RefinementMask):
    """Judgements over named child primitives."""

    def __init__(self, children: dict[str, RefinementMask]):
        """Store submasks keyed by child name."""
        self.children = children

    def items(self) -> Iterator[tuple[str, RefinementMask]]:
        """Iterate over ``(child_name, submask)`` pairs."""
        return iter(self.children.items())

    def reindex(self, keep: RefinementMask | None) -> BranchMask:
        """Re-index each covered child by its corresponding keep submask."""
        if keep is None or not isinstance(keep, BranchMask):
            return self
        out = {}
        for name, sub in self.children.items():
            k = keep.children.get(name)
            out[name] = sub if k is None else sub.reindex(k)
        return BranchMask(out)

    def for_group(self, path: tuple[str, ...]) -> Bool[Tensor, "N"] | None:
        """Walk ``path`` through child submasks."""
        if not path:
            return None
        head, *tail = path
        sub = self.children.get(head)
        return None if sub is None else sub.for_group(tuple(tail))

    def as_leaf(self) -> Bool[Tensor, "N"]:
        """Raise TypeError: a branch mask has no single leaf tensor."""
        raise TypeError("BranchMask has no single leaf tensor")
