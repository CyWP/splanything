"""Optimizer wrapper keeping torch optimizer state aligned with refinement."""

from collections import defaultdict
from logging import getLogger
from typing import Any

import torch
from jaxtyping import Bool
from torch import Tensor, nn, optim

from ..primitives.base import Primitive
from ..primitives.refinement_mask import RefinementMask

_logger = getLogger(__name__)

_REINIT_IGNORED_KWARGS = {"params"}


def _mask_for_group(
    path: tuple[str, ...], mask: RefinementMask | None
) -> Bool[Tensor, "N"] | None:
    """Return the leaf mask covering a structural group path, or None."""
    return None if mask is None else mask.for_group(path)


def _preserve_state(group: dict, new_state: dict, old_state: dict) -> None:
    """Copy existing optimizer state for every parameter in ``group``."""
    for p in group["params"]:
        if p in old_state:
            new_state[p] = old_state[p]


def _resolve_new_group_for_existing(
    existing_group: dict,
    new_param_groups: "list[dict]",
    root_path: tuple[str, ...] = (),
) -> "tuple[dict | None, str]":
    """Match an existing optimizer group to a ``new_param_groups`` entry.

    ``root_path`` is the path of the refined primitive relative to the
    optimizer's root primitive. Full paths are compared by exact equality;
    exact matches on ``child_owned`` groups preserve state when both the
    existing and new groups are child-owned (meta-level refinement), and
    update otherwise (direct descendant refinement). Groups without
    ``"path"`` fall back to exact name matching.
    """
    existing_path = existing_group.get("path")
    existing_name = existing_group.get("name")
    if isinstance(existing_path, tuple):
        for g in new_param_groups:
            p = g.get("path")
            if isinstance(p, tuple) and root_path + p == existing_path:
                preserve = bool(
                    existing_group.get("child_owned") and g.get("child_owned")
                )
                return g, "preserve" if preserve else "update"

    if existing_name is not None:
        for g in new_param_groups:
            if g.get("path") is None and g.get("name") == existing_name:
                return g, "update"

    return None, "preserve"


class OptimizerWrapper:
    """Wrapper for torch.optim.Optimizer that supports reinitialization.

    Stores the optimizer class and recreation kwargs, allowing reinit()
    to recreate the optimizer with new parameters.

    Attributes:
        reinit: Function to reinitialize optimizer with new parameters.

    Usage:
        opt = OptimizerWrapper(optim.Adam, model.parameters(), lr=0.001)
        # ... after split ...
        opt.reinit(model.parameters())
    """

    def __init__(
        self,
        primitive: Primitive,
        optimizer_class: type[optim.Optimizer],
        **kwargs: Any,
    ):
        """Create the optimizer over the primitive's parameter groups.

        Args:
            primitive: Primitive whose ``param_groups()`` seed the optimizer.
            optimizer_class: Torch optimizer class to instantiate.
            **kwargs: Keyword arguments for the optimizer (e.g. ``lr``);
                ``params`` is ignored and replaced by ``param_groups``.
        """
        self._optimizer_class = optimizer_class
        self._reinit_kwargs: dict[str, Any] = {
            k: v for k, v in kwargs.items() if k not in _REINIT_IGNORED_KWARGS
        }
        self.reinit(primitive.param_groups())

    def __getattr__(self, name):
        return getattr(self._optimizer, name)

    @property
    def lr(self) -> float:
        """Base learning rate (group ``lr`` divided by any ``lr_modifier``)."""
        g = self._optimizer.param_groups[0]
        lr = g["lr"]
        lr_mod = g.get("lr_modifier", None)
        if lr_mod is None:
            return lr
        return lr / lr_mod

    def reinit(self, param_groups: list[dict[str, nn.Parameter]]) -> None:
        """Reinitialize optimizer with new parameters.

        Args:
            param_groups: New parameter groups (from ``Primitive.param_groups``).
        """
        if "lr" in self._reinit_kwargs:
            base_lr = self._reinit_kwargs["lr"]
            for g in param_groups:
                lr_mod = g.get("lr_modifier", None)
                if lr_mod is None:
                    continue
                g["lr"] = base_lr * lr_mod
        self._optimizer = self._optimizer_class(param_groups, **self._reinit_kwargs)

    def zero_nan_grads(self) -> None:
        """Replace all NaN gradients with zeros.

        Call this after loss.backward() but before optimizer.step()
        to handle NaN gradients that can cause training issues.
        """
        for group in self._optimizer.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    nan_mask = torch.isnan(p.grad)
                    if nan_mask.any():
                        _logger.warning("Nan found in gradients")
                        p.grad[nan_mask] = 0.0

    def step(self) -> None:
        """Perform a single optimization step.

        Automatically zero any NaN gradients before stepping.
        """
        self.zero_nan_grads()
        self._optimizer.step()

    def filter(
        self,
        new_param_groups: list[dict[str, nn.Parameter | Any]],
        keep_mask: RefinementMask,
        *,
        root_path: tuple[str, ...] = (),
    ) -> None:
        """Filter optimizer state after parameter culling.

        Args:
            new_param_groups: Parameter groups from the refined primitive.
            keep_mask: Keep mask rooted at the refined primitive.
            root_path: Path of the refined primitive relative to the
                primitive that initialized this optimizer.
        """

        keep = RefinementMask.coerce(keep_mask)
        old_state = self._optimizer.state
        new_state = {}

        def _filter_group(group, new_params, mask):
            old_params = group["params"]

            # Wrap raw tensor/Parameter from param_groups() to match
            # PyTorch's internal list representation
            if isinstance(new_params, torch.Tensor):
                new_params_list = [new_params]
            else:
                new_params_list = list(new_params)

            if len(old_params) != len(new_params_list):
                raise ValueError(
                    f"Parameter mismatch in group '{group.get('name')}': "
                    f"{len(old_params)} -> {len(new_params_list)}"
                )

            param_iter = iter(new_params_list)
            new_group_params = []

            for old_p in old_params:
                new_p = next(param_iter)
                new_group_params.append(new_p)

                if not group.get("per_splat", True):
                    if old_p in old_state:
                        new_state[new_p] = old_state[old_p]
                    continue

                # transfer optimizer state if it exists
                if old_p in old_state:
                    state_for_p = old_state[old_p]
                    new_state_for_p = {}

                    for k, v in state_for_p.items():
                        if (
                            isinstance(v, torch.Tensor)
                            and v.ndim > 0
                            and v.shape[0] == mask.shape[0]
                        ):
                            new_state_for_p[k] = v[mask]
                        else:
                            new_state_for_p[k] = v

                    new_state[new_p] = new_state_for_p

            group["params"] = new_group_params

        # --- main loop over optimizer groups ---
        for group in self._optimizer.param_groups:
            name = group.get("name")

            if name is None:
                # fallback: assume first new group
                fallback = new_param_groups[0]
                current_mask = _mask_for_group(fallback.get("path", ()), keep)
                if current_mask is None:
                    _preserve_state(group, new_state, old_state)
                    continue
                _filter_group(group, fallback["params"], current_mask)
                continue

            new_group, action = _resolve_new_group_for_existing(
                group, new_param_groups, root_path
            )
            current_mask = _mask_for_group(
                new_group.get("path", ()) if new_group is not None else (), keep
            )
            if action == "preserve" or current_mask is None:
                _preserve_state(group, new_state, old_state)
                continue

            _filter_group(group, new_group["params"], current_mask)

        # --- state swap (safe version) ---
        # Keep a defaultdict so PyTorch optimizers can lazily initialize
        # state (``state[p]`` -> ``{}``) for params not yet stepped.
        self._optimizer.state = defaultdict(dict, new_state)

    def split(
        self,
        new_param_groups: list[dict[str, nn.Parameter | Any]],
        split_mask: RefinementMask,
        *,
        root_path: tuple[str, ...] = (),
    ) -> None:
        """Expand optimizer state after parameter splitting/cloning.

        Args:
            new_param_groups: Parameter groups from the refined primitive.
            split_mask: Split mask rooted at the refined primitive.
            root_path: Path of the refined primitive relative to the
                primitive that initialized this optimizer.
        """
        split = RefinementMask.coerce(split_mask)
        old_state = self._optimizer.state
        new_state = {}

        def _split_group(group, new_params, mask):
            old_params = group["params"]

            # FIX: If new_params is a raw tensor/Parameter from param_groups(),
            # wrap it in a list to match PyTorch's internal list structure.
            if isinstance(new_params, torch.Tensor):
                new_params_list = [new_params]
            else:
                new_params_list = list(new_params)

            if len(old_params) != len(new_params_list):
                raise ValueError(
                    f"Parameter mismatch in group '{group.get('name')}': "
                    f"{len(old_params)} -> {len(new_params_list)}"
                )

            param_iter = iter(new_params_list)
            new_group_params = []

            for old_p in old_params:
                new_p = next(param_iter)
                new_group_params.append(new_p)

                if not group.get("per_splat", True):
                    if old_p in old_state:
                        new_state[new_p] = old_state[old_p]
                    continue

                # Transfer and duplicate optimizer state if it exists
                if old_p in old_state:
                    state_for_p = old_state[old_p]
                    new_state_for_p = {}

                    for k, v in state_for_p.items():
                        if (
                            isinstance(v, torch.Tensor)
                            and v.ndim > 0
                            and v.shape[0] == mask.shape[0]
                        ):
                            # Keep the entire original state tensor intact
                            # Append the states of the newly generated splats at the end
                            new_elements_state = v[mask]

                            new_state_for_p[k] = torch.cat(
                                [v, new_elements_state], dim=0
                            )
                        else:
                            new_state_for_p[k] = v

                    new_state[new_p] = new_state_for_p

            group["params"] = new_group_params

        # --- main loop over optimizer groups ---
        for group in self._optimizer.param_groups:
            name = group.get("name")

            if name is None:
                fallback = new_param_groups[0]
                current_mask = _mask_for_group(fallback.get("path", ()), split)
                if current_mask is None:
                    _preserve_state(group, new_state, old_state)
                    continue
                _split_group(group, fallback["params"], current_mask)
                continue

            new_group, action = _resolve_new_group_for_existing(
                group, new_param_groups, root_path
            )
            current_mask = _mask_for_group(
                new_group.get("path", ()) if new_group is not None else (), split
            )
            if action == "preserve" or current_mask is None:
                _preserve_state(group, new_state, old_state)
                continue

            _split_group(group, new_group["params"], current_mask)

        # --- state swap ---
        # Keep a defaultdict so PyTorch optimizers can lazily initialize
        # state (``state[p]`` -> ``{}``) for params not yet stepped.
        self._optimizer.state = defaultdict(dict, new_state)
