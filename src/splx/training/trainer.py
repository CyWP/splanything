"""Training loop orchestration with losses, callbacks, and refinement."""

import json
import logging
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ..primitives.base import Primitive
from ..rendering.sampler import Sampler
from ..utils.img import ImageTensor, PatchedImage
from .callbacks.base import Callback
from .losses.base import Loss, ReconstructionLoss
from .optimizer import OptimizerWrapper

_logger = logging.getLogger(__name__)


class TrainerLogFormatter(logging.Formatter):
    """``logging.Formatter`` that injects the trainer's current epoch.

    The epoch is read at format time (not record-creation time), so it
    always reflects the trainer's current ``self.epoch`` when the
    handler processes the record. This means ``_logger.info(...)`` calls
    scattered across the training loop do not need to thread the epoch
    through ``extra={...}`` themselves — the formatter picks it up.

    Args:
        trainer: Trainer whose ``self.epoch`` is injected into each record.
        fmt: Optional format string. Use ``%(epoch)s`` to reference the
            injected value (e.g. ``"[%(levelname)s] [epoch %(epoch)s] %(message)s"``).
    """

    def __init__(self, trainer: "Trainer", fmt: str | None = None):
        """Store the trainer reference and initialise the formatter.

        Args:
            trainer: Trainer whose ``self.epoch`` is injected into records.
            fmt: Optional format string (see class docstring).
        """
        super().__init__(fmt)
        self.trainer = trainer

    def format(self, record: logging.LogRecord) -> str:
        """Inject the trainer's current epoch and format the record.

        Args:
            record: Log record to format.

        Returns:
            Formatted message string.
        """
        if not hasattr(record, "epoch"):
            record.epoch = self.trainer.epoch
        return super().format(record)


class TrainerLogHandler(logging.Handler):
    """Logging handler that formats records and forwards them to ``Trainer.log``.

    Each emitted ``LogRecord`` is run through the handler's ``Formatter``
    (a :class:`TrainerLogFormatter` if a format string is provided, which
    automatically injects the trainer's current epoch) and then appended
    to the owning trainer's per-epoch log list via ``Trainer.log``.
    Exceptions raised inside ``Trainer.log`` are caught and routed through
    ``Handler.handleError`` so logging never crashes training.

    Attributes:
        trainer: Trainer whose ``log`` method receives each formatted record.

    Args:
        trainer: Trainer instance whose ``log`` method will receive messages.
        level: Minimum level for records to be forwarded (default ``INFO``).
        fmt: Optional format string passed to ``logging.Formatter``. When
            ``None`` the raw message is forwarded. The token ``%(epoch)s``
            is always populated by the handler's formatter with the
            trainer's current ``self.epoch``.
        filter: Optional ``logging.Filter`` (or callable) attached to the
            handler so callers can drop records by logger name, level, or
            any custom rule.
    """

    def __init__(
        self,
        trainer: "Trainer",
        level: int = logging.INFO,
        fmt: str | None = None,
        filter: logging.Filter | None = None,
    ):
        """Configure level, optional formatter, and optional filter."""
        super().__init__(level=level)
        self.trainer = trainer
        if fmt is not None:
            self.setFormatter(TrainerLogFormatter(trainer, fmt))
        if filter is not None:
            self.addFilter(filter)

    def emit(self, record: logging.LogRecord) -> None:
        """Format the record and forward it to ``Trainer.log``.

        Args:
            record: Log record to forward.
        """
        try:
            msg = self.format(record)
            self.trainer.log(msg)
        except Exception:
            self.handleError(record)

    def close(self) -> None:
        """Detach from the trainer so ``Trainer.__dict__`` can be GC'd.

        The handler holds a strong reference to the trainer, which in turn
        holds the handler via ``self._log_handler``. Calling ``close``
        breaks the cycle explicitly.
        """
        self.trainer = None
        super().close()


class Trainer:
    """Training orchestrator for primitive-based image reconstruction.

    Manages the optimization loop, computing losses, executing callbacks,
    and saving state for inspection. Uses a generator pattern to allow
    step-by-step execution.

    Attributes:
        primitive: Trainable primitive to optimize.
        sampler: Sampler rendering the full image each epoch.
        optimizer: PyTorch optimizer updating primitive parameters.
        scheduler: Optional learning rate scheduler.
        losses: Dict of loss functions to combine.
        callbacks: List of callbacks for monitoring and control.
        logs: Dict mapping epoch to logged metrics.
        run_folder: Path to folder for this training run.

    Notes:
        - Each epoch renders the full image once; each loss owns its own
          target and is called on the rendered output only.
        - Callback hooks are called at the corresponding points of the
          training lifecycle (see :class:`Callback`).
        - Use `stop()` to halt training early (e.g., from interrupt callback).
    """

    def __init__(
        self,
        name: str,
        primitive: Primitive,
        sampler: Sampler,
        optimizer: OptimizerWrapper,
        losses: dict[str, tuple[Loss, float]],
        callbacks: Sequence[Callback],
        base_folder: Path | None = None,
        scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
        low_vram: bool = False,
    ):
        """Initialise the trainer and create its run folder.

        Args:
            name: Run name; the run folder is ``base_folder / name``.
            primitive: Trainable primitive to optimize.
            sampler: Sampler used to render the full image each epoch;
                use ``Sampler.train_sampler`` to build a training one.
            optimizer: OptimizerWrapper updating the primitive's parameters.
            losses: Dict mapping loss name to ``(loss_fn, weight)``; each
                loss owns its own target image.
            callbacks: Callbacks invoked at each training stage.
            base_folder: Base directory for checkpoints and logs.
            scheduler: Optional LR scheduler stepped once per epoch.
            low_vram: If True, rendering intermediates are moved to CPU.

        Raises:
            ValueError: If any loss entry is not a :class:`Loss` instance.
        """

        for loss_name, (loss_fn, _) in losses.items():
            if loss_fn.reduction == "none":
                raise ValueError(
                    f"Loss '{loss_name}' uses reduction='none', which cannot be "
                    f"accumulated over patch batches."
                )
            if not isinstance(loss_fn, ReconstructionLoss):
                continue
            refs = [loss_fn.target, loss_fn.weight_map]
            for ref in refs:
                if isinstance(ref, PatchedImage) and not ref.coords.matches(
                    sampler.coords
                ):
                    raise ValueError(
                        f"Loss '{loss_name}' uses a PatchedImage whose coords do not "
                        f"match the sampler's coords; pass sampler.coords to the patched image."
                    )

        self.name = name
        self.base_folder = Path(base_folder) or Path(".")
        self.run_folder = self.base_folder / name
        self.run_folder.mkdir(parents=True, exist_ok=True)
        self.primitive = primitive
        self.sampler = sampler
        self.optimizer = optimizer
        self.losses = losses
        self.callbacks = callbacks
        self.scheduler = scheduler
        self.logs: dict[int, dict[str, Any]] = dict()
        self.epoch: int = 0
        self.low_vram = low_vram
        self.last_losses: dict[str, float] = {}
        self.last_regularizers: dict[str, float] = {}
        self.last_output: ImageTensor | None = None
        self.last_epoch_image: ImageTensor | None = None

        self.trainer_path = self.run_folder / "trainer.pt"
        self.primitive_path = self.run_folder / "primitive.pt"
        self.logs_path = self.run_folder / "logs.json"

        self.logger = _logger
        self._pkg_logger = logging.getLogger("splx")
        self._pkg_logger.setLevel(logging.INFO)
        self._log_handler = TrainerLogHandler(
            self,
            level=logging.INFO,
            fmt="[%(levelname)s] [epoch %(epoch)s] %(message)s",
        )
        self._pkg_logger.addHandler(self._log_handler)

    def stop(self):
        """Halt training after current epoch completes."""
        self.should_continue = False

    def save_checkpoint(self, epoch: int | None = None):
        """Save trainer and primitive state.

        Args:
            epoch: Optional epoch number for checkpoint naming.
        """
        primitive = self.primitive
        if epoch is not None:
            torch.save(
                self.state_dict(),
                self.trainer_path.with_name(f"{self.trainer_path.stem}_e{epoch}.pt"),
            )
            torch.save(
                primitive.state_dict(),
                self.primitive_path.with_name(f"{self.primitive_path.stem}_e{epoch}.pt"),
            )
        else:
            torch.save(self.state_dict(), self.trainer_path)
            torch.save(primitive.state_dict(), self.primitive_path)
        _logger.info(f"Checkpoint saved to {self.run_folder}")

    def _save_logs(self):
        """Save logs to JSON file."""
        if self.logs_path is None:
            return
        try:
            logs_serializable = {
                str(epoch): {
                    k: v if not isinstance(v, torch.Tensor) else v.item()
                    for k, v in data.items()
                }
                for epoch, data in self.logs.items()
            }
            with open(self.logs_path, "w") as f:
                json.dump(logs_serializable, f, indent=2)
            _logger.info(f"Logs saved to {self.logs_path}")
        except Exception as e:
            _logger.error(f"Failed to save logs: {e}")

    def _save_all(self):
        """Save trainer state, primitive state, and logs."""
        self.save_checkpoint()
        self._save_logs()

    def train(self):
        """Run training loop as generator.

        Yields:
            None after each completed epoch; inspect state via
            ``state_dict()`` and ``last_image()``.
        """
        self.primitive.requires_grad_(True)
        self.should_continue = True
        for c in self.callbacks:
            c.train_start(self)
        self.epoch = 1
        try:
            while self.should_continue:
                self.exec_epoch()
                self.epoch += 1
                yield
        except KeyboardInterrupt:
            _logger.info("Training interrupted by user")
        finally:
            self.stop()
            self._save_all()
            _logger.info(f"Training ended: name={self.name}, epochs={self.epoch - 1}")
            for c in self.callbacks:
                c.train_end(self)

    def exec_epoch(self) -> dict[str, Any]:
        """Execute one training epoch.

        Renders the full image once, computes losses, discards their values
        into logs, and runs the backward pass. Invokes the ``epoch_start``,
        ``pre_step``, ``batch_start``, ``batch_end`` and ``epoch_end``
        callback hooks.
        """
        self.last_epoch_image = None
        self.last_losses = {name: 0.0 for name in self.losses.keys()}
        self.last_regularizers = {}
        for c in self.callbacks:
            c.epoch_start(self)
        self._exec_batch()
        for c in self.callbacks:
            c.pre_step(self)
        with self._apply_refinements():
            self._compute_regularizers()
            self.optimizer.step()
            self.optimizer.zero_grad()
        if self.scheduler is not None:
            self.scheduler.step()
        with torch.no_grad():
            for c in self.callbacks:
                c.epoch_end(self)

    def _exec_batch(self):
        """Accumulate gradients over the sampler's patch batches.

        Each yielded batch is one backward pass; the optimizer steps once
        at the end of the epoch after regularizers are applied. Losses are
        averaged over the epoch's patches so their scale matches full-image
        training.
        """
        num_patches = self.sampler.coords.num_patches
        for group in self.sampler.patch_batches(self.primitive):
            for c in self.callbacks:
                c.batch_start(self)
            batch_loss = 0
            for patch_id, patch in zip(group.patch_ids, group.patches):
                self.last_output = ImageTensor(patch.unsqueeze(0))
                for name, (loss_fn, weight) in self.losses.items():
                    scale = 1.0 / num_patches if loss_fn.reduction == "mean" else 1.0
                    term = weight * loss_fn(self.last_output, patch_id=patch_id)
                    self.last_losses[name] += term.item() * scale
                    batch_loss = batch_loss + term * scale
            batch_loss.backward()
            for c in self.callbacks:
                c.batch_end(self)

    def _compute_regularizers(self):
        regs = self.primitive.compute_regularization()
        reg = sum(regs.values())
        if isinstance(reg, Tensor):
            reg.backward()
        for name, r in regs.items():
            self.last_regularizers[name] = r.item()

    def last_image(
        self,
        max_batch: int | None = None,
        low_vram: bool | None = None,
        sampler: Sampler | None = None,
        force_grad: bool = False,
    ) -> ImageTensor:
        """Get the last rendered image, optionally recomputing it.

        Args:
            max_batch: Max batch size for rasterization.
            low_vram: Low-VRAM flag for rasterization.
            sampler: Optional sampler to rasterize with. If None, the
                trainer's sampler is used.
            force_grad: If True and a cached image exists but is detached
                (requires_grad=False), recompute it under the autograd
                graph.

        Returns:
            Rendered image ImageTensor object.
        """
        lv = self.low_vram if low_vram is None else low_vram
        if (
            sampler is None
            and self.last_epoch_image is not None
            and (not force_grad or self.last_epoch_image.requires_grad)
        ):
            return self.last_epoch_image
        if sampler is not None:
            return ImageTensor(
                sampler.rasterize(self.primitive, max_batch=max_batch, low_vram=lv),
                padding=sampler.padding,
            )
        self.last_epoch_image = ImageTensor(
            self.sampler.rasterize(self.primitive, max_batch=max_batch, low_vram=lv),
            padding=self.sampler.padding,
        )
        return self.last_epoch_image

    @contextmanager
    def _apply_refinements(self):
        """Evaluate filter and split rules on the current primitive, then apply
        the masks and update the optimizer state after the epoch step.
        """
        p = self.primitive
        keep = p.check_filter()
        split = p.check_split()
        backup = p.copy() if (keep is not None or split is not None) else None
        try:
            yield
        finally:
            if backup is None:
                return
            try:
                if keep is not None:
                    p.filter(keep)
                    self.optimizer.filter(p.param_groups(), keep)
                if split is not None:
                    if keep is not None:
                        split = split.reindex(keep)
                    p.split(split)
                    self.optimizer.split(p.param_groups(), split)
            except Exception:
                p.load_state_dict(backup.state_dict(), strict=False)
                raise

    def log_stat(self, key: str, val: Any):
        """Log a scalar value for current epoch.

        Args:
            key: Metric name.
            val: Metric value.
        """
        if self.epoch not in self.logs:
            self.logs[self.epoch] = {}
        self.logs[self.epoch][key] = val

    def log(self, msg: str):
        """Append message to current epoch's log.

        Args:
            msg: Message string to log.
        """
        if self.epoch not in self.logs:
            self.logs[self.epoch] = {}
        if self.logs[self.epoch].get("msg", None) is None:
            self.logs[self.epoch]["msg"] = []
        self.logs[self.epoch]["msg"].append(msg)

    def state_dict(self) -> dict[str, Any]:
        """Current training state for inspection.

        Returns:
            Dict with epoch, primitive count, learning rate, per-loss and
            per-regularizer values, merged with the current epoch's
            logged metrics.
        """
        stats = {
            "Epoch": self.epoch,
            "Primitives": len(self.primitive),
            "Learning rate": self.optimizer.lr,
            **{f"Loss({k})": v for k, v in self.last_losses.items()},
            **{f"Reg({k})": v for k, v in self.last_regularizers.items()},
        }
        if self.epoch in self.logs:
            stats = {**stats, **self.logs[self.epoch]}
        return stats
