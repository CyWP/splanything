"""Tests for the stage-hook callback API and trainer dispatch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.optim import AdamW

from splx.primitives import RadialFreqPrimitive
from splx.rendering import Sampler
from splx.training import OptimizerWrapper, Trainer
from splx.training.callbacks import (
    Callback,
    LoopControl,
    PreviewWindow,
    PrimitiveCheckpoint,
    PrimitiveSave,
    StatsPanel,
)
from splx.training.callbacks import preview_window as preview_mod
from splx.training.losses import L2Loss
from splx.utils.img import Splimage, Size

HOOKS = (
    "train_start",
    "train_end",
    "epoch_start",
    "epoch_end",
    "pre_step",
    "batch_start",
    "batch_end",
)


@pytest.fixture
def make_trainer(tmp_path):
    trainers = []

    def factory(callbacks, name="probe"):
        prim = RadialFreqPrimitive(size=2)
        target = torch.rand(1, 4, 8, 8)
        sampler = Sampler.train_sampler(Size(8, 8), patch_size=8, max_batch=10000)
        optimizer = OptimizerWrapper(prim, AdamW, lr=0.01)
        trainer = Trainer(
            name=name,
            primitive=prim,
            sampler=sampler,
            optimizer=optimizer,
            losses={"L2": (L2Loss(Splimage(target)), 1.0)},
            callbacks=callbacks,
            base_folder=tmp_path,
        )
        trainers.append(trainer)
        return trainer

    yield factory
    for trainer in trainers:
        trainer._pkg_logger.removeHandler(trainer._log_handler)
        trainer._log_handler.close()


class Recorder(Callback):
    def __init__(self, stop_after: int | None = None):
        self.calls: list[tuple[str, int]] = []
        self.stop_after = stop_after

    def _record(self, name: str, trainer):
        self.calls.append((name, trainer.epoch))
        if name == "epoch_end" and self.stop_after == trainer.epoch:
            trainer.stop()

    def train_start(self, trainer):
        self._record("train_start", trainer)

    def train_end(self, trainer):
        self._record("train_end", trainer)

    def epoch_start(self, trainer):
        self._record("epoch_start", trainer)

    def epoch_end(self, trainer):
        self._record("epoch_end", trainer)

    def pre_step(self, trainer):
        self._record("pre_step", trainer)

    def batch_start(self, trainer):
        self._record("batch_start", trainer)

    def batch_end(self, trainer):
        self._record("batch_end", trainer)


def test_base_callback_hooks_are_noops():
    cb = Callback()
    sentinel = object()
    for hook in HOOKS:
        assert getattr(cb, hook)(sentinel) is None


def test_subclass_overrides_only_selected_hooks():
    class OnlyEpochEnd(Callback):
        def __init__(self):
            self.epochs: list[int] = []

        def epoch_end(self, trainer):
            self.epochs.append(trainer.epoch)

    cb = OnlyEpochEnd()
    sentinel = SimpleNamespace(epoch=3)
    cb.train_start(sentinel)
    cb.batch_start(sentinel)
    cb.epoch_end(sentinel)
    assert cb.epochs == [3]


def test_trainer_dispatches_hooks_in_lifecycle_order(make_trainer):
    cb = Recorder(stop_after=1)
    trainer = make_trainer([cb])
    list(trainer.train())
    assert cb.calls == [
        ("train_start", 0),
        ("epoch_start", 1),
        ("batch_start", 1),
        ("batch_end", 1),
        ("pre_step", 1),
        ("epoch_end", 1),
        ("train_end", 2),
    ]


def test_loop_control_stops_on_epoch_end():
    trainer = SimpleNamespace(epoch=2, stop=lambda: None)
    stopped = []
    trainer.stop = lambda: stopped.append(True)
    cb = LoopControl(epochs=2)
    for hook in HOOKS:
        getattr(cb, hook)(trainer)
    assert stopped == [True]
    assert cb._pbar is None


def test_loop_control_pbar_only_when_verbose(monkeypatch):
    import tqdm as tqdm_mod

    updates = []
    created = []

    class FakeTqdm:
        def __init__(self, total, desc):
            created.append((total, desc))

        def update(self, n):
            updates.append(n)

        def set_postfix(self, **kwargs):
            pass

    monkeypatch.setattr(tqdm_mod, "tqdm", FakeTqdm)
    trainer = SimpleNamespace(epoch=1, stop=lambda: None)

    quiet = LoopControl(epochs=2)
    quiet.epoch_end(trainer)
    assert created == []
    assert updates == []

    verbose = LoopControl(epochs=2, verbose=True)
    verbose.epoch_end(trainer)
    assert created == [(2, "Training")]
    assert updates == [1]


def test_primitive_checkpoint_fires_at_interval():
    saved = []
    trainer = SimpleNamespace(epoch=1, save_checkpoint=lambda epoch: saved.append(epoch))
    cb = PrimitiveCheckpoint(interval=2)
    for epoch in range(1, 5):
        trainer.epoch = epoch
        cb.epoch_start(trainer)
        cb.epoch_end(trainer)
    assert saved == [2, 4]


def test_primitive_save_fires_only_on_train_end(tmp_path):
    path = tmp_path / "primitive.pt"
    cb = PrimitiveSave(str(path))
    trainer = SimpleNamespace(primitive=RadialFreqPrimitive(size=2))
    ended = False
    for hook in HOOKS:
        getattr(cb, hook)(trainer)
        if hook == "train_end":
            ended = True
        assert path.exists() is ended
    saved = torch.load(path, weights_only=True)
    state = trainer.primitive.state_dict()
    assert saved.keys() == state.keys()
    assert all(
        torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b
        for a, b in zip(saved.values(), state.values())
    )


def test_stats_panel_hooks(monkeypatch):
    cb = StatsPanel()
    updated = []
    stopped = []
    monkeypatch.setattr(
        cb.live, "update", lambda renderable, refresh: updated.append(refresh)
    )
    monkeypatch.setattr(cb.live, "stop", lambda: stopped.append(True))
    monkeypatch.setattr(cb, "render", lambda stats: "rendered")
    trainer = SimpleNamespace(state_dict=lambda: {"Epoch": 1})

    for hook in HOOKS:
        getattr(cb, hook)(trainer)

    assert updated == [True]
    assert stopped == [True]


def test_preview_window_respects_frequency(tmp_path, monkeypatch):
    cb = PreviewWindow(frequency=2, show_target=False, save_folder=tmp_path)
    updates = []
    monkeypatch.setattr(
        preview_mod,
        "get_window",
        lambda title: SimpleNamespace(update_image=lambda img: updates.append(img)),
    )
    trainer = SimpleNamespace(
        epoch=1,
        last_image=lambda **kwargs: torch.rand(1, 3, 8, 8),
    )

    cb.batch_end(trainer)
    cb.epoch_end(trainer)
    assert updates == []
    assert list(tmp_path.iterdir()) == []

    trainer.epoch = 2
    cb.epoch_end(trainer)
    assert len(updates) == 1
    assert (tmp_path / "0000002.png").exists()
