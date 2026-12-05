"""Engine ordering: checkpointing happens before the eval and early-stop check.

An interval epoch is checkpointed as soon as the optimizer and scheduler have
stepped, so a run that then stops early still keeps that epoch's checkpoint.
These tests drive ``Engine.fit`` directly with a fake experiment so the
checkpoint save order is observable.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import neurogen.training.engine as engine_module
from neurogen.training.engine import Engine


class _FakeLoader:
    def __init__(self, n: int = 8):
        self.dataset = list(range(n))
        self.sampler = None

    def __iter__(self):
        return iter([])


class _FakeTracker:
    def __init__(self, reports: dict[int, dict[str, float]]):
        self.reports = reports

    def calc_metrics(self, prefix: str, step: int) -> None:
        return None

    def report(self, progress_bar: Any, epoch: int) -> dict[str, float]:
        return self.reports[epoch]

    def clear(self) -> None:
        return None


class _FakeCheckpoints:
    def __init__(self) -> None:
        self.saved_epochs: list[int] = []

    def save(self, *, state: Any, run_id: str, experiment_id: str) -> str:
        self.saved_epochs.append(state.epoch)
        return "checkpoint"


class _FakeStopper:
    """Stops at ``stop_epoch`` (or never when ``None``)."""

    def __init__(
        self, stop_epoch: int | None, stop_reason: str | None = None
    ):
        self._stop_epoch = stop_epoch
        self.stop_reason = stop_reason
        self.config = SimpleNamespace(
            rules=(SimpleNamespace(metric="val_accuracy", patience=1),)
        )
        self.stopped = False
        self.stop_metric: str | None = None
        self.stop_epoch: int | None = None

    def prime(self) -> bool:
        return True

    def refresh(self, epoch: int) -> bool:
        return True

    def should_stop(self, metrics: dict[str, float], epoch: int) -> bool:
        if self._stop_epoch is None or epoch != self._stop_epoch:
            return False
        self.stopped = True
        self.stop_metric = "val_accuracy"
        self.stop_epoch = epoch
        return True


def _make_experiment(
    *,
    epochs: int,
    checkpoint_interval: int,
) -> SimpleNamespace:
    loader = _FakeLoader()
    checkpoints = _FakeCheckpoints()
    strategy = SimpleNamespace(
        scheduler=SimpleNamespace(state_dict=lambda: {}),
        optimizer=SimpleNamespace(state_dict=lambda: {}),
        start_epoch=lambda epoch: None,
        training_step=lambda batch: None,
        scheduler_step=lambda: None,
        validation_step=lambda batch: None,
        flush_metrics=lambda: None,
        close=lambda: None,
    )
    reports = {epoch: {"val_accuracy": 0.9} for epoch in range(1, epochs + 1)}
    experiment = SimpleNamespace(
        epochs=epochs,
        checkpoint_interval=checkpoint_interval,
        eval_interval=1000,  # never fires: val metrics ride the reports
        train_loader=loader,
        val_loader=loader,
        model=SimpleNamespace(state_dict=lambda: {}),
        strategy=strategy,
        tracker=_FakeTracker(reports),
        checkpoints=checkpoints,
    )
    return experiment


@pytest.fixture(autouse=True)
def _silence_mlflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_module, "log_lrs", lambda *a, **k: None)
    monkeypatch.setattr(engine_module.mlflow, "log_metrics", lambda *a, **k: None)
    monkeypatch.setattr(engine_module.mlflow, "log_metric", lambda *a, **k: None)
    monkeypatch.setattr(engine_module.mlflow, "set_tag", lambda *a, **k: None)


def test_stopping_epoch_still_writes_checkpoint() -> None:
    experiment = _make_experiment(epochs=3, checkpoint_interval=1)
    stopper = _FakeStopper(stop_epoch=1)
    engine = Engine(
        experiment=experiment,
        runtime=None,
        progress=None,
        early_stopper=stopper,
    )

    _ = engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

    assert engine.stopped_early is True
    assert engine.stop_reason == "threshold"
    # The checkpoint is written before the stop decision, so the stopping
    # epoch is durable.
    assert experiment.checkpoints.saved_epochs == [1]


def test_baseline_moved_reason_is_surfaced() -> None:
    experiment = _make_experiment(epochs=2, checkpoint_interval=1)
    stopper = _FakeStopper(stop_epoch=1, stop_reason="baseline_moved")
    engine = Engine(
        experiment=experiment,
        runtime=None,
        progress=None,
        early_stopper=stopper,
    )

    _ = engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

    assert engine.stopped_early is True
    assert engine.stop_reason == "baseline_moved"


def test_epochs_before_the_stop_still_checkpoint() -> None:
    experiment = _make_experiment(epochs=3, checkpoint_interval=1)
    stopper = _FakeStopper(stop_epoch=2)
    engine = Engine(
        experiment=experiment,
        runtime=None,
        progress=None,
        early_stopper=stopper,
    )

    _ = engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

    assert engine.stopped_early is True
    # Epoch 1 completed normally; epoch 2 triggered the stop but was still
    # checkpointed before the check.
    assert experiment.checkpoints.saved_epochs == [1, 2]


def test_unstopped_run_checkpoints_on_interval_epochs() -> None:
    experiment = _make_experiment(epochs=4, checkpoint_interval=2)
    stopper = _FakeStopper(stop_epoch=None)
    engine = Engine(
        experiment=experiment,
        runtime=None,
        progress=None,
        early_stopper=stopper,
    )

    _ = engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

    assert engine.stopped_early is False
    assert experiment.checkpoints.saved_epochs == [2, 4]
