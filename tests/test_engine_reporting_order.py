"""Engine ordering for the train/eval reporting split.

Train metrics are reported and logged as soon as the train pass finishes, and
the tracker is cleared before the eval pass. Early stopping still sees the
union of both phases. These tests drive ``Engine.fit`` with fakes so the event
order and the reported dicts are observable.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

import neurogen.training.engine as engine_module
from neurogen.training.engine import Engine


class _FakeLoader:
    def __init__(self, n: int = 4, batches: int = 2):
        self.dataset = list(range(n))
        self.sampler = None
        self._batches = [
            SimpleNamespace(x=torch.zeros(2, 3)) for _ in range(batches)
        ]

    def __iter__(self):
        return iter(self._batches)


class _PhaseTracker:
    """Reports only the metrics logged since the last clear()."""

    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.store: dict[str, float] = {}

    def calc_metrics(self, *, prefix: str, step: int) -> None:
        self.events.append(f"calc:{prefix}")
        self.store[f"{prefix}_entropy"] = 0.1

    def report(self, progress_bar: Any, *, epoch: int) -> dict[str, float]:
        self.events.append("report")
        return dict(self.store)

    def clear(self) -> None:
        self.events.append("clear")
        self.store = {}


class _EventStrategy:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.scheduler = None
        self.optimizer = SimpleNamespace(state_dict=lambda: {})

    def start_epoch(self, *, epoch: int) -> None:
        self.events.append("start_epoch")

    def training_step(self, batch: Any) -> float:
        self.events.append("training_step")
        return 0.1

    def scheduler_step(self) -> None:
        self.events.append("scheduler_step")

    def validation_step(self, batch: Any) -> float:
        self.events.append("validation_step")
        return 0.2

    def flush_metrics(self) -> None:
        self.events.append("flush_metrics")

    def close(self) -> None:
        self.events.append("close")


class _CapturingStopper:
    def __init__(self) -> None:
        self.seen: list[dict[str, float]] = []

    def prime(self) -> bool:
        return True

    def refresh(self, epoch: int) -> bool:
        return True

    def should_stop(self, metrics: dict[str, float], epoch: int) -> bool:
        self.seen.append(dict(metrics))
        return False


class _FakeProgress:
    def __init__(self) -> None:
        self.tasks: list[tuple[str, dict[str, Any]]] = []
        self.updates: list[dict[str, Any]] = []
        self.advances: list[int] = []

    def add_task(self, description: str, **kwargs: Any) -> int:
        self.tasks.append((description, kwargs))
        return len(self.tasks) - 1

    def update(self, task_id: int, **kwargs: Any) -> None:
        self.updates.append({"task_id": task_id, **kwargs})

    def advance(self, task_id: int, advance: int = 1) -> None:
        self.advances.append(advance)

    def reset(self, task_id: int, **kwargs: Any) -> None:
        return None


def _make_experiment(
    events: list[str],
    *,
    epochs: int = 1,
    eval_interval: int = 1,
    checkpoint_interval: int = 1000,
) -> SimpleNamespace:
    loader = _FakeLoader()
    return SimpleNamespace(
        epochs=epochs,
        checkpoint_interval=checkpoint_interval,
        eval_interval=eval_interval,
        train_loader=loader,
        val_loader=loader,
        model=SimpleNamespace(state_dict=lambda: {}),
        strategy=_EventStrategy(events),
        tracker=_PhaseTracker(events),
        checkpoints=None,
    )


@pytest.fixture(autouse=True)
def _silence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_module, "log_lrs", lambda *a, **k: None)
    monkeypatch.setattr(engine_module.mlflow, "log_metric", lambda *a, **k: None)
    monkeypatch.setattr(engine_module.mlflow, "set_tag", lambda *a, **k: None)


def test_train_metrics_logged_before_eval(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    logged: list[dict[str, float]] = []

    def fake_log(metrics: dict[str, float], step: int, synchronous: bool = True) -> None:
        logged.append(dict(metrics))
        events.append(f"log:{','.join(sorted(metrics))}")

    monkeypatch.setattr(engine_module.mlflow, "log_metrics", fake_log)

    engine = Engine(
        experiment=_make_experiment(events), runtime=None, progress=None
    )
    engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

    train_log = next(
        i for i, event in enumerate(events) if event.startswith("log:train")
    )
    assert train_log < events.index("validation_step")
    # Each phase logs only its own keys: the clear between them holds.
    assert logged == [{"train_entropy": 0.1}, {"val_entropy": 0.1}]


def test_train_examples_per_second_logged_from_batch_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    logged: list[tuple[str, float, int, bool]] = []
    ticks = iter([100.0, 100.4])
    monkeypatch.setattr(engine_module, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(
        engine_module.mlflow,
        "log_metric",
        lambda name, value, *, step, synchronous: logged.append(
            (name, value, step, synchronous)
        ),
    )

    engine = Engine(
        experiment=_make_experiment(events), runtime=None, progress=None
    )
    # The denominator is the sampler length, even when it differs from the
    # fake loader's dataset length.
    engine.experiment.train_loader.sampler = range(8)
    engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

    # Eight sampler examples; 0.4 s of timed training work.
    assert logged == [
        ("train_examples_per_second", pytest.approx(20.0), 1, False)
    ]


def test_train_examples_per_second_skips_zero_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    logged: list[tuple[str, float, int, bool]] = []
    ticks = iter([100.0, 100.0])
    monkeypatch.setattr(engine_module, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(
        engine_module.mlflow,
        "log_metric",
        lambda name, value, *, step, synchronous: logged.append(
            (name, value, step, synchronous)
        ),
    )

    engine = Engine(
        experiment=_make_experiment(events), runtime=None, progress=None
    )
    engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

    assert logged == []


def test_early_stop_sees_train_and_val_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    stopper = _CapturingStopper()
    monkeypatch.setattr(engine_module.mlflow, "log_metrics", lambda *a, **k: None)

    engine = Engine(
        experiment=_make_experiment(events),
        runtime=None,
        progress=None,
        early_stopper=stopper,
    )
    engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

    assert stopper.seen == [{"train_entropy": 0.1, "val_entropy": 0.1}]


def test_best_tags_include_val_metrics_on_eval_epoch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    tags: dict[str, object] = {}
    monkeypatch.setattr(engine_module.mlflow, "log_metrics", lambda *a, **k: None)
    monkeypatch.setattr(
        engine_module.mlflow,
        "set_tag",
        lambda key, value: tags.__setitem__(key, value),
    )

    engine = Engine(
        experiment=_make_experiment(events), runtime=None, progress=None
    )
    engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

    # _log_best runs on the union, so a val metric updates its top.* tag.
    assert tags["top.train_entropy"] == 0.1
    assert tags["top.val_entropy"] == 0.1


def test_epoch_progress_uses_absolute_completed_epochs() -> None:
    events: list[str] = []
    epoch_bar = _FakeProgress()
    example_bar = _FakeProgress()
    engine = Engine(
        experiment=_make_experiment(events, epochs=5, eval_interval=0),
        runtime=None,
        progress=(epoch_bar, example_bar, example_bar),
    )

    engine.fit(start_epoch=3, run_id="r", experiment_id="exp-1")

    assert epoch_bar.tasks == [("Epochs", {"total": 5})]
    assert epoch_bar.updates == [{"task_id": 0, "completed": 2}]
    assert sum(epoch_bar.advances) == 3


def test_eval_epoch_flushes_before_reducing() -> None:
    events: list[str] = []
    engine = Engine(
        experiment=_make_experiment(events), runtime=None, progress=None
    )

    engine.eval_epoch(epoch=1)

    assert events.index("flush_metrics") < events.index("calc:val")
