"""Behaviour suite for :class:`neurogen.training.engine.Engine`.

Drives the public ``train_epoch``/``eval_epoch``/``fit`` entry points against a
fake strategy, tracker, and dataset. The epoch/batch loop, report ordering, and
dataset-epoch handoff are contracts; the checkpoint-before-eval ordering is
asserted because a run that stops early must keep the interval checkpoint.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

import neurogen.training.engine as engine_module
import neurogen.training.tracking.binary_classification_tracker as bct_module
from neurogen.training.engine import Engine
from neurogen.training.tracking import BinaryClassificationTracker


class _Batch:
    """Minimal canonical token batch: the engine reads ``x.shape[0]``."""

    def __init__(self, size: int = 2) -> None:
        self.x = torch.zeros(size, 3)
        self.y = None


class _FakeLoader:
    def __init__(self, *, dataset: object = None, batches: int = 0, n: int = 8):
        self.dataset = dataset if dataset is not None else list(range(n))
        self.sampler = None
        self._batches = [_Batch() for _ in range(batches)]

    def __iter__(self):
        return iter(self._batches)


class _RecordingDataset:
    def __init__(self) -> None:
        self.epochs: list[int] = []

    def __len__(self) -> int:
        return 8

    def set_epoch(self, epoch: int) -> None:
        self.epochs.append(epoch)


class _RecordingStrategy:
    """Records the dataset-epoch and bind hooks the engine fires."""

    def __init__(self) -> None:
        self.datasets: list[object] = []
        self.started: list[int] = []

    def start_epoch(self, *, epoch: int) -> None:
        self.started.append(epoch)

    def bind_dataset(self, dataset: object) -> None:
        self.datasets.append(dataset)

    def training_step(self, batch: Any) -> float:
        return 0.0

    def validation_step(self, batch: Any) -> float:
        return 0.0

    def flush_metrics(self) -> None:
        return None


class _BareStrategy:
    """A strategy without the optional ``bind_dataset`` hook."""

    def __init__(self) -> None:
        self.started: list[int] = []
        self.training_steps = 0
        self.validation_steps = 0
        self.flushes = 0

    def start_epoch(self, *, epoch: int) -> None:
        self.started.append(epoch)

    def training_step(self, batch: Any) -> float:
        self.training_steps += 1
        return 0.0

    def validation_step(self, batch: Any) -> float:
        self.validation_steps += 1
        return 0.0

    def flush_metrics(self) -> None:
        self.flushes += 1


class _PhaseTracker:
    """Reports only the metrics logged since the last clear()."""

    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.store: dict[str, float] = {}
        self.reports: list[tuple[Any, int]] = []

    def calc_metrics(self, *, prefix: str, step: int) -> None:
        self.events.append(f"calc:{prefix}")
        self.store[f"{prefix}_entropy"] = 0.1

    def report(self, progress_bar: Any, *, epoch: int) -> dict[str, float]:
        self.events.append("report")
        self.reports.append((progress_bar, epoch))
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


class _FakeCheckpoints:
    def __init__(self) -> None:
        self.saved_epochs: list[int] = []

    def save(self, *, state: Any, run_id: str, experiment_id: str) -> str:
        self.saved_epochs.append(state.epoch)
        return "checkpoint"


class _FakeStopper:
    """Stops at ``stop_epoch`` (or never when ``None``)."""

    def __init__(self, stop_epoch: int | None, stop_reason: str | None = None):
        self._stop_epoch = stop_epoch
        self.stop_reason = stop_reason
        self.stop_metric: str | None = None
        self.stop_epoch: int | None = None

    def prime(self) -> bool:
        return True

    def refresh(self, epoch: int) -> bool:
        return True

    def should_stop(self, metrics: dict[str, float], epoch: int) -> bool:
        if self._stop_epoch is None or epoch != self._stop_epoch:
            return False
        self.stop_metric = "val_accuracy"
        self.stop_epoch = epoch
        return True


@pytest.fixture(autouse=True)
def _silence_mlflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_module, "log_lrs", lambda *a, **k: None)
    monkeypatch.setattr(engine_module.mlflow, "log_metrics", lambda *a, **k: None)
    monkeypatch.setattr(engine_module.mlflow, "log_metric", lambda *a, **k: None)
    monkeypatch.setattr(engine_module.mlflow, "set_tag", lambda *a, **k: None)


def _make_event_experiment(
    events: list[str],
    *,
    epochs: int = 1,
    eval_interval: int = 1,
    checkpoint_interval: int = 1000,
) -> SimpleNamespace:
    loader = _FakeLoader(batches=2)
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


def _make_checkpoint_experiment(
    *, epochs: int, checkpoint_interval: int
) -> SimpleNamespace:
    loader = _FakeLoader(batches=0)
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
    return SimpleNamespace(
        epochs=epochs,
        checkpoint_interval=checkpoint_interval,
        eval_interval=1000,  # never fires: val metrics ride the reports
        train_loader=loader,
        val_loader=loader,
        model=SimpleNamespace(state_dict=lambda: {}),
        strategy=strategy,
        tracker=SimpleNamespace(
            calc_metrics=lambda *, prefix, step: None,
            report=lambda progress_bar, epoch: reports[epoch],
            clear=lambda: None,
        ),
        checkpoints=_FakeCheckpoints(),
    )


class TestDatasetEpochHandoff:
    """The engine hands the dataset to epoch- and offset-aware strategies."""

    def test_train_epoch_sets_epoch_and_binds_dataset(self) -> None:
        dataset = _RecordingDataset()
        strategy = _RecordingStrategy()
        experiment = SimpleNamespace(
            epochs=1,
            strategy=strategy,
            train_loader=_FakeLoader(dataset=dataset, batches=2),
        )
        engine = Engine(experiment=experiment, runtime=None, progress=None)

        engine.train_epoch(epoch=7)

        assert dataset.epochs == [7]
        assert strategy.datasets == [dataset]

    def test_eval_epoch_sets_epoch_and_binds_dataset(self) -> None:
        dataset = _RecordingDataset()
        strategy = _RecordingStrategy()
        experiment = SimpleNamespace(
            strategy=strategy,
            val_loader=_FakeLoader(dataset=dataset, batches=2),
            tracker=SimpleNamespace(calc_metrics=lambda *, prefix, step: None),
        )
        engine = Engine(experiment=experiment, runtime=None, progress=None)

        engine.eval_epoch(epoch=4)

        assert dataset.epochs == [4]
        assert strategy.datasets == [dataset]

    @pytest.mark.parametrize("phase", ["train", "eval"])
    def test_missing_dataset_and_strategy_hooks_are_noops(self, phase: str) -> None:
        loader = _FakeLoader(dataset=list(range(8)), batches=1)
        strategy = _BareStrategy()
        experiment = SimpleNamespace(
            epochs=1,
            strategy=strategy,
            train_loader=loader,
            val_loader=loader,
            tracker=SimpleNamespace(calc_metrics=lambda *, prefix, step: None),
        )
        engine = Engine(experiment=experiment, runtime=None, progress=None)

        getattr(engine, f"{phase}_epoch")(epoch=1)

        assert strategy.started == ([1] if phase == "train" else [])
        assert strategy.flushes == 1
        assert strategy.training_steps == (1 if phase == "train" else 0)
        assert strategy.validation_steps == (1 if phase == "eval" else 0)


class TestReportingOrder:
    """Train metrics are logged before eval and each phase clears its store."""

    def test_train_metrics_logged_before_eval(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []
        logged: list[dict[str, float]] = []

        def fake_log(
            metrics: dict[str, float], step: int, synchronous: bool = True
        ) -> None:
            logged.append(dict(metrics))
            events.append(f"log:{','.join(sorted(metrics))}")

        monkeypatch.setattr(engine_module.mlflow, "log_metrics", fake_log)

        engine = Engine(
            experiment=_make_event_experiment(events), runtime=None, progress=None
        )
        engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

        train_log = next(
            i for i, event in enumerate(events) if event.startswith("log:train")
        )
        assert train_log < events.index("validation_step")
        # Each phase logs only its own keys: the clear between them holds.
        assert logged == [{"train_entropy": 0.1}, {"val_entropy": 0.1}]

    def test_early_stop_sees_train_and_val_metrics(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []
        stopper = _CapturingStopper()
        monkeypatch.setattr(
            engine_module.mlflow, "log_metrics", lambda *a, **k: None
        )

        engine = Engine(
            experiment=_make_event_experiment(events),
            runtime=None,
            progress=None,
            early_stopper=stopper,
        )
        engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

        assert stopper.seen == [{"train_entropy": 0.1, "val_entropy": 0.1}]

    def test_best_tags_include_val_metrics_on_eval_epoch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []
        tags: dict[str, object] = {}
        monkeypatch.setattr(
            engine_module.mlflow, "log_metrics", lambda *a, **k: None
        )
        monkeypatch.setattr(
            engine_module.mlflow,
            "set_tag",
            lambda key, value: tags.__setitem__(key, value),
        )

        engine = Engine(
            experiment=_make_event_experiment(events), runtime=None, progress=None
        )
        engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

        # _log_best runs on the union, so a val metric updates its top.* tag.
        assert tags["top.train_entropy"] == 0.1
        assert tags["top.val_entropy"] == 0.1

    def test_eval_epoch_flushes_before_reducing(self) -> None:
        events: list[str] = []
        engine = Engine(
            experiment=_make_event_experiment(events), runtime=None, progress=None
        )

        engine.eval_epoch(epoch=1)

        assert events.index("flush_metrics") < events.index("calc:val")

    def test_train_examples_per_second_uses_sampler_length(
        self, monkeypatch: pytest.MonkeyPatch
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
            experiment=_make_event_experiment(events), runtime=None, progress=None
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
        self, monkeypatch: pytest.MonkeyPatch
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
            experiment=_make_event_experiment(events), runtime=None, progress=None
        )
        engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

        assert logged == []

    def test_epoch_progress_uses_absolute_completed_epochs(self) -> None:
        events: list[str] = []
        epoch_bar = _FakeProgress()
        example_bar = _FakeProgress()
        engine = Engine(
            experiment=_make_event_experiment(events, epochs=5, eval_interval=0),
            runtime=None,
            progress=(epoch_bar, example_bar, example_bar),
        )

        engine.fit(start_epoch=3, run_id="r", experiment_id="exp-1")

        assert epoch_bar.tasks == [("Epochs", {"total": 5})]
        assert epoch_bar.updates == [{"task_id": 0, "completed": 2}]
        assert sum(epoch_bar.advances) == 3


class TestCheckpointOrdering:
    """Checkpointing happens before eval and the early-stop check."""

    def test_stopping_epoch_still_writes_checkpoint(self) -> None:
        experiment = _make_checkpoint_experiment(
            epochs=3, checkpoint_interval=1
        )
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

    def test_baseline_moved_reason_is_surfaced(self) -> None:
        experiment = _make_checkpoint_experiment(
            epochs=2, checkpoint_interval=1
        )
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

    def test_epochs_before_the_stop_still_checkpoint(self) -> None:
        experiment = _make_checkpoint_experiment(
            epochs=3, checkpoint_interval=1
        )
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

    def test_unstopped_run_checkpoints_on_interval_epochs(self) -> None:
        experiment = _make_checkpoint_experiment(
            epochs=4, checkpoint_interval=2
        )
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


class TestHeadlessReporting:
    """A rich-less container runs with ``progress=None`` and no console."""

    def test_fit_without_progress_bars_reports_with_none_progress_bar(self) -> None:
        events: list[str] = []
        experiment = _make_event_experiment(events)
        engine = Engine(experiment=experiment, runtime=None, progress=None)

        metrics = engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

        assert metrics == {"train_entropy": 0.1, "val_entropy": 0.1}
        assert experiment.tracker.reports
        assert all(bar is None for bar, _epoch in experiment.tracker.reports)

    def test_tracker_report_without_progress_bar_returns_metrics(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Headless report returns aggregated metrics without rendering rich."""
        tracker = BinaryClassificationTracker(
            device=torch.device("cpu"), dtype=torch.float32
        )
        # no MLflow server in unit tests; monkeypatch restores after each test
        monkeypatch.setattr(
            bct_module.mlflow, "log_figure", lambda *a, **k: None
        )

        torch.manual_seed(42)
        B = 32
        logits = torch.randn(B, 1)
        y = (torch.rand(B, 1) > 0.5).float()
        ids = torch.arange(B).float().unsqueeze(-1)
        tracker.process_values((ids,), ("train_ids",))
        tracker.process_values((logits,), ("train_logits",))
        tracker.process_values((y,), ("train_y",))
        tracker.calc_metrics(prefix="train", step=0)

        metrics = tracker.report(progress_bar=None, epoch=0)

        assert isinstance(metrics, dict)
        assert metrics
        for name, score in metrics.items():
            assert isinstance(score, float)
