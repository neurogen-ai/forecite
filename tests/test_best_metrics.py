"""v2.6b best-metric logging: direction map, best-state update, seeding.

Covers plans/proposals/v2.6-best-metric-logging.md: AD3's explicit
direction map (with the F1 coverage guarantee that every metric name the
trackers emit resolves to a direction or is explicitly excluded), the
per-epoch best update, resume seeding from a prior run's history (AD4),
and the engine's incremental ``top.*`` run tags (AD1/AD2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

import neurogen.training.engine as engine_module
from neurogen.training.engine import Engine
from neurogen.training.tracking.best_metrics import (
    seed_best_from_history,
    resolve_direction,
    update_best,
)

# --- AD3 / F1: the direction map covers every emitted metric name --------

# Names each tracker subclass's calc_metrics can emit, as
# (name, expected direction or None for explicit/implicit exclusion).
# Sourced from the tracker implementations; ``{p}`` is the train/val prefix.
TRACKER_EMITTED_NAMES: dict[str, list[tuple[str, str | None]]] = {
    "MetricTracker (base)": [
        ("train_entropy", "min"),
        ("val_entropy", "min"),
    ],
    "ClassificationTracker": [
        ("val_MAE", "min"),
        ("val_roc_auc", "max"),
        ("val_balanced_accuracy", "max"),
        ("val_recall", "max"),
        ("val_precision", "max"),
        ("val_precision:class-0", "max"),
        ("val_recall:class-0", "max"),
        ("val_F1:class-0", "max"),
    ],
    "RegressionTracker": [
        ("train_MAE", "min"),
        ("train_WAPE", "min"),
    ],
    # TextAutoencoderTracker keeps no logit stores. The strategy logs train
    # scalars online; the tracker buffers val predictions and scores corpus
    # ROUGE/BLEU at the epoch boundary.
    "TextAutoencoderTracker": [
        ("train_perplexity", "min"),
        ("train_token_accuracy", "max"),
        ("val_perplexity", "min"),
        ("val_token_accuracy", "max"),
    ],
    "HSRegressionTracker": [
        ("val_sigma", None),  # learned sigma: no meaningful direction
        ("val_MAE", "min"),
        ("val_WAPE", "min"),
        ("val_3sd_capture", "max"),
    ],
    "OrdinalRegressionTracker": [
        ("val_MAE", "min"),
        ("val_WassersteinDist", "min"),
        ("val_entropy", "min"),
        ("val_roc_auc", "max"),
        ("val_0_ROC_AUC", "max"),
        ("val_w_PR_AUC", "max"),
        ("val_macro_PR_AUC", "max"),
        ("val_1_PR_AUC", "max"),
        ("val_w_F1", "max"),
        ("val_macro_F1", "max"),
        ("val_2_F1", "max"),
        ("val_w_accuracy", "max"),
        ("val_accuracy", "max"),
        ("val_w_recall", "max"),
        ("val_macro_recall", "max"),
        ("val_0_recall", "max"),
        ("val_w_precision", "max"),
        ("val_macro_precision", "max"),
        ("val_1_precision", "max"),
    ],
    "BinaryClassificationTracker": [
        ("val_MAE", "min"),
        ("val_roc_auc", "max"),
        ("val_PR_AUC", "max"),
        ("val_balanced_accuracy:50", "max"),
        ("val_F1:50", "max"),
        ("val_recall:50", "max"),
        ("val_precision:50", "max"),
        ("val_best_accuracy", "max"),
        ("val_best_accuracy_theta", None),  # threshold value, not a score
        ("val_F1:best_acc", "max"),
        ("val_precision:best_acc", "max"),
        ("val_recall:best_acc", "max"),
        ("val_best_f1", "max"),
        ("val_best_f1_theta", None),
        ("val_balanced_accuracy:best_f1", "max"),
        ("val_precision:best_f1", "max"),
        ("val_recall:best_f1", "max"),
        ("val_F1:micro", "max"),
        ("val_precision:micro", "max"),
        ("val_recall:micro", "max"),
    ],
}


@pytest.mark.parametrize(
    "tracker_name", sorted(TRACKER_EMITTED_NAMES), ids=str
)
def test_every_emitted_metric_resolves_or_is_excluded(tracker_name: str):
    """F1 check: no emitted name is misclassified; nothing is guessed."""
    for name, expected in TRACKER_EMITTED_NAMES[tracker_name]:
        assert resolve_direction(name) == expected, name


def test_config_override_wins_over_defaults():
    assert resolve_direction("val_MAE", {"val_MAE": "max"}) == "max"
    assert resolve_direction("val_custom", {"val_custom": "min"}) == "min"
    # override only touches exact names it declares
    assert resolve_direction("train_MAE", {"val_MAE": "max"}) == "min"


# --- per-epoch best update ------------------------------------------------


def test_update_best_tracks_min_and_max():
    state: dict[str, tuple[float, int]] = {}
    changed = update_best(
        state,
        {"train_loss": 2.0, "val_accuracy": 0.6},
        epoch=0,
    )
    assert changed == {"train_loss", "val_accuracy"}
    changed = update_best(
        state,
        {"train_loss": 1.0, "val_accuracy": 0.5},  # loss better, acc worse
        epoch=1,
    )
    assert changed == {"train_loss"}
    changed = update_best(
        state,
        {"train_loss": 1.5, "val_accuracy": 0.9},  # neither loss
        epoch=2,
    )
    assert changed == {"val_accuracy"}
    assert state == {"train_loss": (1.0, 1), "val_accuracy": (0.9, 2)}


def test_update_best_excludes_unresolvable_and_nan():
    state: dict[str, tuple[float, int]] = {}
    changed = update_best(
        state, {"val_sigma": 0.3, "val_MAE": float("nan")}, epoch=0
    )
    assert changed == set()
    assert state == {}


# --- AD4: resume seeding from a prior run's history -----------------------


class FakeMetricPoint:
    def __init__(self, value: float, step: int):
        self.value = value
        self.step = step


class FakeMlflowClient:
    def __init__(self, metrics: dict[str, float], history: dict[str, list]):
        self._metrics = metrics
        self._history = history

    def get_run(self, run_id: str):
        return SimpleNamespace(data=SimpleNamespace(metrics=self._metrics))

    def get_metric_history(self, run_id: str, key: str):
        return self._history.get(key, [])


def test_seed_prefers_prior_top_series_and_compounds():
    """A resumed run picks up the prior run's best (value, epoch) as-is."""
    client = FakeMlflowClient(
        metrics={"top-val_MAE": 0.4, "top-val_MAE-step": 3.0, "lr": 0.001},
        history={"top-val_MAE-step": [FakeMetricPoint(3.0, 3)]},
    )
    state = seed_best_from_history(client, "prior")
    assert state == {"val_MAE": (0.4, 3)}


def test_seed_falls_back_to_raw_history_for_pre_v26b_runs():
    client = FakeMlflowClient(
        metrics={"val_MAE": 0.5, "lr": 0.001},
        history={
            "val_MAE": [
                FakeMetricPoint(0.8, 0),
                FakeMetricPoint(0.6, 1),
                FakeMetricPoint(0.7, 2),
            ]
        },
    )
    state = seed_best_from_history(client, "prior")
    assert state == {"val_MAE": (0.6, 1)}


def test_seed_excludes_batch_and_unresolvable_metrics():
    client = FakeMlflowClient(
        metrics={"train_loss-batch": 0.1, "val_sigma": 0.2, "lr-0": 0.1},
        history={"train_loss-batch": [FakeMetricPoint(0.1, 0)]},
    )
    assert seed_best_from_history(client, "prior") == {}


# --- AD1/AD2: the engine writes incremental top.* tags -------------------


@dataclass
class FakeTracker:
    reports: dict[int, dict[str, float]]
    call_log: list = field(default_factory=list)

    def calc_metrics(self, prefix: str, step: int) -> None:
        self.call_log.append(("calc", prefix, step))

    def report(self, progress_bar: Any, epoch: int) -> dict[str, float]:
        return self.reports[epoch]

    def clear(self) -> None:
        self.call_log.append(("clear",))


class FakeLoader:
    def __init__(self, n: int):
        self.dataset = list(range(n))
        self.sampler = None

    def __iter__(self):
        return iter([])


def _make_experiment(
    reports: dict[int, dict[str, float]], *, epochs: int = 3
):
    loader = FakeLoader(8)
    strategy = SimpleNamespace(
        scheduler=None,
        optimizer=None,
        start_epoch=lambda epoch: None,
        training_step=lambda batch: None,
        scheduler_step=lambda: None,
        validation_step=lambda batch: None,
        flush_metrics=lambda: None,
        close=lambda: None,
    )
    return SimpleNamespace(
        epochs=epochs,
        checkpoint_interval=1000,  # never fires from epoch 1 on
        eval_interval=1000,  # never fires: val metrics ride the reports
        train_loader=loader,
        val_loader=loader,
        model=None,
        strategy=strategy,
        tracker=FakeTracker(reports),
        checkpoints=None,
    )


def test_engine_writes_best_tags_incrementally(monkeypatch):
    logged: list[tuple[dict[str, float], int]] = []
    tag_writes: list[tuple[str, Any]] = []
    monkeypatch.setattr(engine_module, "log_lrs", lambda *a, **k: None)
    monkeypatch.setattr(
        engine_module.mlflow,
        "log_metrics",
        lambda metrics, step, synchronous=True: logged.append(
            (dict(metrics), step)
        ),
    )
    monkeypatch.setattr(
        engine_module.mlflow,
        "set_tag",
        lambda k, v: tag_writes.append((k, v)),
    )

    reports = {
        1: {"train_loss": 2.0, "val_MAE": 0.8, "val_sigma": 0.3},
        2: {"train_loss": 1.0, "val_MAE": 0.9, "val_sigma": 0.3},
        3: {"train_loss": 1.5, "val_MAE": 0.7, "val_sigma": 0.3},
    }
    engine = Engine(
        experiment=_make_experiment(reports), runtime=None, progress=None
    )
    result = engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

    # the best-metric series is gone: only raw epoch metrics reach log_metrics
    assert logged == [
        (reports[1], 1),
        (reports[2], 2),
        (reports[3], 3),
    ]
    assert not any(k.startswith("top-") for m, _ in logged for k in m)

    # 4 metric-change events x 2 tags = 8 incremental writes, plus the
    # 2-tracked-metric end-of-fit flush of 4
    assert len(tag_writes) == 12
    # later writes win; the end-of-fit flush leaves the final state
    assert dict(tag_writes) == {
        "top.train_loss": 1.0,
        "top.train_loss-epoch": 2,
        "top.val_MAE": 0.7,
        "top.val_MAE-epoch": 3,
    }
    assert not any("sigma" in key for key, _ in tag_writes)
    # fit still returns the final epoch's reported dict
    assert result == reports[3]


def test_engine_initial_best_writes_carried_tags(monkeypatch):
    """AD4: a carried best that never improves is flushed as tags at end."""
    logged: list[tuple[dict[str, float], int]] = []
    tags: dict[str, Any] = {}
    monkeypatch.setattr(engine_module, "log_lrs", lambda *a, **k: None)
    monkeypatch.setattr(
        engine_module.mlflow,
        "log_metrics",
        lambda metrics, step, synchronous=True: logged.append(
            (dict(metrics), step)
        ),
    )
    monkeypatch.setattr(
        engine_module.mlflow, "set_tag", lambda k, v: tags.__setitem__(k, v)
    )

    reports = {1: {"val_MAE": 0.65}}  # resumed at epoch 1; prior best 0.6 @ 2
    engine = Engine(
        experiment=_make_experiment(reports, epochs=1),
        runtime=None,
        progress=None,
        initial_best={"val_MAE": (0.6, 2)},
    )
    engine.fit(start_epoch=1, run_id="r", experiment_id="exp-1")

    # only the raw epoch metrics are logged; no best-metric series
    assert logged == [({"val_MAE": 0.65}, 1)]
    assert tags == {"top.val_MAE": 0.6, "top.val_MAE-epoch": 2}
