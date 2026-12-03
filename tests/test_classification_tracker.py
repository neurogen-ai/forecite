"""Classification tracker: binary sigmoid and multiclass softmax ownership.

The strategy writes only ``{prefix}_logits``. The tracker validates the logits
width against its configured ``n_out``, derives probabilities locally, and logs
multiclass confusion-matrix and per-class metrics.
"""

from __future__ import annotations

import pytest
import torch

import neurogen.training.strategies.base  # noqa: F401 — breaks circular import
import neurogen.training.tracking.classification_tracker as ct_module
from neurogen.training.tracking import ClassificationTracker


def _make_tracker(
    monkeypatch: pytest.MonkeyPatch, *, n_out: int
) -> ClassificationTracker:
    tracker = ClassificationTracker(
        device=torch.device("cpu"), dtype=torch.float32, n_out=n_out
    )
    monkeypatch.setattr(ct_module.mlflow, "log_figure", lambda *a, **k: None)
    return tracker


def _feed(
    tracker: ClassificationTracker,
    *,
    logits: torch.Tensor,
    y: torch.Tensor,
    prefix: str = "train",
) -> None:
    ids = torch.arange(logits.size(0)).float().unsqueeze(-1)
    tracker.process_values((ids,), (f"{prefix}_ids",))
    tracker.process_values((logits,), (f"{prefix}_logits",))
    tracker.process_values((y,), (f"{prefix}_y",))


def test_store_names_exclude_probabilities() -> None:
    assert "train_probs" not in ClassificationTracker.store_names
    assert "val_probs" not in ClassificationTracker.store_names


def test_binary_probs_are_sigmoid(monkeypatch: pytest.MonkeyPatch) -> None:
    tracker = _make_tracker(monkeypatch, n_out=1)
    logits = torch.randn(8, 1)

    probs = tracker._derive_probs(logits)
    preds = tracker._derive_preds(probs)

    assert torch.allclose(probs, torch.sigmoid(logits))
    assert preds.shape == logits.shape
    assert torch.equal(preds, (probs > 0.5).long())


def test_multiclass_probs_are_softmax(monkeypatch: pytest.MonkeyPatch) -> None:
    tracker = _make_tracker(monkeypatch, n_out=3)
    logits = torch.randn(8, 3)

    probs = tracker._derive_probs(logits)
    preds = tracker._derive_preds(probs)

    assert torch.allclose(probs, torch.softmax(logits, dim=-1))
    assert torch.allclose(probs.sum(dim=-1), torch.ones(8))
    assert preds.shape == (8,)
    assert torch.equal(preds, torch.argmax(probs, dim=-1))


def test_multiclass_calc_metrics_logs_confusion_and_per_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = _make_tracker(monkeypatch, n_out=3)
    logged: list[str] = []
    monkeypatch.setattr(
        ct_module.mlflow,
        "log_figure",
        lambda fig, path, **kwargs: logged.append(path),
    )
    torch.manual_seed(7)
    B, C = 32, 3
    logits = torch.randn(B, C)
    y = torch.randint(0, C, (B, 1)).long()
    _feed(tracker, prefix="val", logits=logits, y=y)

    tracker.calc_metrics(prefix="val", step=1)

    assert any("confusion-matrix" in path for path in logged)
    for class_index in range(C):
        for metric in ("precision", "recall", "F1"):
            assert f"val_{metric}:class-{class_index}" in tracker.metric_store
    assert "val_probs" not in tracker.stores


def test_multiclass_n_out_mismatch_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = _make_tracker(monkeypatch, n_out=3)
    logits = torch.randn(8, 2)
    y = torch.randint(0, 2, (8, 1)).long()
    _feed(tracker, logits=logits, y=y)

    with pytest.raises(ValueError, match="n_out=3"):
        tracker.calc_metrics(prefix="train", step=0)


def test_binary_n_out_mismatch_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = _make_tracker(monkeypatch, n_out=1)
    logits = torch.randn(8, 3)
    y = torch.randint(0, 2, (8, 1)).long()
    _feed(tracker, logits=logits, y=y)

    with pytest.raises(ValueError, match="n_out=1"):
        tracker.calc_metrics(prefix="train", step=0)


def test_targets_must_carry_one_class_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = _make_tracker(monkeypatch, n_out=3)
    logits = torch.randn(8, 3)
    y = torch.zeros(8, 3, dtype=torch.long)
    _feed(tracker, logits=logits, y=y)

    with pytest.raises(ValueError, match="one class index per example"):
        tracker.calc_metrics(prefix="train", step=0)


def test_per_class_metric_names_resolve() -> None:
    from neurogen.training.tracking.best_metrics import resolve_direction

    for prefix in ("train", "val"):
        for class_index in range(3):
            assert resolve_direction(
                f"{prefix}_precision:class-{class_index}"
            ) == "max"
            assert resolve_direction(
                f"{prefix}_recall:class-{class_index}"
            ) == "max"
            assert resolve_direction(f"{prefix}_F1:class-{class_index}") == "max"
