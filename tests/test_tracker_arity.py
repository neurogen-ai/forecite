"""Binary classification tracker arity and probability ownership.

The tracker gathers logits only: single-output logits take the binary sigmoid
path with an (B, 1)/flat width guard, while wider logits route to the
multi-label metrics with sigmoid probabilities.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import neurogen.training.strategies.base  # noqa: F401 — breaks circular import
import neurogen.training.tracking.binary_classification_tracker as bct_module
from neurogen.training.tracking import BinaryClassificationTracker


def _make_tracker(monkeypatch: pytest.MonkeyPatch) -> BinaryClassificationTracker:
    tracker = BinaryClassificationTracker(
        device=torch.device("cpu"), dtype=torch.float32
    )
    monkeypatch.setattr(bct_module.mlflow, "log_figure", lambda *a, **k: None)
    return tracker


def _feed_binary(
    tracker: BinaryClassificationTracker,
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
    assert "train_probs" not in BinaryClassificationTracker.store_names
    assert "val_probs" not in BinaryClassificationTracker.store_names


def test_binary_metrics_are_derived_from_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sklearn.metrics import balanced_accuracy_score, f1_score

    tracker = _make_tracker(monkeypatch)
    tracker._log_plots = lambda **kwargs: None  # type: ignore[method-assign]
    torch.manual_seed(42)
    B = 64
    logits = torch.randn(B, 1)
    y = (torch.rand(B, 1) > 0.5).long()
    _feed_binary(tracker, logits=logits, y=y)

    tracker.calc_metrics(prefix="train", step=0)

    probs = torch.sigmoid(logits).reshape(-1).numpy()
    preds = (probs > 0.5).astype(np.int64)
    expected = {
        "train_MAE": float(np.mean(np.abs(y.reshape(-1).numpy() - probs))),
        "train_balanced_accuracy:50": balanced_accuracy_score(
            y.reshape(-1).numpy(), preds
        ),
        "train_F1:50": f1_score(y.reshape(-1).numpy(), preds),
    }
    actual = {k: v[0].score for k, v in tracker.metric_store.items()}
    for name, value in expected.items():
        assert actual[name] == pytest.approx(value)
    assert "train_probs" not in tracker.stores


def test_flat_logits_are_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    tracker = _make_tracker(monkeypatch)
    tracker._log_plots = lambda **kwargs: None  # type: ignore[method-assign]
    logits = torch.randn(8)
    y = torch.randint(0, 2, (8, 1)).long()
    _feed_binary(tracker, logits=logits, y=y)

    tracker.calc_metrics(prefix="train", step=0)

    assert "train_MAE" in tracker.metric_store


def test_multilabel_metrics_macro_micro(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = _make_tracker(monkeypatch)
    torch.manual_seed(7)
    B, C = 32, 3
    logits = torch.randn(B, C)
    probs = torch.sigmoid(logits)
    y = (torch.rand(B, C) > 0.5).float()
    _feed_binary(tracker, logits=logits, y=y)

    from sklearn.metrics import f1_score, precision_score, recall_score

    preds = (probs > 0.5).long()
    expected = {
        f"train_F1:{avg}": f1_score(
            y.long().numpy(), preds.numpy(), average=avg, zero_division=0
        )
        for avg in ("macro", "micro")
    }
    expected.update(
        {
            f"train_precision:{avg}": precision_score(
                y.long().numpy(), preds.numpy(), average=avg, zero_division=0
            )
            for avg in ("macro", "micro")
        }
    )
    expected.update(
        {
            f"train_recall:{avg}": recall_score(
                y.long().numpy(), preds.numpy(), average=avg, zero_division=0
            )
            for avg in ("macro", "micro")
        }
    )

    tracker.calc_metrics(prefix="train", step=0)

    actual = {k: v[0].score for k, v in tracker.metric_store.items()}
    for key, value in expected.items():
        assert key in actual, f"missing metric {key}"
        assert actual[key] == pytest.approx(value)
    assert "train_probs" not in tracker.stores


def test_multilabel_plots_capped(monkeypatch: pytest.MonkeyPatch):
    tracker = _make_tracker(monkeypatch)
    logged: list[str] = []
    monkeypatch.setattr(
        bct_module.mlflow,
        "log_figure",
        lambda fig, path, **k: logged.append(path),
    )
    B, C = 16, 13  # above the 10-class cap
    logits = torch.randn(B, C)
    y = (torch.rand(B, C) > 0.5).float()
    _feed_binary(tracker, prefix="val", logits=logits, y=y)

    tracker.calc_metrics(prefix="val", step=1)

    class_ids = {int(p.split("class-")[1].split("-")[0]) for p in logged}
    assert max(class_ids) == 9, "plots must be capped at the first 10 classes"


def test_multilabel_logits_bypass_binary_width_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wider logits are valid multi-label input, not a binary-arity error."""
    tracker = _make_tracker(monkeypatch)
    logits = torch.randn(8, 3)
    y = (torch.rand(8, 3) > 0.5).float()
    _feed_binary(tracker, logits=logits, y=y)

    tracker.calc_metrics(prefix="train", step=0)

    assert "train_F1:micro" in tracker.metric_store
