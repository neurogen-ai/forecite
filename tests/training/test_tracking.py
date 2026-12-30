"""Behaviour suite for the tracking package.

One module suite for ``neurogen.training.tracking``: the metric trackers, the
param walker/key scheme and its compose step, best-metric tracking and the
background text-metrics worker. Each tracker class pins the metrics it owns and
the transform it derives them from; the tracker is a black box driven through
``process_values``/``log_metric`` and read back through ``metric_store``.

A few cases reach a seam with no public equivalent and say so at the call site:
``MetricTracker._gather_store`` (the gather/export boundary, which has no
public accessor) and ``TextAutoencoderTracker``'s prediction buffers (retention
is not observable after the ``corpus_metrics`` guard).
"""

from __future__ import annotations

import ast
import logging
import math
import sys
import threading
import types
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlflow
import numpy as np
import pytest
import torch

import neurogen.training.strategies.base  # noqa: F401 — breaks circular import
from neurogen.config.numerics import NumericsConfig
import neurogen.training.engine as engine_module
from neurogen.training.engine import Engine
from neurogen.training.pipeline.train import compose_train_params
from neurogen.training.tracking import (
    BinaryClassificationTracker,
    MetricTracker,
    MulticlassClassificationTracker,
    RegregressionTracker,
    TextAutoencoderTracker,
    collect_scalars,
    log_params_guarded,
    resolve_keys,
)
from neurogen.training.tracking.best_metrics import (
    resolve_direction,
    seed_best_from_history,
    update_best,
)
from neurogen.training.tracking.param_keys import SUFFIX_RULES
from neurogen.training.tracking.params import (
    MLFLOW_MAX_PARAM_KEY_LENGTH,
    MLFLOW_MAX_PARAM_VALUE_LENGTH,
    Leaf,
)
from neurogen.training.tracking.text_metrics_worker import (
    TextMetricsJob,
    TextMetricsWorker,
    compute_text_metrics,
)

CPU = torch.device("cpu")
FP32 = torch.float32


def _feed(tracker: MetricTracker, prefix: str, **stores: torch.Tensor) -> None:
    """Write named tensors into ``{prefix}_{name}`` stores in one call."""
    tracker.process_values(
        tuple(stores.values()), tuple(f"{prefix}_{name}" for name in stores)
    )


def _ids(n: int) -> torch.Tensor:
    return torch.arange(n).float().unsqueeze(-1)


def _scores(tracker: MetricTracker) -> dict[str, float]:
    return {name: points[0].score for name, points in tracker.metric_store.items()}


@pytest.fixture()
def logged_figures(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Silence MLflow plot logging and record the artifact paths it gets."""
    paths: list[str] = []
    monkeypatch.setattr(
        mlflow,
        "log_figure",
        lambda figure, path, **kwargs: paths.append(path),
    )
    return paths


# --------------------------------------------------------------------------
# Store ownership
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tracker_cls",
    [BinaryClassificationTracker, MulticlassClassificationTracker],
    ids=["binary", "multiclass"],
)
def test_store_names_exclude_probabilities(tracker_cls: type[MetricTracker]) -> None:
    """The strategy writes logits only; the tracker derives probabilities."""
    assert "train_probs" not in tracker_cls.store_names
    assert "val_probs" not in tracker_cls.store_names


# --------------------------------------------------------------------------
# Regression family
# --------------------------------------------------------------------------


class TestRegressionTracker:
    def test_mae_and_wape_are_reduced_from_stores(
        self, logged_figures: list[str]
    ) -> None:
        tracker = RegregressionTracker(device=CPU, dtype=FP32)
        preds = torch.tensor([[1.0], [2.0], [4.0]])
        y = torch.tensor([[1.0], [3.0], [2.0]])
        _feed(tracker, "train", ids=_ids(3), preds=preds, y=y)

        tracker.calc_metrics(prefix="train", step=0)

        scores = _scores(tracker)
        assert set(scores) == {"train_MAE", "train_WAPE"}
        assert scores["train_MAE"] == pytest.approx(
            float(np.mean(np.abs(y.numpy() - preds.numpy())))
        )
        assert scores["train_WAPE"] == pytest.approx(
            float((torch.abs(y - preds).sum() / y.sum()) * 100)
        )
        assert tracker.metric_store["train_MAE"][0].weight == 3

    def test_accepts_flat_targets_for_single_prediction(
        self, logged_figures: list[str]
    ) -> None:
        tracker = RegregressionTracker(device=CPU, dtype=FP32)
        preds = torch.tensor([[1.0], [2.0], [4.0]])
        y = torch.tensor([1.0, 3.0, 2.0])
        _feed(tracker, "train", ids=_ids(3), preds=preds, y=y)

        tracker.calc_metrics(prefix="train", step=0)

        scores = _scores(tracker)
        assert scores["train_MAE"] == pytest.approx(1.0)
        assert scores["train_WAPE"] == pytest.approx(
            float((torch.abs(y - preds.reshape(-1)).sum() / y.sum()) * 100)
        )


# --------------------------------------------------------------------------
# Binary classification tracker (logits in, threshold metrics out)
# --------------------------------------------------------------------------


class TestBinaryClassificationTracker:
    def test_binary_metrics_are_derived_from_logits(
        self, logged_figures: list[str]
    ) -> None:
        from sklearn.metrics import balanced_accuracy_score, f1_score

        tracker = BinaryClassificationTracker(device=CPU, dtype=FP32)
        torch.manual_seed(42)
        logits = torch.randn(64, 1)
        y = (torch.rand(64, 1) > 0.5).long()
        _feed(tracker, "train", ids=_ids(64), logits=logits, y=y)

        tracker.calc_metrics(prefix="train", step=0)

        probs = torch.sigmoid(logits).reshape(-1).numpy()
        preds = (probs > 0.5).astype(np.int64)
        y_flat = y.reshape(-1).numpy()
        expected = {
            "train_MAE": float(np.mean(np.abs(y_flat - probs))),
            "train_balanced_accuracy:50": balanced_accuracy_score(y_flat, preds),
            "train_F1:50": f1_score(y_flat, preds),
        }
        actual = _scores(tracker)
        for name, value in expected.items():
            assert actual[name] == pytest.approx(value)
        assert "train_probs" not in tracker.stores

    def test_flat_logits_are_accepted(self, logged_figures: list[str]) -> None:
        tracker = BinaryClassificationTracker(device=CPU, dtype=FP32)
        _feed(
            tracker,
            "train",
            ids=_ids(8),
            logits=torch.randn(8),
            y=torch.randint(0, 2, (8, 1)).long(),
        )

        tracker.calc_metrics(prefix="train", step=0)

        assert "train_MAE" in tracker.metric_store

    def test_multilabel_metrics_macro_micro(
        self, logged_figures: list[str]
    ) -> None:
        from sklearn.metrics import f1_score, precision_score, recall_score

        tracker = BinaryClassificationTracker(device=CPU, dtype=FP32)
        torch.manual_seed(7)
        logits = torch.randn(32, 3)
        y = (torch.rand(32, 3) > 0.5).float()
        _feed(tracker, "train", ids=_ids(32), logits=logits, y=y)

        preds = (torch.sigmoid(logits) > 0.5).long()
        expected: dict[str, float] = {}
        for average in ("macro", "micro"):
            expected[f"train_F1:{average}"] = f1_score(
                y.long().numpy(), preds.numpy(), average=average, zero_division=0
            )
            expected[f"train_precision:{average}"] = precision_score(
                y.long().numpy(), preds.numpy(), average=average, zero_division=0
            )
            expected[f"train_recall:{average}"] = recall_score(
                y.long().numpy(), preds.numpy(), average=average, zero_division=0
            )

        tracker.calc_metrics(prefix="train", step=0)

        actual = _scores(tracker)
        for key, value in expected.items():
            assert key in actual, f"missing metric {key}"
            assert actual[key] == pytest.approx(value)
        assert "train_probs" not in tracker.stores

    def test_multilabel_plots_capped(self, logged_figures: list[str]) -> None:
        tracker = BinaryClassificationTracker(device=CPU, dtype=FP32)
        logits = torch.randn(16, 13)  # above the 10-class cap
        y = (torch.rand(16, 13) > 0.5).float()
        _feed(tracker, "val", ids=_ids(16), logits=logits, y=y)

        tracker.calc_metrics(prefix="val", step=1)

        class_ids = {
            int(path.split("class-")[1].split("-")[0]) for path in logged_figures
        }
        assert max(class_ids) == 9, "plots must be capped at the first 10 classes"

    def test_multilabel_logits_bypass_binary_width_guard(
        self, logged_figures: list[str]
    ) -> None:
        """Wider logits are valid multi-label input, not a binary-arity error."""
        tracker = BinaryClassificationTracker(device=CPU, dtype=FP32)
        _feed(
            tracker,
            "train",
            ids=_ids(8),
            logits=torch.randn(8, 3),
            y=(torch.rand(8, 3) > 0.5).float(),
        )

        tracker.calc_metrics(prefix="train", step=0)

        assert "train_F1:micro" in tracker.metric_store


# --------------------------------------------------------------------------
# Multiclass classification tracker (softmax, one-vs-rest metrics)
# --------------------------------------------------------------------------


def _multiclass_fixture(
    *, batch: int = 30, n_classes: int = 3, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random logits with balanced class-index targets covering every class."""
    torch.manual_seed(seed)
    logits = torch.randn(batch, n_classes)
    y = (torch.arange(batch) % n_classes).long().unsqueeze(-1)
    return logits, y


def _softmax_preds(logits: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    probs = torch.softmax(logits.float(), dim=-1).numpy()
    return probs, probs.argmax(axis=-1)


class TestMulticlassClassificationTracker:
    def test_k3_metrics_match_sklearn(self, logged_figures: list[str]) -> None:
        from sklearn.metrics import (
            balanced_accuracy_score,
            log_loss,
            precision_recall_fscore_support,
        )

        tracker = MulticlassClassificationTracker(
            device=CPU, dtype=FP32, n_classes=3
        )
        logits, y = _multiclass_fixture()
        _feed(tracker, "val", ids=_ids(y.shape[0]), logits=logits, y=y)

        tracker.calc_metrics(prefix="val", step=0)

        probs, preds = _softmax_preds(logits)
        y_np = y.reshape(-1).numpy()
        labels = np.arange(3)
        scores = _scores(tracker)

        assert scores["val_accuracy"] == pytest.approx(
            float((preds == y_np).mean())
        )
        assert scores["val_balanced_accuracy"] == pytest.approx(
            balanced_accuracy_score(y_np, preds)
        )

        precision, recall, f1, support = precision_recall_fscore_support(
            y_np, preds, labels=labels, average=None, zero_division=0
        )
        for class_index in range(3):
            assert scores[f"val_precision:class-{class_index}"] == pytest.approx(
                precision[class_index]
            )
            assert scores[f"val_recall:class-{class_index}"] == pytest.approx(
                recall[class_index]
            )
            assert scores[f"val_F1:class-{class_index}"] == pytest.approx(
                f1[class_index]
            )
            assert scores[f"val_support:class-{class_index}"] == pytest.approx(
                float(support[class_index])
            )

        for average in ("macro", "micro", "weighted"):
            avg_precision, avg_recall, avg_f1, _ = (
                precision_recall_fscore_support(
                    y_np,
                    preds,
                    labels=labels,
                    average=average,
                    zero_division=0,
                )
            )
            assert scores[f"val_precision:{average}"] == pytest.approx(
                avg_precision
            )
            assert scores[f"val_recall:{average}"] == pytest.approx(avg_recall)
            assert scores[f"val_F1:{average}"] == pytest.approx(avg_f1)

        assert scores["val_log_loss"] == pytest.approx(
            log_loss(y_np, probs, labels=labels)
        )
        expected_class_names = {
            f"val_{metric}:class-{class_index}"
            for class_index in range(3)
            for metric in ("precision", "recall", "F1", "support")
        }
        assert expected_class_names <= set(scores)

    def test_k2_softmax_path_is_not_binary(
        self, logged_figures: list[str]
    ) -> None:
        tracker = MulticlassClassificationTracker(
            device=CPU, dtype=FP32, n_classes=2
        )
        logits, y = _multiclass_fixture(batch=20, n_classes=2, seed=4)
        _feed(tracker, "val", ids=_ids(y.shape[0]), logits=logits, y=y)

        tracker.calc_metrics(prefix="val", step=0)

        _, preds = _softmax_preds(logits)
        scores = _scores(tracker)
        assert scores["val_accuracy"] == pytest.approx(
            float((preds == y.reshape(-1).numpy()).mean())
        )
        # Softmax/argmax naming, not the binary sigmoid/threshold family.
        assert "val_F1:macro" in scores
        assert "val_precision:class-1" in scores
        assert "val_roc_auc:macro" in scores
        assert "val_MAE" not in scores
        assert "val_probs" not in tracker.stores

    def test_top_k_accuracy_matches_sklearn(
        self, logged_figures: list[str]
    ) -> None:
        from sklearn.metrics import top_k_accuracy_score

        tracker = MulticlassClassificationTracker(
            device=CPU, dtype=FP32, n_classes=3, top_k=(2,)
        )
        logits, y = _multiclass_fixture(batch=30, n_classes=3, seed=5)
        _feed(tracker, "val", ids=_ids(y.shape[0]), logits=logits, y=y)

        tracker.calc_metrics(prefix="val", step=0)

        probs, _ = _softmax_preds(logits)
        expected = top_k_accuracy_score(
            y.reshape(-1).numpy(), probs, k=2, labels=np.arange(3)
        )
        assert _scores(tracker)["val_top2_accuracy"] == pytest.approx(expected)

    def test_top_k_with_two_classes_raises(self) -> None:
        with pytest.raises(ValueError, match="n_classes >= 3"):
            MulticlassClassificationTracker(
                device=CPU, dtype=FP32, n_classes=2, top_k=(1,)
            )

    def test_roc_auc_uses_one_vs_rest(self, logged_figures: list[str]) -> None:
        from sklearn.metrics import roc_auc_score

        tracker = MulticlassClassificationTracker(
            device=CPU, dtype=FP32, n_classes=3
        )
        logits, y = _multiclass_fixture(batch=30, n_classes=3, seed=6)
        _feed(tracker, "val", ids=_ids(y.shape[0]), logits=logits, y=y)

        tracker.calc_metrics(prefix="val", step=0)

        probs, _ = _softmax_preds(logits)
        y_np = y.reshape(-1).numpy()
        labels = np.arange(3)
        scores = _scores(tracker)
        for class_index in range(3):
            expected = roc_auc_score(
                (y_np == class_index).astype(np.int64), probs[:, class_index]
            )
            assert scores[f"val_roc_auc:class-{class_index}"] == pytest.approx(
                expected
            )
        assert scores["val_roc_auc:macro"] == pytest.approx(
            roc_auc_score(
                y_np, probs, multi_class="ovr", average="macro", labels=labels
            )
        )
        assert scores["val_roc_auc:weighted"] == pytest.approx(
            roc_auc_score(
                y_np,
                probs,
                multi_class="ovr",
                average="weighted",
                labels=labels,
            )
        )

    def test_pr_auc_matches_sklearn_average_precision(
        self, logged_figures: list[str]
    ) -> None:
        from sklearn.metrics import average_precision_score

        tracker = MulticlassClassificationTracker(
            device=CPU, dtype=FP32, n_classes=3
        )
        logits, y = _multiclass_fixture(batch=30, n_classes=3, seed=7)
        _feed(tracker, "val", ids=_ids(y.shape[0]), logits=logits, y=y)

        tracker.calc_metrics(prefix="val", step=0)

        probs, _ = _softmax_preds(logits)
        y_np = y.reshape(-1).numpy()
        scores = _scores(tracker)
        per_class = []
        support = []
        for class_index in range(3):
            y_bin = (y_np == class_index).astype(np.int64)
            expected = average_precision_score(y_bin, probs[:, class_index])
            per_class.append(expected)
            support.append(float(y_bin.sum()))
            assert scores[f"val_PR_AUC:class-{class_index}"] == pytest.approx(
                expected
            )
        support_arr = np.array(support)
        assert scores["val_PR_AUC:macro"] == pytest.approx(
            float(np.mean(per_class))
        )
        assert scores["val_PR_AUC:weighted"] == pytest.approx(
            float(np.dot(np.array(per_class), support_arr) / support_arr.sum())
        )

    def test_absent_class_skips_curves_but_keeps_zero_class_metrics(
        self, logged_figures: list[str]
    ) -> None:
        from sklearn.metrics import (
            average_precision_score,
            precision_recall_fscore_support,
            roc_auc_score,
        )

        tracker = MulticlassClassificationTracker(
            device=CPU, dtype=FP32, n_classes=3
        )
        torch.manual_seed(8)
        batch = 20
        logits = torch.randn(batch, 3)
        y = (torch.arange(batch) % 2).long().unsqueeze(-1)  # class 2 absent
        _feed(tracker, "val", ids=_ids(batch), logits=logits, y=y)

        tracker.calc_metrics(prefix="val", step=0)

        probs, _ = _softmax_preds(logits)
        y_np = y.reshape(-1).numpy()
        labels = np.arange(3)
        scores = _scores(tracker)

        precision, recall, f1, support = precision_recall_fscore_support(
            y_np,
            probs.argmax(axis=-1),
            labels=labels,
            average=None,
            zero_division=0,
        )
        assert scores["val_precision:class-2"] == pytest.approx(precision[2])
        assert scores["val_recall:class-2"] == pytest.approx(recall[2])
        assert scores["val_F1:class-2"] == pytest.approx(f1[2])
        assert scores["val_support:class-2"] == pytest.approx(0.0)
        assert precision[2] == 0.0 and recall[2] == 0.0 and f1[2] == 0.0

        assert "val_roc_auc:class-2" not in scores
        assert "val_PR_AUC:class-2" not in scores

        present = [0, 1]
        present_support = support[present].astype(float)
        roc = np.array(
            [
                roc_auc_score(
                    (y_np == class_index).astype(np.int64),
                    probs[:, class_index],
                )
                for class_index in present
            ]
        )
        pr = np.array(
            [
                average_precision_score(
                    (y_np == class_index).astype(np.int64),
                    probs[:, class_index],
                )
                for class_index in present
            ]
        )
        assert scores["val_roc_auc:macro"] == pytest.approx(float(roc.mean()))
        assert scores["val_roc_auc:weighted"] == pytest.approx(
            float(np.dot(roc, present_support) / present_support.sum())
        )
        assert scores["val_PR_AUC:macro"] == pytest.approx(float(pr.mean()))
        assert scores["val_PR_AUC:weighted"] == pytest.approx(
            float(np.dot(pr, present_support) / present_support.sum())
        )

    def test_ignore_index_removes_rows_from_every_metric(
        self, logged_figures: list[str]
    ) -> None:
        """The ignored row predicts class 2, which no retained row does."""
        from sklearn.metrics import (
            balanced_accuracy_score,
            log_loss,
            precision_recall_fscore_support,
        )

        tracker = MulticlassClassificationTracker(
            device=CPU, dtype=FP32, n_classes=3, ignore_index=-1
        )
        logits = torch.tensor(
            [
                [3.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [3.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [0.0, 0.0, 9.0],  # ignored row; would add class 2 predictions
            ]
        )
        y = torch.tensor([[0], [1], [0], [1], [-1]])
        _feed(tracker, "val", ids=_ids(5), logits=logits, y=y)

        tracker.calc_metrics(prefix="val", step=0)

        kept_logits, kept_y = logits[:4], y[:4]
        probs, all_preds = _softmax_preds(kept_logits)
        kept_preds = probs.argmax(axis=-1)
        y_np = kept_y.reshape(-1).numpy()
        scores = _scores(tracker)

        # The fixture would widen the prediction set if the row leaked through.
        _, unfiltered_preds = _softmax_preds(logits)
        assert set(unfiltered_preds.tolist()) == {0, 1, 2}
        assert set(kept_preds.tolist()) == {0, 1}
        assert all_preds.tolist() == kept_preds.tolist()

        assert scores["val_accuracy"] == pytest.approx(
            float((kept_preds == y_np).mean())
        )
        assert scores["val_balanced_accuracy"] == pytest.approx(
            balanced_accuracy_score(y_np, kept_preds)
        )
        precision, recall, f1, support = precision_recall_fscore_support(
            y_np, kept_preds, labels=np.arange(3), average=None, zero_division=0
        )
        for class_index in range(3):
            assert scores[f"val_precision:class-{class_index}"] == pytest.approx(
                precision[class_index]
            )
            assert scores[f"val_recall:class-{class_index}"] == pytest.approx(
                recall[class_index]
            )
            assert scores[f"val_F1:class-{class_index}"] == pytest.approx(
                f1[class_index]
            )
            assert scores[f"val_support:class-{class_index}"] == pytest.approx(
                float(support[class_index])
            )
        assert scores["val_support:class-2"] == pytest.approx(0.0)
        assert "val_roc_auc:class-2" not in scores
        assert scores["val_log_loss"] == pytest.approx(
            log_loss(y_np, probs, labels=np.arange(3))
        )

    def test_empty_store_returns_without_metrics(self) -> None:
        tracker = MulticlassClassificationTracker(
            device=CPU, dtype=FP32, n_classes=3
        )

        assert tracker.calc_metrics(prefix="train", step=0) is None
        assert tracker.metric_store == {}

    def test_invalid_logit_width_raises(
        self, logged_figures: list[str]
    ) -> None:
        tracker = MulticlassClassificationTracker(
            device=CPU, dtype=FP32, n_classes=3
        )
        _feed(
            tracker,
            "train",
            ids=_ids(8),
            logits=torch.randn(8, 2),
            y=torch.zeros(8, 1, dtype=torch.long),
        )

        with pytest.raises(ValueError, match="n_classes=3"):
            tracker.calc_metrics(prefix="train", step=0)

    def test_one_hot_targets_raise(self, logged_figures: list[str]) -> None:
        tracker = MulticlassClassificationTracker(
            device=CPU, dtype=FP32, n_classes=3
        )
        _feed(
            tracker,
            "train",
            ids=_ids(8),
            logits=torch.randn(8, 3),
            y=torch.zeros(8, 3, dtype=torch.long),
        )

        with pytest.raises(ValueError, match="one-hot"):
            tracker.calc_metrics(prefix="train", step=0)

    def test_floating_targets_raise(self, logged_figures: list[str]) -> None:
        tracker = MulticlassClassificationTracker(
            device=CPU, dtype=FP32, n_classes=3
        )
        _feed(
            tracker,
            "train",
            ids=_ids(8),
            logits=torch.randn(8, 3),
            y=torch.zeros(8, 1),
        )

        with pytest.raises(ValueError, match="floating"):
            tracker.calc_metrics(prefix="train", step=0)

    def test_out_of_range_class_index_raises(
        self, logged_figures: list[str]
    ) -> None:
        tracker = MulticlassClassificationTracker(
            device=CPU, dtype=FP32, n_classes=3
        )
        _feed(
            tracker,
            "train",
            ids=_ids(8),
            logits=torch.randn(8, 3),
            y=torch.full((8, 1), 3, dtype=torch.long),
        )

        with pytest.raises(ValueError, match="must lie in"):
            tracker.calc_metrics(prefix="train", step=0)

    def test_fewer_than_two_classes_raises(self) -> None:
        for n_classes in (0, 1):
            with pytest.raises(ValueError, match="n_classes >= 2"):
                MulticlassClassificationTracker(
                    device=CPU, dtype=FP32, n_classes=n_classes
                )

    def test_plots_cover_distributions_and_confusion(
        self, logged_figures: list[str]
    ) -> None:
        tracker = MulticlassClassificationTracker(
            device=CPU, dtype=FP32, n_classes=3
        )
        logits, y = _multiclass_fixture(seed=9)
        _feed(tracker, "val", ids=_ids(y.shape[0]), logits=logits, y=y)

        tracker.calc_metrics(prefix="val", step=2)

        assert any(
            "val-plots/targets/targets-step-2.png" == path
            for path in logged_figures
        )
        assert any(
            "val-plots/preds/preds-step-2.png" == path
            for path in logged_figures
        )
        assert any(
            "confusion-matrix-step-2.png" in path for path in logged_figures
        )
        assert any(
            "confusion-matrix-normalised-step-2.png" in path
            for path in logged_figures
        )

    def test_per_class_curves_are_capped(
        self, logged_figures: list[str]
    ) -> None:
        tracker = MulticlassClassificationTracker(
            device=CPU, dtype=FP32, n_classes=15, curve_class_cap=4
        )
        logits, y = _multiclass_fixture(batch=60, n_classes=15, seed=10)
        _feed(tracker, "val", ids=_ids(y.shape[0]), logits=logits, y=y)

        tracker.calc_metrics(prefix="val", step=0)

        roc_classes = {
            int(path.split("roc_curve-class-")[1].split("-")[0])
            for path in logged_figures
            if "roc_curve-class-" in path
        }
        pr_classes = {
            int(path.split("pr_curve-class-")[1].split("-")[0])
            for path in logged_figures
            if "pr_curve-class-" in path
        }
        assert roc_classes == set(range(4))
        assert pr_classes == set(range(4))

    def test_wide_confusion_matrix_writes_csv_artifact(
        self,
        logged_figures: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        text_paths: list[str] = []
        monkeypatch.setattr(
            mlflow,
            "log_text",
            lambda text, path: text_paths.append(path),
        )
        tracker = MulticlassClassificationTracker(
            device=CPU,
            dtype=FP32,
            n_classes=6,
            confusion_class_cap=3,
            curve_class_cap=1,
        )
        logits, y = _multiclass_fixture(batch=24, n_classes=6, seed=12)
        _feed(tracker, "val", ids=_ids(y.shape[0]), logits=logits, y=y)

        tracker.calc_metrics(prefix="val", step=3)

        assert text_paths == [
            "val-plots/confusion/confusion-matrix-step-3.csv"
        ]
        assert not any("confusion" in path for path in logged_figures)

    def test_aggregate_names_resolve_and_support_is_excluded(self) -> None:
        for prefix in ("train", "val"):
            for average in ("macro", "micro", "weighted"):
                for metric in ("precision", "recall", "F1"):
                    assert (
                        resolve_direction(f"{prefix}_{metric}:{average}")
                        == "max"
                    )
            for class_index in range(3):
                assert (
                    resolve_direction(f"{prefix}_support:class-{class_index}")
                    is None
                )
            assert resolve_direction(f"{prefix}_balanced_accuracy") == "max"
            assert resolve_direction(f"{prefix}_roc_auc:macro") == "max"
            assert resolve_direction(f"{prefix}_PR_AUC:weighted") == "max"
            assert resolve_direction(f"{prefix}_log_loss") == "min"


# --------------------------------------------------------------------------
# Text autoencoder tracker: val-only corpus ROUGE/BLEU, scalar aggregation
# --------------------------------------------------------------------------


class _FakeScore:
    def __init__(self, fmeasure: float) -> None:
        self.fmeasure = fmeasure


class _FakeRouge:
    """Fixed per-name fmeasures; string scoring is not under test."""

    def score(self, target: str, prediction: str) -> dict[str, _FakeScore]:  # noqa: ARG002
        return {
            "rouge1": _FakeScore(0.5),
            "rouge2": _FakeScore(0.4),
            "rougeL": _FakeScore(0.6),
        }


class _FakeTokenizer:
    """One whitespace-joined token string per row; decoding is not under test."""

    def batch_decode(self, ids: torch.Tensor, skip_special_tokens: bool = True):  # noqa: ARG002
        return [" ".join(f"t{int(t)}" for t in row) for row in ids]


def _text_tracker(*, corpus_metrics: bool = True) -> TextAutoencoderTracker:
    tracker = TextAutoencoderTracker(
        device=CPU, dtype=FP32, corpus_metrics=corpus_metrics
    )
    tracker.set_scorer(_FakeTokenizer(), _FakeRouge())
    return tracker


def _buffer_val_batch(tracker: TextAutoencoderTracker) -> None:
    tracker.buffer_predictions(
        prefix="val",
        preds=torch.tensor([[1, 2]]),
        targets=torch.tensor([[1, 3]]),
    )


class TestTextAutoencoderTracker:
    def test_tracker_declares_and_stores_nothing(self) -> None:
        tracker = _text_tracker()
        assert tracker.store_names == ()
        assert tracker.stores == {}

    def test_calc_metrics_without_buffer_is_a_noop(self) -> None:
        """The engine calls calc_metrics every epoch; no buffer means no work."""
        tracker = _text_tracker()
        assert tracker.calc_metrics(prefix="val", step=0) is None
        assert tracker.calc_metrics(prefix="train", step=0) is None
        assert tracker.stores == {}
        assert tracker.metric_store == {}

    def test_train_prefix_does_not_buffer(self) -> None:
        """Train text metrics are the strategy's own; they never reach the tracker."""
        tracker = _text_tracker()
        tracker.buffer_predictions(
            prefix="train",
            preds=torch.tensor([[1, 2]]),
            targets=torch.tensor([[1, 3]]),
        )

        tracker.calc_metrics(prefix="val", step=0)

        assert tracker.metric_store == {}

    def test_val_calc_metrics_logs_corpus_rouge_and_bleu(self) -> None:
        tracker = _text_tracker()
        _buffer_val_batch(tracker)

        tracker.calc_metrics(prefix="val", step=0)
        report = tracker.report(progress_bar=None, epoch=0)

        assert report["val_rouge1_f1"] == pytest.approx(0.5)
        assert report["val_rouge2_f1"] == pytest.approx(0.4)
        assert report["val_rougeL_f1"] == pytest.approx(0.6)
        assert "val_bleu" in report

    def test_val_calc_metrics_clears_buffers_without_wiping_metric_store(
        self,
    ) -> None:
        tracker = _text_tracker()
        _buffer_val_batch(tracker)

        tracker.calc_metrics(prefix="val", step=0)

        # The metric store survives so ``report`` can still aggregate it.
        assert "val_rouge1_f1" in tracker.metric_store
        # A second call finds no buffered work.
        tracker.calc_metrics(prefix="val", step=0)
        assert len(tracker.metric_store["val_rouge1_f1"]) == 1

    def test_clear_resets_buffers_and_metric_store(self) -> None:
        tracker = _text_tracker()
        _buffer_val_batch(tracker)
        tracker.calc_metrics(prefix="val", step=0)

        tracker.clear()

        assert tracker.metric_store == {}
        tracker.calc_metrics(prefix="val", step=0)
        assert tracker.metric_store == {}

    def test_calc_metrics_without_scorer_skips(self) -> None:
        tracker = TextAutoencoderTracker(device=CPU, dtype=FP32)
        _buffer_val_batch(tracker)

        tracker.calc_metrics(prefix="val", step=0)

        assert tracker.metric_store == {}

    def test_report_aggregates_logged_scalars_by_weight(self) -> None:
        tracker = _text_tracker()
        tracker.log_metric("val_perplexity", 2.0, 10)
        tracker.log_metric("val_perplexity", 4.0, 30)

        report = tracker.report(progress_bar=None, epoch=0)

        assert report["val_perplexity"] == pytest.approx(3.5)

    def test_infinite_perplexity_survives_report(self) -> None:
        """An overflowed ``exp(loss)`` is informational, not a dropped metric."""
        tracker = _text_tracker()
        tracker.log_metric("train_perplexity", float("inf"), 10)

        report = tracker.report(progress_bar=None, epoch=0)

        assert report["train_perplexity"] == float("inf")

    def test_corpus_metrics_enabled_by_default(self) -> None:
        """The constructor default is on, so flipping it must be deliberate."""
        tracker = TextAutoencoderTracker(device=CPU, dtype=FP32)

        assert tracker.corpus_metrics is True

    def test_corpus_metrics_disabled_skips_buffering(self) -> None:
        """``corpus_metrics=False`` retains nothing for epoch-end scoring."""
        tracker = _text_tracker(corpus_metrics=False)

        _buffer_val_batch(tracker)

        # Retention has no public accessor and the flag also short-circuits
        # calc_metrics, so the buffers are the only observable.
        assert tracker._token_buffer == []
        assert tracker._target_buffer == []

    def test_corpus_metrics_disabled_still_logs_cheap_scalars(self) -> None:
        """Disabling corpus metrics must not gate the tracker's scalar path."""
        tracker = _text_tracker(corpus_metrics=False)
        tracker.log_metric("val_perplexity", 2.5, 10)
        tracker.log_metric("val_token_accuracy", 0.9, 10)

        report = tracker.report(progress_bar=None, epoch=0)

        assert report["val_perplexity"] == pytest.approx(2.5)
        assert report["val_token_accuracy"] == pytest.approx(0.9)
        assert "val_rouge1_f1" not in report
        assert "val_bleu" not in report

    def test_corpus_metrics_disabled_calc_is_noop_even_with_buffer(self) -> None:
        """The calc guard holds even if a buffer is populated behind the flag."""
        tracker = _text_tracker(corpus_metrics=False)
        tracker._token_buffer.append(torch.tensor([[1, 2]]))
        tracker._target_buffer.append(torch.tensor([[1, 3]]))

        tracker.calc_metrics(prefix="val", step=0)

        assert tracker.metric_store == {}
        # The early return precedes the buffer clear, so nothing was scored.
        assert len(tracker._token_buffer) == 1
        assert len(tracker._target_buffer) == 1


# --------------------------------------------------------------------------
# Metric store gather/export boundary (bf16, fp32)
# --------------------------------------------------------------------------


class TestMetricStoreGather:
    def test_bf16_store_round_trips_to_fp32_at_the_numpy_boundary(
        self, tmp_path: Path
    ) -> None:
        """v2.4.1: numpy has no bfloat16, so the gather boundary converts.

        The conversion is only observable off the module (``.numpy()`` and the
        exported file), so drive it through the public export path.
        """
        if not hasattr(torch, "bfloat16"):
            pytest.skip("torch build lacks bfloat16")
        tracker = MetricTracker(
            device=CPU, dtype=FP32, export=True, export_loc=tmp_path
        )
        bf16_values = torch.randn(8, 2, dtype=torch.bfloat16)
        _feed(tracker, "train", logits=bf16_values, y=torch.zeros(8))

        tracker.calc_metrics(prefix="train", step=0)

        exported = np.load(tmp_path / "train_logits.npy")
        assert exported.dtype == np.float32
        assert np.allclose(exported, bf16_values.float().numpy())
        # The gather survived the numpy boundary: the entropy metric landed.
        assert "train_entropy" in tracker.metric_store

    def test_fp32_store_passes_through_unchanged(self, tmp_path: Path) -> None:
        """AD2: fp32 stores pass through without conversion."""
        tracker = MetricTracker(
            device=CPU, dtype=FP32, export=True, export_loc=tmp_path
        )
        fp32_values = torch.randn(8, 2)
        _feed(tracker, "val", logits=fp32_values, y=torch.zeros(8))

        tracker.calc_metrics(prefix="val", step=0)

        exported = np.load(tmp_path / "val_logits.npy")
        assert exported.dtype == np.float32
        assert np.array_equal(exported, fp32_values.numpy())


# --------------------------------------------------------------------------
# Empty-store warning latch (AD3, plan v2.3.1-store-latch)
# --------------------------------------------------------------------------


class _TwoStoreTracker(MetricTracker):
    store_names = ("train_ids", "val_ids")


TRACKER_LOGGER_NAME = logging.getLogger(MetricTracker.__module__).name


def _empty_store_records(caplog: pytest.LogCaptureFixture, name: str):
    return [
        record
        for record in caplog.records
        if record.name == TRACKER_LOGGER_NAME and name in record.getMessage()
    ]


class TestStoreLatch:
    """The empty-store message is WARNING once per store name, then DEBUG."""

    @pytest.fixture()
    def tracker(self) -> _TwoStoreTracker:
        return _TwoStoreTracker(device=CPU, dtype=FP32)

    def test_first_empty_gather_warns_once(
        self, tracker: _TwoStoreTracker, caplog: pytest.LogCaptureFixture
    ) -> None:
        # No public caller survives an empty gather, so the seam is used
        # directly; the NaN return is the contract callers rely on.
        with caplog.at_level(logging.DEBUG):
            out = tracker._gather_store(store_name="train_ids")
        assert out.item() != out.item()  # NaN returned, contract unchanged
        records = _empty_store_records(caplog, "train_ids")
        assert len(records) == 1
        assert records[0].levelno == logging.WARNING

    def test_second_empty_gather_logs_debug(
        self, tracker: _TwoStoreTracker, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG):
            tracker._gather_store(store_name="train_ids")
            caplog.clear()
            tracker._gather_store(store_name="train_ids")
        records = _empty_store_records(caplog, "train_ids")
        assert len(records) == 1
        assert records[0].levelno == logging.DEBUG

    def test_fed_store_does_not_warn(
        self, tracker: _TwoStoreTracker, caplog: pytest.LogCaptureFixture
    ) -> None:
        tracker.stores["train_ids"].append(torch.tensor([1.0, 2.0]))
        with caplog.at_level(logging.DEBUG):
            out = tracker._gather_store(store_name="train_ids")
        assert out.tolist() == [1.0, 2.0]
        assert _empty_store_records(caplog, "train_ids") == []

    def test_latch_survives_clear(
        self, tracker: _TwoStoreTracker, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG):
            tracker._gather_store(store_name="train_ids")
            tracker.clear()
            caplog.clear()
            tracker._gather_store(store_name="train_ids")
        records = _empty_store_records(caplog, "train_ids")
        assert len(records) == 1
        assert records[0].levelno == logging.DEBUG

    def test_instances_latch_independently(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        first = _TwoStoreTracker(device=CPU, dtype=FP32)
        with caplog.at_level(logging.DEBUG):
            first._gather_store(store_name="val_ids")
            caplog.clear()  # count only the new instance's records
            _TwoStoreTracker(device=CPU, dtype=FP32)._gather_store(
                store_name="val_ids"
            )
        records = _empty_store_records(caplog, "val_ids")
        assert len(records) == 1
        assert records[0].levelno == logging.WARNING


# --------------------------------------------------------------------------
# Param key scheme
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("leaves", "expected"),
    [
        pytest.param(
            {
                "strategy.epochs": Leaf(value=3, origin="strategy.epochs"),
                "strategy.optimizer_spec.lr": Leaf(
                    value=0.001, origin="strategy.optimizer_spec.lr"
                ),
            },
            {"epochs": "3", "lr": "0.001"},
            id="bare-keys-from-nested-origins",
        ),
        pytest.param(
            {
                "train.batch_size": Leaf(value=32, origin="train.batch_size"),
                "train.examples": Leaf(value=100, origin="train.examples"),
                "val.batch_size": Leaf(value=16, origin="val.batch_size"),
                "val.examples": Leaf(value=50, origin="val.examples"),
            },
            {
                "batch_size": "32",
                "batch_size-train": "32",
                "batch_size-val": "16",
                "examples": "100",
                "examples-train": "100",
                "examples-val": "50",
            },
            id="bare-plus-suffix-duplication",
        ),
        pytest.param(
            {
                "model.config.embedder.embed_dim": Leaf(
                    value=8, origin="model.config.embedder.embed_dim"
                ),
                "model.config.forecaster.embed_dim": Leaf(
                    value=16, origin="model.config.forecaster.embed_dim"
                ),
            },
            {
                "embed_dim": "8",
                "embed_dim-embedder": "8",
                "embed_dim-forecaster": "16",
            },
            id="tabled-differing-values-first-declaration-wins-bare-key",
        ),
        pytest.param(
            {"model.embed_dim": Leaf(value=4, origin="model.embed_dim")},
            {"embed_dim": "4"},
            id="suffix-not-in-origin-emits-bare-key-only",
        ),
        pytest.param(
            {
                "a.x": Leaf(value="1", origin="a.x"),
                "b.x": Leaf(value="1", origin="b.x"),
            },
            {"x": "1"},
            id="same-value-bare-key-duplicates-collapse",
        ),
    ],
)
def test_resolve_keys(leaves: dict[str, Leaf], expected: dict[str, str]) -> None:
    assert resolve_keys(leaves) == expected


def test_key_set_is_identical_across_runs() -> None:
    """The key set is a pure function of the leaves and the table."""

    def build() -> dict[str, str]:
        return resolve_keys(
            {
                "train.batch_size": Leaf(value=32, origin="train.batch_size"),
                "val.batch_size": Leaf(value=16, origin="val.batch_size"),
                "model.config.embedder.embed_dim": Leaf(
                    value=8, origin="model.config.embedder.embed_dim"
                ),
            }
        )

    assert build() == build()


def test_suffix_rules_table_shape() -> None:
    """The rename table is the whole contract for non-bare keys (AD10)."""
    assert set(SUFFIX_RULES) == {
        "embed_dim",
        "batch_size",
        "examples",
        "dtype",
        "name",
        "t_start",
        "t_end",
        "shuffle",
        "drop_last",
        "filter",
    }


# --------------------------------------------------------------------------
# Scalar param walker (collect_scalars)
# --------------------------------------------------------------------------


class _LiveObject:
    """Stands in for StrategyConfig's model/tracker/stream/device fields."""


@dataclass
class _Inner:
    embed_dim: int = 8


@dataclass
class _Config:
    lr: float = 0.001
    epochs: int = 3
    flag: bool = True
    name: str = "run"
    sub: _Inner = field(default_factory=_Inner)
    live: _LiveObject = field(default_factory=_LiveObject)
    missing: str | None = None


class TestCollectScalars:
    @pytest.mark.parametrize(
        ("roots", "expected"),
        [
            pytest.param(
                (("strategy", _Config()),),
                {
                    "strategy.lr": 0.001,
                    "strategy.epochs": 3,
                    "strategy.flag": True,
                    "strategy.name": "run",
                },
                id="dataclass-fields-with-path-origins",
            ),
            pytest.param(
                (("strategy", _Config()),),
                {
                    "strategy.sub.embed_dim": 8,
                    "strategy.live": "_LiveObject",
                },
                id="nested-dataclass-recurses-and-live-objects-stringify",
            ),
            pytest.param(
                (("strategy", _Config()),),
                {"strategy.missing": "None"},
                id="none-stringifies-as-none",
            ),
            pytest.param(
                (
                    (
                        "runtime",
                        {"device": torch.device("cuda:0"), "dtype": torch.bfloat16},
                    ),
                ),
                {"runtime.device": "cuda:0", "runtime.dtype": "bfloat16"},
                id="torch-device-and-dtype-shorten-to-their-values",
            ),
            pytest.param(
                (("strategy", {"milestones": (6, 12), "tags": ["a", "b"]}),),
                {
                    "strategy.milestones": "(6, 12)",
                    "strategy.tags": "['a', 'b']",
                },
                id="scalar-containers-stringify-as-repr",
            ),
            pytest.param(
                (("strategy", {"hooks": [_LiveObject()]}),),
                {"strategy.hooks": "list"},
                id="container-with-live-object-is-a-class-name",
            ),
            pytest.param(
                (
                    ("train", {"batch_size": 32, "examples": 100}),
                    ("experiment", {"experiment_name": "exp", "model_class": "Foo"}),
                ),
                {
                    "train.batch_size": 32,
                    "train.examples": 100,
                    "experiment.experiment_name": "exp",
                    "experiment.model_class": "Foo",
                },
                id="mapping-roots-are-explicit-leaves",
            ),
            pytest.param(
                (("epochs", 5),),
                {"epochs": 5},
                id="scalar-root-becomes-a-leaf",
            ),
            pytest.param(
                (
                    ("train.dataset", {"t_start": date(1950, 1, 1)}),
                    ("runtime", {"stamp": datetime(2015, 6, 1, 12, 30)}),
                ),
                {
                    "train.dataset.t_start": "1950-01-01",
                    "runtime.stamp": "2015-06-01T12:30:00",
                },
                id="dates-stringify-as-iso",
            ),
            pytest.param(
                (("train.dataset", {"weights": torch.tensor([1.0, 2.0, 3.0])}),),
                {"train.dataset.weights": "shape=(3,), dtype=torch.float32"},
                id="tensor-logs-shape-and-dtype-never-values",
            ),
        ],
    )
    def test_leaf_rendering(
        self, roots: tuple[tuple[str, object], ...], expected: dict[str, object]
    ) -> None:
        leaves = collect_scalars(*roots)
        for origin, value in expected.items():
            assert leaves[origin].value == value

    def test_unset_numerics_precision_renders_torch_default_with_version(
        self,
    ) -> None:
        # None on a numerics precision origin renders the marker instead of
        # "None", and the torch build the default resolves against rides along.
        leaves = collect_scalars(
            (
                "strategy.numerics",
                {
                    "matmul_fp32_precision": None,
                    "cudnn_fp32_precision": None,
                    "cudnn_conv_fp32_precision": None,
                    "allow_bf16_reduced_precision_reduction": None,
                    "allow_fp16_reduced_precision_reduction": None,
                    "autocast": False,
                },
            )
        )
        for name in (
            "matmul_fp32_precision",
            "cudnn_fp32_precision",
            "cudnn_conv_fp32_precision",
            "allow_bf16_reduced_precision_reduction",
            "allow_fp16_reduced_precision_reduction",
        ):
            assert leaves[f"strategy.numerics.{name}"].value == "TORCH DEFAULT"
        assert leaves["runtime.torch_version"].value == torch.__version__

    def test_no_torch_version_without_a_torch_default_marker(self) -> None:
        # A None leaf outside the numerics precision paths keeps the plain
        # rendering and does not add the torch version leaf.
        assert "runtime.torch_version" not in collect_scalars(("strategy", _Config()))

    def test_same_value_bare_key_collision_collapses(self) -> None:
        leaves = collect_scalars(("a", {"x": 1}), ("b", {"x": 1}))
        assert len(leaves) == 2

    def test_unknown_differing_value_collision_raises_key_error(self) -> None:
        with pytest.raises(KeyError, match="'a.x' and 'b.x'"):
            collect_scalars(("a", {"x": 1}), ("b", {"x": 2}))

    def test_tabled_differing_value_collision_is_allowed(self) -> None:
        # embed_dim is in SUFFIX_RULES; resolve_keys disambiguates it, so the
        # walker must not raise here.
        leaves = collect_scalars(
            ("model.config.embedder", {"embed_dim": 8}),
            ("model.config.forecaster", {"embed_dim": 16}),
        )
        assert len(leaves) == 2

    def test_train_val_rows_allow_differing_dataset_and_loader_leaves(
        self,
    ) -> None:
        # The v2.5.0 rows (name, t_start, t_end, shuffle, drop_last) must let
        # the train/val dataset-config and DataLoader roots coexist with
        # differing values instead of tripping the collision raise.
        leaves = collect_scalars(
            ("train.dataset", {"name": "train-retrieval", "t_start": "1950-01-01"}),
            ("val.dataset", {"name": "val-retrieval", "t_start": "2015-01-01"}),
            ("train.loader", {"shuffle": True, "drop_last": True}),
            ("val.loader", {"shuffle": False, "drop_last": False}),
        )
        assert len(leaves) == 8

    def test_train_val_rows_emit_suffixed_keys_from_origin_segments(self) -> None:
        leaves = collect_scalars(
            ("train.dataset", {"name": "train-retrieval", "t_end": "2015-01-01"}),
            ("val.dataset", {"name": "val-retrieval", "t_end": "2018-01-01"}),
        )
        keys = resolve_keys(leaves)
        assert keys["name-train"] == "train-retrieval"
        assert keys["name-val"] == "val-retrieval"
        assert keys["t_end-train"] == "2015-01-01"
        assert keys["t_end-val"] == "2018-01-01"
        # Bare keys keep the first origin's value (declaration order).
        assert keys["name"] == "train-retrieval"

    def test_equal_values_through_different_origins_still_dedup_silently(
        self,
    ) -> None:
        leaves = collect_scalars(
            ("train.loader", {"shuffle": True, "num_workers": 2}),
            ("val.loader", {"shuffle": True, "num_workers": 2}),
        )
        keys = resolve_keys(leaves)
        # Equal values never raise; the tabled suffix emits only for the
        # origins that contain the segment.
        assert keys["shuffle"] == "True"
        assert keys["num_workers"] == "2"

    def test_filter_expression_logs_repr(self) -> None:
        pl = pytest.importorskip("polars")
        expr = (pl.col("cited_by_count") >= 1) & (
            pl.col("field_name") == "Medicine"
        )
        leaves = collect_scalars(("train.dataset", {"filter": expr}))
        assert leaves["train.dataset.filter"].value == repr(expr)

    def test_tracking_uri_and_artifact_uri_are_never_logged(self) -> None:
        leaves = collect_scalars(
            (
                "checkpoints",
                {
                    "tracking_uri": "http://127.0.0.1:5000",
                    "artifact_uri": "mlflow://",
                    "include_optimizer": True,
                },
            )
        )
        assert "checkpoints.tracking_uri" not in leaves
        assert "checkpoints.artifact_uri" not in leaves
        assert leaves["checkpoints.include_optimizer"].value is True


class TestPydanticModels:
    def test_pydantic_model_fields_recurse(self) -> None:
        pytest.importorskip("pydantic")
        from pydantic import BaseModel

        class _Spec(BaseModel):
            lr: float = 0.01
            weight_decay: float = 0.1

        class _ModelCfg(BaseModel):
            embed_dim: int = 64
            dropout: float = 0.1
            spec: _Spec = _Spec()

        leaves = collect_scalars(("model.config", _ModelCfg()))
        assert leaves["model.config.embed_dim"].value == 64
        assert leaves["model.config.spec.lr"].value == 0.01
        assert leaves["model.config.spec.weight_decay"].value == 0.1


# --------------------------------------------------------------------------
# Guarded MLflow param logging
# --------------------------------------------------------------------------


class _FakeRun:
    def __init__(self, params: dict[str, str]):
        self.info = types.SimpleNamespace(run_id="run-1")
        self.data = types.SimpleNamespace(params=params)


@pytest.fixture()
def mlflow_stub(monkeypatch: pytest.MonkeyPatch):
    calls: dict[str, object] = {"logged": {}}
    stub = types.ModuleType("mlflow")
    stub.active_run = lambda: _FakeRun({"epochs": "3"})
    stub.get_run = lambda run_id: _FakeRun({"epochs": "3"})
    stub.log_params = lambda params: calls["logged"].update(params)
    monkeypatch.setitem(sys.modules, "mlflow", stub)
    yield stub, calls


class TestLogParamsGuarded:
    def test_logs_new_params(self, mlflow_stub) -> None:
        _, calls = mlflow_stub
        log_params_guarded({"lr": "0.001", "epochs": "3"})
        assert calls["logged"] == {"lr": "0.001"}

    def test_identical_value_is_a_no_op(self, mlflow_stub) -> None:
        _, calls = mlflow_stub
        log_params_guarded({"epochs": "3"})
        assert calls["logged"] == {}

    def test_changed_value_warns_and_keeps_original(
        self, mlflow_stub, caplog: pytest.LogCaptureFixture
    ) -> None:
        _, calls = mlflow_stub
        with caplog.at_level("WARNING"):
            log_params_guarded({"epochs": "5"})
        assert calls["logged"] == {}
        assert any("immutable" in r.message for r in caplog.records)

    def test_truncates_long_values_and_keys(self, mlflow_stub) -> None:
        _, calls = mlflow_stub
        log_params_guarded({"k" * 400: "v" * 10000})
        logged_key = next(iter(calls["logged"]))
        assert len(logged_key) == MLFLOW_MAX_PARAM_KEY_LENGTH
        assert len(calls["logged"][logged_key]) == MLFLOW_MAX_PARAM_VALUE_LENGTH

    def test_truncation_marker_is_appended_inside_the_cap(
        self, mlflow_stub
    ) -> None:
        _, calls = mlflow_stub
        log_params_guarded(
            {"filter_expr": "x" * (MLFLOW_MAX_PARAM_VALUE_LENGTH + 10)}
        )
        logged = calls["logged"]["filter_expr"]
        assert len(logged) == MLFLOW_MAX_PARAM_VALUE_LENGTH
        assert logged.endswith("[truncated]")

    def test_empty_value_is_skipped_with_warning(
        self, mlflow_stub, caplog: pytest.LogCaptureFixture
    ) -> None:
        # RunContext.compile_mode defaults to ""; some MLflow backends reject
        # empty param values, which would raise out of run start.
        _, calls = mlflow_stub
        with caplog.at_level("WARNING"):
            log_params_guarded({"compile_mode": "", "lr": "0.001"})
        assert calls["logged"] == {"lr": "0.001"}
        assert any("empty value" in r.message for r in caplog.records)

    def test_requires_active_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stub = types.ModuleType("mlflow")
        stub.active_run = lambda: None
        monkeypatch.setitem(sys.modules, "mlflow", stub)
        with pytest.raises(RuntimeError, match="active MLflow run"):
            log_params_guarded({"a": "b"})


# --------------------------------------------------------------------------
# compose_train_params: walker roots for a train run
# --------------------------------------------------------------------------


@dataclass
class _OptimizerSpec:
    lr: float = 3e-4
    weight_decay: float = 0.01


@dataclass
class _SchedulerSpec:
    interval: int = 12
    warmup_start_factor: float = 0.1
    eta_min: float = 1e-6
    milestones: tuple[int, ...] = (6,)


# Live objects mirror the real shapes: the walker stringifies them as
# type(obj).__name__, so the stub classes are built with __name__ set to the
# asserted value. device/dtype use the real torch scalars: the walker records
# str(device)/str(dtype) via the allow-list branch, the actual run values
# ("cpu", "bfloat16"), not the useless "device"/"dtype" class names.
_MODEL_LIVE = type("MODEL-LIVE", (), {})
_LOSS_LIVE = type("LOSS-LIVE", (), {})
_TRACKER_LIVE = type("TRACKER-LIVE", (), {})
_STREAM_LIVE = type("STREAM-LIVE", (), {})


@dataclass
class _StrategyConfig:
    model: object = field(default_factory=_MODEL_LIVE)
    loss_fn: object = field(default_factory=_LOSS_LIVE)
    tracker: object = field(default_factory=_TRACKER_LIVE)
    stream: object = field(default_factory=_STREAM_LIVE)
    device: object = torch.device("cpu")
    optimizer_spec: _OptimizerSpec = field(default_factory=_OptimizerSpec)
    scheduler_spec: _SchedulerSpec = field(default_factory=_SchedulerSpec)
    examples_per_epoch: int = 14853
    accumulation_examples: int = 2
    numerics: NumericsConfig = field(default_factory=NumericsConfig)


@dataclass
class _EmbedderCfg:
    embed_dim: int = 64


@dataclass
class _ForecasterCfg:
    embed_dim: int = 32


@dataclass
class _ModelCfg:
    embedder: _EmbedderCfg = field(default_factory=_EmbedderCfg)
    forecaster: _ForecasterCfg = field(default_factory=_ForecasterCfg)


class _ModelWithConfig:
    """Mimics the 20 families that store a config instance on self."""

    def __init__(self, config=None):
        self.config = _ModelCfg() if config is None else config


class _GraphRecurrentLike:
    """Mimics graph_recurrent: config is a class attribute, not an instance."""

    config = _ModelCfg


@dataclass
class _RunContext:
    device: object = torch.device("cpu")
    dtype: object = torch.bfloat16
    compile_mode: str = ""
    fullgraph: bool = False


class _Dataset:
    def __init__(self, config: object) -> None:
        self.config = config

    def __len__(self) -> int:
        return 42


@dataclass
class _DatasetConfig:
    name: str
    t_start: str
    t_end: str
    max_len: int = 256


def _make_loader(batch_size: int, *, shuffle: bool) -> SimpleNamespace:
    config = _DatasetConfig(
        name="train-retrieval" if shuffle else "val-retrieval",
        t_start="1950-01-01" if shuffle else "2015-01-01",
        t_end="2015-01-01" if shuffle else "2018-01-01",
    )
    dataset = _Dataset(config)
    sampler = (
        torch.utils.data.RandomSampler(dataset)
        if shuffle
        else torch.utils.data.SequentialSampler(dataset)
    )
    return SimpleNamespace(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=2,
        drop_last=shuffle,
        prefetch_factor=4,
        pin_memory=True,
        sampler=sampler,
    )


def _make_exp(model: object, examples: int = 42) -> SimpleNamespace:
    return SimpleNamespace(
        experiment_name="graph_embed_class",
        seed=None,
        epochs=12,  # matches schedule length; the scheduler spec holds interval
        model=model,
        train_loader=_make_loader(8, shuffle=True),
        val_loader=_make_loader(16, shuffle=False),
        tracker=SimpleNamespace(
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            export=False,
            export_loc=None,
        ),
        checkpoints=SimpleNamespace(
            experiment_name="graph_embed_class",
            include_optimizer=True,
            include_scheduler=True,
        ),
        strategy=SimpleNamespace(config=_StrategyConfig()),
        eval_interval=2,
        checkpoint_interval=5,
    )


def _param_keys(exp: SimpleNamespace, runtime: object | None = None) -> set[str]:
    roots = compose_train_params(exp, runtime or _RunContext())
    return set(resolve_keys(collect_scalars(*roots)))


class TestComposeTrainParams:
    def test_legacy_four_keys_fold_into_new_scheme(self) -> None:
        # The full emitted key set: bare leaf keys plus the SUFFIX_RULES
        # disambiguation, identical across runs. Live objects appear as their
        # class names; the milestones tuple records its repr.
        keys = _param_keys(_make_exp(_ModelWithConfig()))
        assert keys == {
            # experiment root: one class-name leaf per instantiated component
            "experiment_name",
            "model_class",
            "strategy_class",
            "tracker_class",
            "checkpoints_class",
            # experiment scalars: seed plus the declared cadence scalars
            "seed",
            "eval_interval",
            "checkpoint_interval",
            # train/val roots, folded per AD7
            "examples",
            "batch_size",
            "examples-train",
            "examples-val",
            "batch_size-train",
            "batch_size-val",
            # train/val dataset-config roots (AD8)
            "name",
            "name-train",
            "name-val",
            "t_start",
            "t_start-train",
            "t_start-val",
            "t_end",
            "t_end-train",
            "t_end-val",
            "max_len",
            # train/val DataLoader mapping roots (AD8)
            "num_workers",
            "prefetch_factor",
            "pin_memory",
            "shuffle",
            "shuffle-train",
            "shuffle-val",
            "drop_last",
            "drop_last-train",
            "drop_last-val",
            # runtime root
            "device",
            "dtype",
            # dtype is ambiguous across runtime/tracker/numerics, so it is tabled
            "dtype-runtime",
            "dtype-tracker",
            "dtype-numerics",
            "compile_mode",
            "fullgraph",
            # unset numerics precision fields pull in the torch build they mean
            "torch_version",
            # tracker component root: class name plus scalars
            "class",
            "export",
            "export_loc",
            # checkpoint processor component root: run-wiring scalars only;
            # tracking_uri and artifact_uri are never logged (AD9)
            "include_optimizer",
            "include_scheduler",
            # strategy root: live objects as class names, spec dataclasses flat
            "model",
            "loss_fn",
            "tracker",
            "stream",
            "lr",
            "weight_decay",
            "epochs",
            "interval",
            "warmup_start_factor",
            "eta_min",
            "milestones",
            "examples_per_epoch",
            "accumulation_examples",
            "matmul_fp32_precision",
            "cudnn_fp32_precision",
            "cudnn_conv_fp32_precision",
            "allow_bf16_reduced_precision_reduction",
            "allow_fp16_reduced_precision_reduction",
            "autocast",
            "autocast_dtype",
            # model root
            "embed_dim",
            "embed_dim-embedder",
            "embed_dim-forecaster",
        }
        # tracking_uri and artifact_uri are machine-level, never params (AD9)
        assert "tracking_uri" not in keys
        assert "artifact_uri" not in keys
        # The legacy dotted keys are gone; AD7 folds them into bare model_class
        # and suffixed examples.
        assert "model.class" not in keys

    def test_composite_checkpoints_do_not_collide_on_experiment_name(self) -> None:
        # A composite has no single experiment_name (and an S3-only stack has
        # no MLflow child), so the checkpoint root must not log a second None
        # value under the bare experiment_name key.
        from neurogen.training.checkpointing import CompositeArtifactProcessor

        exp = _make_exp(_ModelWithConfig())
        exp.checkpoints = CompositeArtifactProcessor(processors=())

        resolved = resolve_keys(
            collect_scalars(*compose_train_params(exp, _RunContext()))
        )

        assert resolved["experiment_name"] == "graph_embed_class"
        assert resolved["checkpoints_class"] == "CompositeArtifactProcessor"
        assert "include_optimizer" not in resolved
        assert "include_scheduler" not in resolved

    def test_param_count_root_emits_captured_counts(self) -> None:
        # Counts captured at experiment build ride the param_count root as bare
        # leaves; the experiment owns resolution (e.g. embedder_attr).
        exp = _make_exp(_ModelWithConfig())
        exp.param_counts = {
            "n_params": 100,
            "n_params_trainable": 90,
            "n_params_no_embedder": 70,
            "n_params_trainable_no_embedder": 60,
        }

        resolved = resolve_keys(
            collect_scalars(*compose_train_params(exp, _RunContext()))
        )

        assert resolved["n_params"] == "100"
        assert resolved["n_params_trainable"] == "90"
        assert resolved["n_params_no_embedder"] == "70"
        assert resolved["n_params_trainable_no_embedder"] == "60"

    def test_suffix_disambiguation_values_match_origins(self) -> None:
        roots = compose_train_params(_make_exp(_ModelWithConfig()), _RunContext())
        resolved = resolve_keys(collect_scalars(*roots))
        assert resolved["embed_dim-embedder"] == "64"
        assert resolved["embed_dim-forecaster"] == "32"
        assert resolved["batch_size-train"] == "8"
        assert resolved["batch_size-val"] == "16"
        assert resolved["examples-train"] == "42"
        assert resolved["examples-val"] == "42"
        # bare keys carry the first origin's value (train wins)
        assert resolved["batch_size"] == "8"
        assert resolved["examples"] == "42"
        assert resolved["embed_dim"] == "64"

    def test_strategy_and_runtime_roots_emit_resolved_scalars(self) -> None:
        runtime = _RunContext(compile_mode="max-autotune")
        resolved = resolve_keys(
            collect_scalars(
                *compose_train_params(_make_exp(_ModelWithConfig()), runtime)
            )
        )
        assert resolved["lr"] == "0.0003"
        assert resolved["weight_decay"] == "0.01"
        assert resolved["examples_per_epoch"] == "14853"
        assert resolved["accumulation_examples"] == "2"
        # Unset precision fields render as TORCH DEFAULT, and the torch build
        # they resolve against is logged alongside them.
        for name in (
            "matmul_fp32_precision",
            "cudnn_fp32_precision",
            "cudnn_conv_fp32_precision",
            "allow_bf16_reduced_precision_reduction",
            "allow_fp16_reduced_precision_reduction",
        ):
            assert resolved[name] == "TORCH DEFAULT"
        assert resolved["autocast"] == "False"
        assert resolved["autocast_dtype"] == "bf16"
        assert resolved["torch_version"] == torch.__version__
        assert resolved["epochs"] == "12"  # experiment root field
        assert resolved["interval"] == "12"  # scheduler spec field
        assert resolved["compile_mode"] == "max-autotune"
        assert resolved["milestones"] == "(6,)"  # container of scalars, repr form
        # torch runtime scalars record their resolved value via the allow-list
        # branch: dtype shortens to its bare name, device passes through. The
        # tabled dtype leaves disambiguate runtime vs tracker origins.
        assert resolved["device"] == "cpu"
        assert resolved["dtype"] == "bfloat16"
        assert resolved["dtype-runtime"] == "bfloat16"
        assert resolved["dtype-tracker"] == "bfloat16"
        assert resolved["dtype-numerics"] == "bf16"
        # Live objects stringified as class names, surviving without raising.
        assert resolved["model"] == "MODEL-LIVE"

    @pytest.mark.parametrize(
        "model",
        [
            pytest.param(_GraphRecurrentLike(), id="class-attribute-config"),
            pytest.param(type("Bare", (), {})(), id="no-config-attribute"),
        ],
    )
    def test_model_root_only_for_config_instances(self, model: object) -> None:
        # graph_recurrent stores config as a class attribute and a bare model
        # has none; both ride model_class only (AD8, no special case).
        keys = _param_keys(_make_exp(model))
        assert "model_class" in keys
        assert not any(key.startswith("embed_dim") for key in keys)

    @pytest.mark.parametrize(
        "model",
        [
            pytest.param(SimpleNamespace(config=None), id="none"),
            pytest.param(_ModelWithConfig(_ModelCfg), id="the-class-not-an-instance"),
            pytest.param(_ModelWithConfig("not a config"), id="not-a-config-object"),
        ],
    )
    def test_non_instance_config_is_not_a_model_root(self, model: object) -> None:
        # ``compose_train_params`` admits a model root only for a dataclass or
        # pydantic *instance*; a class, None or a plain string contributes only
        # model_class.
        keys = _param_keys(_make_exp(model))
        assert "model_class" in keys
        assert "embed_dim" not in keys

    def test_experiment_module_constants_harvested_as_one_root(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The experiment module's UPPERCASE constants land as one harvested
        # mapping root (AD8); callables and modules are excluded.
        module = types.ModuleType("fake_experiment_module")
        module.experiment_name = "graph_embed_class"
        module._THETA = 0.75
        module._STORE_T_START = date(1950, 1, 1)
        module._build_helper = lambda: None  # callables never harvest
        monkeypatch.setitem(sys.modules, "fake_experiment_module", module)

        resolved = resolve_keys(
            collect_scalars(
                *compose_train_params(_make_exp(_ModelWithConfig()), _RunContext())
            )
        )

        assert resolved["_THETA"] == "0.75"
        assert resolved["_STORE_T_START"] == "1950-01-01"
        assert "_build_helper" not in resolved


# --------------------------------------------------------------------------
# Best-metric direction map, per-epoch update, resume seeding
# --------------------------------------------------------------------------

# Names each tracker subclass's calc_metrics can emit, as
# (name, expected direction or None for explicit/implicit exclusion).
# Sourced from the tracker implementations above; ``{p}`` is the train/val
# prefix. A name resolving to the wrong direction (or being tracked when it
# should be excluded) is misclassified best-tracking state.
TRACKER_EMITTED_NAMES: dict[str, list[tuple[str, str | None]]] = {
    "MetricTracker (base)": [
        ("train_entropy", "min"),
        ("val_entropy", "min"),
    ],
    "MulticlassClassificationTracker": [
        ("val_accuracy", "max"),
        ("val_balanced_accuracy", "max"),
        ("val_top2_accuracy", "max"),
        ("val_precision:macro", "max"),
        ("val_precision:micro", "max"),
        ("val_precision:weighted", "max"),
        ("val_recall:macro", "max"),
        ("val_recall:micro", "max"),
        ("val_recall:weighted", "max"),
        ("val_F1:macro", "max"),
        ("val_F1:micro", "max"),
        ("val_F1:weighted", "max"),
        ("val_precision:class-0", "max"),
        ("val_recall:class-0", "max"),
        ("val_F1:class-0", "max"),
        ("val_support:class-0", None),  # count, not a score
        ("val_roc_auc:macro", "max"),
        ("val_roc_auc:weighted", "max"),
        ("val_roc_auc:class-0", "max"),
        ("val_PR_AUC:macro", "max"),
        ("val_PR_AUC:weighted", "max"),
        ("val_PR_AUC:class-0", "max"),
        ("val_log_loss", "min"),
    ],
    "RegressionTracker": [
        ("train_MAE", "min"),
        ("train_WAPE", "min"),
    ],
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


class TestBestMetricsDirection:
    @pytest.mark.parametrize(
        "tracker_name", sorted(TRACKER_EMITTED_NAMES), ids=str
    )
    def test_every_emitted_metric_resolves_or_is_excluded(
        self, tracker_name: str
    ) -> None:
        """F1 check: no emitted name is misclassified; nothing is guessed."""
        for name, expected in TRACKER_EMITTED_NAMES[tracker_name]:
            assert resolve_direction(name) == expected, name

    def test_config_override_wins_over_defaults(self) -> None:
        assert resolve_direction("val_MAE", {"val_MAE": "max"}) == "max"
        assert resolve_direction("val_custom", {"val_custom": "min"}) == "min"
        # override only touches exact names it declares
        assert resolve_direction("train_MAE", {"val_MAE": "max"}) == "min"


class TestUpdateBest:
    def test_tracks_min_and_max(self) -> None:
        state: dict[str, tuple[float, int]] = {}
        changed = update_best(
            state, {"train_loss": 2.0, "val_accuracy": 0.6}, epoch=0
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
            {"train_loss": 1.5, "val_accuracy": 0.9},  # only acc improves
            epoch=2,
        )
        assert changed == {"val_accuracy"}
        assert state == {"train_loss": (1.0, 1), "val_accuracy": (0.9, 2)}

    def test_excludes_unresolvable_and_nan(self) -> None:
        state: dict[str, tuple[float, int]] = {}
        changed = update_best(
            state, {"val_sigma": 0.3, "val_MAE": float("nan")}, epoch=0
        )
        assert changed == set()
        assert state == {}


class _FakeMetricPoint:
    def __init__(self, value: float, step: int):
        self.value = value
        self.step = step


class _FakeMlflowClient:
    def __init__(self, metrics: dict[str, float], history: dict[str, list]):
        self._metrics = metrics
        self._history = history

    def get_run(self, run_id: str):
        return SimpleNamespace(data=SimpleNamespace(metrics=self._metrics))

    def get_metric_history(self, run_id: str, key: str):
        return self._history.get(key, [])


class TestSeedBestFromHistory:
    def test_prefers_prior_top_series_and_compounds(self) -> None:
        """A resumed run picks up the prior run's best (value, epoch) as-is."""
        client = _FakeMlflowClient(
            metrics={"top-val_MAE": 0.4, "top-val_MAE-step": 3.0, "lr": 0.001},
            history={"top-val_MAE-step": [_FakeMetricPoint(3.0, 3)]},
        )

        state = seed_best_from_history(client, "prior")

        assert state == {"val_MAE": (0.4, 3)}

    def test_falls_back_to_raw_history_for_pre_v26b_runs(self) -> None:
        client = _FakeMlflowClient(
            metrics={"val_MAE": 0.5, "lr": 0.001},
            history={
                "val_MAE": [
                    _FakeMetricPoint(0.8, 0),
                    _FakeMetricPoint(0.6, 1),
                    _FakeMetricPoint(0.7, 2),
                ]
            },
        )

        state = seed_best_from_history(client, "prior")

        assert state == {"val_MAE": (0.6, 1)}

    def test_excludes_batch_and_unresolvable_metrics(self) -> None:
        client = _FakeMlflowClient(
            metrics={"train_loss-batch": 0.1, "val_sigma": 0.2, "lr-0": 0.1},
            history={"train_loss-batch": [_FakeMetricPoint(0.1, 0)]},
        )

        assert seed_best_from_history(client, "prior") == {}


# --------------------------------------------------------------------------
# Engine: incremental top.* run tags (AD1/AD2/AD4)
# --------------------------------------------------------------------------


@dataclass
class _FakeTracker:
    reports: dict[int, dict[str, float]]
    call_log: list = field(default_factory=list)

    def calc_metrics(self, prefix: str, step: int) -> None:
        self.call_log.append(("calc", prefix, step))

    def report(self, progress_bar: Any, epoch: int) -> dict[str, float]:
        return self.reports[epoch]

    def clear(self) -> None:
        self.call_log.append(("clear",))


class _FakeLoader:
    def __init__(self, n: int):
        self.dataset = list(range(n))
        self.sampler = None

    def __iter__(self):
        return iter([])


def _make_experiment(
    reports: dict[int, dict[str, float]], *, epochs: int = 3
) -> SimpleNamespace:
    loader = _FakeLoader(8)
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
        tracker=_FakeTracker(reports),
        checkpoints=None,
    )


@pytest.fixture()
def engine_mlflow(monkeypatch: pytest.MonkeyPatch):
    """Stub the engine's metric/tag writers and collect what it emits."""
    logged: list[tuple[dict[str, float], int]] = []
    tags: list[tuple[str, Any]] = []
    monkeypatch.setattr(engine_module, "log_lrs", lambda *a, **k: None)
    monkeypatch.setattr(
        engine_module.mlflow,
        "log_metrics",
        lambda metrics, step, synchronous=True: logged.append(
            (dict(metrics), step)
        ),
    )
    monkeypatch.setattr(
        engine_module.mlflow, "set_tag", lambda k, v: tags.append((k, v))
    )
    return logged, tags


class TestBestMetricTags:
    def test_engine_writes_best_tags_incrementally(self, engine_mlflow) -> None:
        logged, tag_writes = engine_mlflow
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

    def test_engine_initial_best_writes_carried_tags(self, engine_mlflow) -> None:
        """AD4: a carried best that never improves is flushed as tags at end."""
        logged, tag_writes = engine_mlflow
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
        assert dict(tag_writes) == {"top.val_MAE": 0.6, "top.val_MAE-epoch": 2}


# --------------------------------------------------------------------------
# Exception handlers in the tracking package log tracebacks with context
# --------------------------------------------------------------------------

TRACKING_PACKAGE = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "neurogen"
    / "training"
    / "tracking"
)


class TestExceptionLogging:
    def test_raising_metric_logs_exception_with_traceback(
        self,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
        logged_figures: list[str],
    ) -> None:
        """The MAE handler must log via logger.exception with live exc_info.

        Poisoning cannot go through process_values: its NaN rejection empties
        the store, so calc_metrics would die on the empty-store fallback before
        reaching the MAE try block. Raise inside the metric instead, which is
        what the handler exists to report.
        """
        import neurogen.training.tracking.regression_tracker as regression_module

        tracker = RegregressionTracker(device=CPU, dtype=FP32)
        _feed(
            tracker,
            "train",
            ids=_ids(16),
            preds=torch.rand(16, 1),
            y=torch.rand(16, 1),
        )

        def _raise(*args: object, **kwargs: object) -> object:
            raise RuntimeError("poisoned metric")

        monkeypatch.setattr(regression_module, "mean_absolute_error", _raise)

        with caplog.at_level(
            "ERROR", logger="neurogen.training.tracking.regression_tracker"
        ):
            tracker.calc_metrics(prefix="train", step=0)

        messages = [record.getMessage() for record in caplog.records]
        assert any(
            "MAE metric computation failed in calc_metrics" in message
            for message in messages
        ), f"expected contextual exception message, got: {messages}"
        assert any(record.exc_info is not None for record in caplog.records), (
            "logger.exception must attach exc_info; the bare-error behaviour "
            "(message only, no traceback) has regressed"
        )

    def test_no_bare_logger_error_calls_remain(self) -> None:
        """AST scan: every logger.error call must take a non-bare argument.

        A bare handler is one whose sole argument is a bare name (``e``, a
        prebuilt message variable) or ``str(...)``; those lose the traceback.
        Contextual f-strings and literal messages are fine.
        """
        offenders: list[str] = []
        for path in sorted(TRACKING_PACKAGE.glob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if not (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "error"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "logger"
                ):
                    continue
                arg = node.args[0] if node.args else None
                if arg is None:
                    offenders.append(
                        f"{path.name}:{node.lineno} logger.error() with no argument"
                    )
                elif isinstance(arg, ast.Name):
                    offenders.append(
                        f"{path.name}:{node.lineno} logger.error({arg.id})"
                    )
                elif (
                    isinstance(arg, ast.Call)
                    and isinstance(arg.func, ast.Name)
                    and arg.func.id == "str"
                ):
                    offenders.append(
                        f"{path.name}:{node.lineno} logger.error(str(...))"
                    )
        assert offenders == [], "bare logger.error handlers remain:\n" + "\n".join(
            offenders
        )


# --------------------------------------------------------------------------
# Background text-metrics worker
# --------------------------------------------------------------------------


class _RecordingTracker:
    def __init__(self) -> None:
        self.metrics: dict[str, tuple[float, int]] = {}

    def log_metric(self, name: str, value: float, weight: int) -> None:
        self.metrics[name] = (value, weight)


class _RecordingTokenizer:
    """Counts decode calls and returns a deterministic per-row string."""

    def __init__(self) -> None:
        self.calls = 0

    def batch_decode(self, ids: torch.Tensor, skip_special_tokens: bool = True):
        self.calls += 1
        return [",".join(str(int(t)) for t in row) for row in ids]


class _RougeScore:
    def __init__(self, fmeasure: float) -> None:
        self.fmeasure = fmeasure


class _StubRouge:
    def score(self, ref: str, pred: str):
        return {
            "rouge1": _RougeScore(0.5),
            "rouge2": _RougeScore(0.4),
            "rougeL": _RougeScore(0.6),
        }


def _job(
    *,
    prefix: str = "train",
    loss_item: float = 0.5,
    event: Any = None,
) -> TextMetricsJob:
    # 2 examples x 3 positions; 4 real tokens, 2 padding.
    y = torch.tensor([[0, 1, 2], [3, 0, 1]])
    mask = torch.tensor([[True, True, False], [True, False, True]])
    return TextMetricsJob(
        prefix=prefix,
        loss_item=loss_item,
        preds=y.clone(),
        y=y,
        mask=mask,
        batch_size=2,
        event=event,
    )


class TestComputeTextMetrics:
    def test_matches_inline_values(self) -> None:
        tracker = _RecordingTracker()
        job = _job()

        compute_text_metrics(
            job.prefix,
            job.loss_item,
            job.preds,
            job.y,
            job.mask,
            job.batch_size,
            _RecordingTokenizer(),
            _StubRouge(),
            tracker,
        )

        perplexity, weight = tracker.metrics["train_perplexity"]
        assert perplexity == pytest.approx(math.exp(0.5))
        assert weight == 4

        accuracy, acc_weight = tracker.metrics["train_token_accuracy"]
        assert accuracy == pytest.approx(1.0)
        assert acc_weight == 4

        assert tracker.metrics["train_rouge1_f1"] == (pytest.approx(0.5), 2)
        assert tracker.metrics["train_rouge2_f1"] == (pytest.approx(0.4), 2)
        assert tracker.metrics["train_rougeL_f1"] == (pytest.approx(0.6), 2)
        assert tracker.metrics["train_bleu"][1] == 2

    def test_skips_pad_only_batch(self) -> None:
        tracker = _RecordingTracker()

        compute_text_metrics(
            "val",
            0.5,
            torch.zeros(2, 3, dtype=torch.long),
            torch.zeros(2, 3, dtype=torch.long),
            torch.zeros(2, 3, dtype=torch.bool),
            2,
            _RecordingTokenizer(),
            _StubRouge(),
            tracker,
        )

        assert tracker.metrics == {}


class TestTextMetricsWorker:
    def test_flushes_and_logs_each_job(self) -> None:
        tracker = _RecordingTracker()
        worker = TextMetricsWorker(
            tokenizer=_RecordingTokenizer(),
            rouge=_StubRouge(),
            tracker=tracker,
        )
        try:
            worker.submit(_job(prefix="train"))
            worker.submit(_job(prefix="val", loss_item=0.25))
            worker.flush()
        finally:
            worker.close()

        assert tracker.metrics["train_perplexity"] == (
            pytest.approx(math.exp(0.5)),
            4,
        )
        assert tracker.metrics["val_perplexity"] == (
            pytest.approx(math.exp(0.25)),
            4,
        )

    def test_chunk_batches_decode(self) -> None:
        tracker = _RecordingTracker()
        tokenizer = _RecordingTokenizer()
        worker = TextMetricsWorker(
            tokenizer=tokenizer,
            rouge=_StubRouge(),
            tracker=tracker,
            chunk_size=8,
        )
        try:
            # drain one chunk deterministically rather than racing the thread
            worker._compute_chunk([_job(prefix="train"), _job(prefix="val")])
        finally:
            worker.close()

        # one decode for the concatenated preds, one for the targets
        assert tokenizer.calls == 2
        assert "train_perplexity" in tracker.metrics
        assert "val_perplexity" in tracker.metrics

    def test_ragged_lengths_fall_back_per_job(self) -> None:
        tracker = _RecordingTracker()
        tokenizer = _RecordingTokenizer()
        worker = TextMetricsWorker(
            tokenizer=tokenizer,
            rouge=_StubRouge(),
            tracker=tracker,
            chunk_size=8,
        )
        short = TextMetricsJob(
            prefix="short",
            loss_item=0.5,
            preds=torch.tensor([[0, 1]]),
            y=torch.tensor([[0, 1]]),
            mask=torch.tensor([[True, True]]),
            batch_size=1,
        )
        try:
            worker._compute_chunk([short, _job(prefix="train")])
        finally:
            worker.close()

        # two jobs of different T cannot share one decode: 2 jobs x 2 decodes
        assert tokenizer.calls == 4
        assert "short_perplexity" in tracker.metrics
        assert "train_perplexity" in tracker.metrics

    def test_submit_after_close_raises(self) -> None:
        worker = TextMetricsWorker(
            tokenizer=_RecordingTokenizer(),
            rouge=_StubRouge(),
            tracker=_RecordingTracker(),
        )
        worker.close()

        with pytest.raises(RuntimeError, match="closed"):
            worker.submit(_job())

    def test_flush_reraises_job_error(self) -> None:
        """A scoring error must surface on the producer thread, not hang."""

        class _BoomTracker(_RecordingTracker):
            def log_metric(self, name: str, value: float, weight: int) -> None:
                raise ValueError("boom")

        worker = TextMetricsWorker(
            tokenizer=_RecordingTokenizer(),
            rouge=_StubRouge(),
            tracker=_BoomTracker(),
        )
        try:
            worker.submit(_job())
            with pytest.raises(ValueError, match="boom"):
                worker.flush()
            # The thread must survive, so a later flush is still usable.
            worker.flush()
        finally:
            worker.close()

    def test_submit_blocks_when_queue_full(self) -> None:
        tracker = _RecordingTracker()
        gate = threading.Event()
        started = threading.Event()

        class _GatedEvent:
            def synchronize(self) -> None:
                started.set()
                gate.wait(5)

        worker = TextMetricsWorker(
            tokenizer=_RecordingTokenizer(),
            rouge=_StubRouge(),
            tracker=tracker,
            cap=1,
            chunk_size=1,
        )
        try:
            worker.submit(_job(event=_GatedEvent()))
            assert started.wait(5), "worker did not pick up the first job"
            worker.submit(_job())  # fills the size-1 queue

            done = threading.Event()

            def produce() -> None:
                worker.submit(_job())
                done.set()

            thread = threading.Thread(target=produce, daemon=True)
            thread.start()
            assert not done.wait(0.2), "submit did not block on a full queue"

            gate.set()
            assert done.wait(5)
            worker.flush()
        finally:
            gate.set()
            worker.close()
