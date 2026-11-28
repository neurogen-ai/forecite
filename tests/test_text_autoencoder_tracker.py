"""Text autoencoder tracker: val-only corpus ROUGE/BLEU, scalar aggregation.

Storing ``(B, T, V)`` logits for text sequences is too memory intensive, so
``TextAutoencoderTracker`` never stores logits. Cheap per-batch scalars arrive
via ``log_metric``. Validation predictions are buffered and reduced to corpus
ROUGE/BLEU by ``calc_metrics``; ``report`` still aggregates the scalars by
weight. Train predictions are never buffered or scored.
"""

import pytest
import torch

import neurogen.training.strategies.base  # noqa: F401 — breaks circular import
from neurogen.training.tracking import TextAutoencoderTracker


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


def _make_tracker() -> TextAutoencoderTracker:
    tracker = TextAutoencoderTracker(
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    tracker.set_scorer(_FakeTokenizer(), _FakeRouge())
    return tracker


def _buffer_val_batch(tracker: TextAutoencoderTracker) -> None:
    tracker.buffer_predictions(
        prefix="val",
        preds=torch.tensor([[1, 2]]),
        targets=torch.tensor([[1, 3]]),
    )


def test_tracker_declares_and_stores_nothing() -> None:
    tracker = _make_tracker()
    assert tracker.store_names == ()
    assert tracker.stores == {}


def test_calc_metrics_without_buffer_is_a_noop() -> None:
    """The engine calls calc_metrics at every epoch boundary; no buffer, no work."""
    tracker = _make_tracker()
    assert tracker.calc_metrics(prefix="val", step=0) is None
    assert tracker.calc_metrics(prefix="train", step=0) is None
    # No store was lazily created and no scalar metric was invented.
    assert tracker.stores == {}
    assert tracker.metric_store == {}


def test_train_prefix_does_not_buffer() -> None:
    """Train text metrics are the strategy's own and never reach the tracker."""
    tracker = _make_tracker()
    tracker.buffer_predictions(
        prefix="train",
        preds=torch.tensor([[1, 2]]),
        targets=torch.tensor([[1, 3]]),
    )

    tracker.calc_metrics(prefix="val", step=0)

    assert tracker.metric_store == {}


def test_val_calc_metrics_logs_corpus_rouge_and_bleu() -> None:
    tracker = _make_tracker()
    _buffer_val_batch(tracker)

    tracker.calc_metrics(prefix="val", step=0)
    report = tracker.report(progress_bar=None, epoch=0)

    assert report["val_rouge1_f1"] == pytest.approx(0.5)
    assert report["val_rouge2_f1"] == pytest.approx(0.4)
    assert report["val_rougeL_f1"] == pytest.approx(0.6)
    assert "val_bleu" in report


def test_val_calc_metrics_clears_buffers_without_wiping_metric_store() -> None:
    tracker = _make_tracker()
    _buffer_val_batch(tracker)

    tracker.calc_metrics(prefix="val", step=0)

    # The metric store survives so ``report`` can still aggregate it.
    assert "val_rouge1_f1" in tracker.metric_store
    # A second call finds no buffered work.
    tracker.calc_metrics(prefix="val", step=0)
    assert len(tracker.metric_store["val_rouge1_f1"]) == 1


def test_clear_resets_buffers_and_metric_store() -> None:
    tracker = _make_tracker()
    _buffer_val_batch(tracker)
    tracker.calc_metrics(prefix="val", step=0)

    tracker.clear()

    assert tracker.metric_store == {}
    tracker.calc_metrics(prefix="val", step=0)
    assert tracker.metric_store == {}


def test_calc_metrics_without_scorer_skips() -> None:
    tracker = TextAutoencoderTracker(
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    _buffer_val_batch(tracker)

    tracker.calc_metrics(prefix="val", step=0)

    assert tracker.metric_store == {}


def test_report_aggregates_logged_scalars_by_weight() -> None:
    tracker = _make_tracker()
    tracker.log_metric("val_perplexity", 2.0, 10)
    tracker.log_metric("val_perplexity", 4.0, 30)

    report = tracker.report(progress_bar=None, epoch=0)

    assert report["val_perplexity"] == pytest.approx(3.5)


def test_infinite_perplexity_survives_report() -> None:
    """An overflowed ``exp(loss)`` is informational, not a dropped metric."""
    tracker = _make_tracker()
    tracker.log_metric("train_perplexity", float("inf"), 10)

    report = tracker.report(progress_bar=None, epoch=0)

    assert report["train_perplexity"] == float("inf")


def _make_tracker_without_corpus_metrics() -> TextAutoencoderTracker:
    tracker = TextAutoencoderTracker(
        device=torch.device("cpu"),
        dtype=torch.float32,
        corpus_metrics=False,
    )
    tracker.set_scorer(_FakeTokenizer(), _FakeRouge())
    return tracker


def test_corpus_metrics_enabled_by_default() -> None:
    """The constructor default is on, so flipping it must be deliberate."""
    tracker = TextAutoencoderTracker(
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert tracker.corpus_metrics is True


def test_corpus_metrics_disabled_skips_buffering() -> None:
    """``corpus_metrics=False`` retains nothing for epoch-end scoring."""
    tracker = _make_tracker_without_corpus_metrics()

    _buffer_val_batch(tracker)

    assert tracker._token_buffer == []
    assert tracker._target_buffer == []


def test_corpus_metrics_disabled_still_logs_cheap_scalars() -> None:
    """Disabling corpus metrics must not gate the tracker's scalar path."""
    tracker = _make_tracker_without_corpus_metrics()
    tracker.log_metric("val_perplexity", 2.5, 10)
    tracker.log_metric("val_token_accuracy", 0.9, 10)

    report = tracker.report(progress_bar=None, epoch=0)

    assert report["val_perplexity"] == pytest.approx(2.5)
    assert report["val_token_accuracy"] == pytest.approx(0.9)
    assert "val_rouge1_f1" not in report
    assert "val_bleu" not in report


def test_corpus_metrics_disabled_calc_is_noop_even_with_buffer() -> None:
    """The calc guard holds even if a buffer is populated behind the flag."""
    tracker = _make_tracker_without_corpus_metrics()
    tracker._token_buffer.append(torch.tensor([[1, 2]]))
    tracker._target_buffer.append(torch.tensor([[1, 3]]))

    tracker.calc_metrics(prefix="val", step=0)

    assert tracker.metric_store == {}
    # The early return precedes the buffer clear, so nothing was scored.
    assert len(tracker._token_buffer) == 1
    assert len(tracker._target_buffer) == 1
