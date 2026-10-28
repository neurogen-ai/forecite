"""Text autoencoder tracker: no-op ``calc_metrics``, scalar-only aggregation.

Storing ``(B, T, V)`` logits for text sequences is too memory intensive, so
``TextAutoencoderTracker`` buffers nothing and ``calc_metrics`` returns
immediately. Metrics arrive as scalars via ``log_metric``; ``report`` must
still aggregate them by weight.
"""

import pytest
import torch

import training.strategies.base  # noqa: F401 — breaks circular import
from training.tracking import TextAutoencoderTracker


def _make_tracker() -> TextAutoencoderTracker:
    return TextAutoencoderTracker(
        device=torch.device("cpu"),
        dtype=torch.float32,
    )


def test_tracker_declares_and_stores_nothing() -> None:
    tracker = _make_tracker()
    assert tracker.store_names == ()
    assert tracker.stores == {}


def test_calc_metrics_is_a_noop() -> None:
    """The engine calls calc_metrics at every epoch boundary; it must not gather."""
    tracker = _make_tracker()
    assert tracker.calc_metrics(prefix="val", step=0) is None
    assert tracker.calc_metrics(prefix="train", step=0) is None
    # No store was lazily created and no scalar metric was invented.
    assert tracker.stores == {}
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
