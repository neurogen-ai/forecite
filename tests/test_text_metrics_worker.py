"""Unit tests for the background text-metrics worker.

Covers the synchronous ``compute_text_metrics`` path, the chunked worker
submit/flush flow, the ragged-length fallback, and bounded-queue backpressure.
"""

import math
import threading
from typing import Any

import pytest
import torch

from neurogen.training.tracking.text_metrics_worker import (
    TextMetricsJob,
    TextMetricsWorker,
    compute_text_metrics,
)


class RecordingTracker:
    def __init__(self) -> None:
        self.metrics: dict[str, tuple[float, int]] = {}

    def log_metric(self, name: str, value: float, weight: int) -> None:
        self.metrics[name] = (value, weight)


class RecordingTokenizer:
    """Counts decode calls and returns a deterministic per-row string."""

    def __init__(self) -> None:
        self.calls = 0

    def batch_decode(self, ids: torch.Tensor, skip_special_tokens: bool = True):
        self.calls += 1
        return [",".join(str(int(t)) for t in row) for row in ids]


class _RougeScore:
    def __init__(self, fmeasure: float) -> None:
        self.fmeasure = fmeasure


class StubRouge:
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
    # 2 examples x 3 positions; 4 real tokens, 2 padding (matches the
    # strategy-level fixture in test_text_sequence_metrics.py).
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


def test_compute_text_metrics_matches_inline_values() -> None:
    tracker = RecordingTracker()
    job = _job()

    compute_text_metrics(
        job.prefix,
        job.loss_item,
        job.preds,
        job.y,
        job.mask,
        job.batch_size,
        RecordingTokenizer(),
        StubRouge(),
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


def test_compute_text_metrics_skips_pad_only_batch() -> None:
    tracker = RecordingTracker()

    compute_text_metrics(
        "val",
        0.5,
        torch.zeros(2, 3, dtype=torch.long),
        torch.zeros(2, 3, dtype=torch.long),
        torch.zeros(2, 3, dtype=torch.bool),
        2,
        RecordingTokenizer(),
        StubRouge(),
        tracker,
    )

    assert tracker.metrics == {}


def test_worker_flushes_and_logs_each_job() -> None:
    tracker = RecordingTracker()
    worker = TextMetricsWorker(
        tokenizer=RecordingTokenizer(), rouge=StubRouge(), tracker=tracker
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


def test_worker_chunk_batches_decode() -> None:
    tracker = RecordingTracker()
    tokenizer = RecordingTokenizer()
    worker = TextMetricsWorker(
        tokenizer=tokenizer, rouge=StubRouge(), tracker=tracker, chunk_size=8
    )
    try:
        worker._compute_chunk([_job(prefix="train"), _job(prefix="val")])
    finally:
        worker.close()

    # one decode for the concatenated preds, one for the concatenated targets
    assert tokenizer.calls == 2
    assert "train_perplexity" in tracker.metrics
    assert "val_perplexity" in tracker.metrics


def test_worker_ragged_lengths_fall_back_per_job() -> None:
    tracker = RecordingTracker()
    tokenizer = RecordingTokenizer()
    worker = TextMetricsWorker(
        tokenizer=tokenizer, rouge=StubRouge(), tracker=tracker, chunk_size=8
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

    # two jobs of different T cannot share one decode: 2 jobs x 2 decode calls
    assert tokenizer.calls == 4
    assert "short_perplexity" in tracker.metrics
    assert "train_perplexity" in tracker.metrics


def test_worker_submit_after_close_raises() -> None:
    worker = TextMetricsWorker(
        tokenizer=RecordingTokenizer(), rouge=StubRouge(), tracker=RecordingTracker()
    )
    worker.close()

    with pytest.raises(RuntimeError, match="closed"):
        worker.submit(_job())


def test_worker_flush_reraises_job_error() -> None:
    """A scoring error must surface on the producer thread, not hang."""

    class BoomTracker(RecordingTracker):
        def log_metric(self, name: str, value: float, weight: int) -> None:
            raise ValueError("boom")

    worker = TextMetricsWorker(
        tokenizer=RecordingTokenizer(), rouge=StubRouge(), tracker=BoomTracker()
    )
    try:
        worker.submit(_job())
        with pytest.raises(ValueError, match="boom"):
            worker.flush()
        # The thread must survive, so a later flush is still usable.
        worker.flush()
    finally:
        worker.close()


def test_worker_submit_blocks_when_queue_full() -> None:
    tracker = RecordingTracker()
    gate = threading.Event()
    started = threading.Event()

    class GatedEvent:
        def synchronize(self) -> None:
            started.set()
            gate.wait(5)

    worker = TextMetricsWorker(
        tokenizer=RecordingTokenizer(),
        rouge=StubRouge(),
        tracker=tracker,
        cap=1,
        chunk_size=1,
    )
    try:
        worker.submit(_job(event=GatedEvent()))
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
