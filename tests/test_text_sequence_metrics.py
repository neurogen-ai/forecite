"""Online text-reconstruction metrics in ``TextSequenceStrategy``.

The strategy reduces ``(B, T, V)`` logits to scalars in-step and logs them to
the tracker; no tensor store is ever fed. These tests drive the step directly
with a recording tracker stub, mirroring ``test_id_feed.py``.
"""

import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import training.strategies.base  # noqa: F401 — breaks circular import
from data.datasets.types import TextSequenceBatch
from training.strategies.text_sequence import TextSequenceStrategy
from training.tracking.text_metrics_worker import TextMetricsWorker


class RecordingTracker:
    """Captures ``log_metric`` calls; the text strategy feeds no stores."""

    def __init__(self) -> None:
        self.metrics: dict[str, tuple[float, int]] = {}

    def log_metric(self, name: str, value: float, weight: int) -> None:
        self.metrics[name] = (value, weight)

    def log_batch_metric(self, name: str, value: float, *, step: int) -> None:  # noqa: ARG002
        return None


class StubModel:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits

    def train(self) -> "StubModel":
        return self

    def eval(self) -> "StubModel":
        return self

    def forward(self, batch: TextSequenceBatch) -> object:  # noqa: ARG002
        out = type("Out", (), {})()
        out.logits = self.logits
        return out


class StubLoss:
    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self, out: object, batch: TextSequenceBatch) -> torch.Tensor:  # noqa: ARG002
        return torch.tensor(self.value, requires_grad=True)


class StubTokenizer:
    """Returns one empty string per input row; decoding is not under test."""

    def batch_decode(self, ids: torch.Tensor, skip_special_tokens: bool = True):
        return ["" for _ in range(len(ids))]


class _RougeScore:
    def __init__(self, fmeasure: float) -> None:
        self.fmeasure = fmeasure


class StubRouge:
    """Fixed per-name fmeasures; string scoring is not under test."""

    def score(self, ref: str, pred: str):
        return {
            "rouge1": _RougeScore(0.5),
            "rouge2": _RougeScore(0.4),
            "rougeL": _RougeScore(0.6),
        }


def _make_batch() -> TextSequenceBatch:
    # 2 examples x 3 positions; 4 positions are real, 2 are padding.
    y = torch.tensor([[0, 1, 2], [3, 0, 1]])
    mask = torch.tensor([[True, True, False], [True, False, True]])
    return TextSequenceBatch(
        id=torch.tensor([1.0, 2.0]),
        x=y.clone(),
        y=y,
        mask=mask,
    )


def _make_logits(y: torch.Tensor) -> torch.Tensor:
    """Logits whose argmax equals ``y`` at every position."""
    vocab = 4
    logits = torch.full((*y.shape, vocab), -1.0)
    logits.scatter_(2, y.unsqueeze(-1), 5.0)
    return logits


def _make_strategy(loss_value: float) -> tuple[TextSequenceStrategy, RecordingTracker]:
    batch = _make_batch()
    tracker = RecordingTracker()
    strategy = object.__new__(TextSequenceStrategy)
    strategy.model = StubModel(_make_logits(batch.y))
    strategy.loss_fn = StubLoss(loss_value)
    strategy.tracker = tracker
    strategy.tokenizer = StubTokenizer()
    strategy.rouge = StubRouge()
    strategy.device = torch.device("cpu")
    strategy.stream = nullcontext()
    strategy.stream_sync = lambda: None
    strategy._worker = None
    strategy._copy_stream = None
    strategy.accumulation_steps = 2  # one batch never steps the optimizer
    strategy.examples_per_epoch = 4
    strategy.epoch_i = 1
    strategy._batch_i = 0
    strategy._batch_steps_i = 0
    strategy._total_steps_i = 0
    return strategy, tracker


def test_training_step_logs_perplexity_and_accuracy() -> None:
    strategy, tracker = _make_strategy(loss_value=0.5)

    strategy.training_step(_make_batch())

    perplexity, weight = tracker.metrics["train_perplexity"]
    assert perplexity == pytest.approx(math.exp(0.5))
    assert weight == 4

    accuracy, acc_weight = tracker.metrics["train_token_accuracy"]
    assert accuracy == pytest.approx(1.0)
    assert acc_weight == 4


def test_validation_step_logs_val_metrics() -> None:
    strategy, tracker = _make_strategy(loss_value=0.25)

    strategy.validation_step(_make_batch())

    assert set(tracker.metrics) >= {
        "val_loss",
        "val_perplexity",
        "val_token_accuracy",
    }
    assert "train_perplexity" not in tracker.metrics


def test_pad_only_batch_logs_no_token_metrics() -> None:
    """A fully-padded batch has no valid tokens: no perplexity/accuracy."""
    strategy, tracker = _make_strategy(loss_value=0.5)
    batch = _make_batch()._replace(mask=torch.zeros(2, 3, dtype=torch.bool))

    strategy.validation_step(batch)

    assert "val_perplexity" not in tracker.metrics
    assert "val_token_accuracy" not in tracker.metrics


def test_training_step_logs_finite_loss_without_raising() -> None:
    strategy, tracker = _make_strategy(loss_value=1.0)

    strategy.training_step(_make_batch())

    assert tracker.metrics["train_loss"] == (pytest.approx(1.0), 2)
    assert "train_perplexity" in tracker.metrics


def test_training_step_raises_on_nan_loss() -> None:
    strategy, _ = _make_strategy(loss_value=float("nan"))

    with pytest.raises(RuntimeError, match="Loss is NaN"):
        strategy.training_step(_make_batch())


def test_training_step_raises_on_inf_loss() -> None:
    strategy, _ = _make_strategy(loss_value=float("inf"))

    with pytest.raises(RuntimeError, match="Loss is NaN"):
        strategy.training_step(_make_batch())


def _attach_worker(strategy: TextSequenceStrategy) -> TextMetricsWorker:
    worker = TextMetricsWorker(
        tokenizer=strategy.tokenizer,
        rouge=strategy.rouge,
        tracker=strategy.tracker,
    )
    strategy._worker = worker
    return worker


def test_metrics_job_waits_copy_stream_on_producer(monkeypatch) -> None:
    """The D2H must wait on the producing stream, not the copy stream.

    Regression guard: ``copy_stream.wait_stream(torch.cuda.current_stream())``
    evaluated inside ``with torch.cuda.stream(copy_stream):`` is a self-wait,
    which lets the copy race the argmax that produced ``preds``.
    """
    import training.strategies.text_sequence as ts

    class _FakeStream:
        def __init__(self) -> None:
            self.waited_on: list[object] = []

        def wait_stream(self, other: object) -> None:
            self.waited_on.append(other)

    class _FakeEvent:
        def __init__(self) -> None:
            self.recorded_on: object | None = None

        def record(self, stream: object) -> None:
            self.recorded_on = stream

    class _FakeTensor:
        def __init__(self, shape, dtype=None) -> None:
            self.shape = shape
            self.dtype = dtype
            self.recorded_streams: list[object] = []

        def copy_(self, src, non_blocking=False):  # noqa: ARG002
            return self

        def record_stream(self, stream) -> None:
            self.recorded_streams.append(stream)

        def detach(self):
            return self

        def cpu(self):
            return self

    state: dict[str, object] = {"current": None}
    main_stream = _FakeStream()
    copy_stream = _FakeStream()

    class _StreamContext:
        def __init__(self, stream) -> None:
            self.stream = stream

        def __enter__(self) -> None:
            state["current"] = self.stream

        def __exit__(self, *exc: object) -> bool:
            state["current"] = None
            return False

    monkeypatch.setattr(
        ts.torch.cuda, "current_stream", lambda: state["current"] or main_stream
    )
    monkeypatch.setattr(ts.torch.cuda, "stream", lambda stream: _StreamContext(stream))
    monkeypatch.setattr(ts.torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(
        ts.torch,
        "empty",
        lambda *args, **kwargs: _FakeTensor(args[0], kwargs.get("dtype")),
    )

    strategy = object.__new__(TextSequenceStrategy)
    strategy._copy_stream = copy_stream
    preds = _FakeTensor((2, 3))
    y = _FakeTensor((2, 3))
    mask = _FakeTensor((2, 3))
    batch = SimpleNamespace(y=y, mask=mask)

    job = strategy._metrics_job("train", preds, batch, 0.5)

    assert copy_stream.waited_on == [main_stream]
    assert job.event is not None
    # The event is recorded on the copy stream, after the copies, and every
    # source tensor is pinned to that stream for allocator lifetime safety.
    assert job.event.recorded_on is copy_stream
    assert preds.recorded_streams == [copy_stream]
    assert y.recorded_streams == [copy_stream]
    assert mask.recorded_streams == [copy_stream]


def test_worker_path_logs_metrics_after_flush() -> None:
    """The async path defers text metrics to the worker until ``flush``."""
    strategy, tracker = _make_strategy(loss_value=0.5)
    _attach_worker(strategy)
    try:
        strategy.training_step(_make_batch())
        strategy.flush_metrics()
    finally:
        strategy.close()

    assert tracker.metrics["train_perplexity"] == (
        pytest.approx(math.exp(0.5)),
        4,
    )
    assert tracker.metrics["train_token_accuracy"] == (pytest.approx(1.0), 4)
