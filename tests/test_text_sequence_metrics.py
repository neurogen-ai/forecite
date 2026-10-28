"""Online text-reconstruction metrics in ``TextSequenceStrategy``.

The strategy reduces ``(B, T, V)`` logits to scalars in-step and logs them to
the tracker; no tensor store is ever fed. These tests drive the step directly
with a recording tracker stub, mirroring ``test_id_feed.py``.
"""

import math
from contextlib import nullcontext

import pytest
import torch

import training.strategies.base  # noqa: F401 — breaks circular import
from data.datasets.types import TextSequenceBatch
from training.strategies.text_sequence import TextSequenceStrategy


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
    strategy.device = torch.device("cpu")
    strategy.stream = nullcontext()
    strategy.stream_sync = lambda: None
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
