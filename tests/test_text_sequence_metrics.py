"""Online text-reconstruction metrics in ``TextSequenceStrategy``.

The strategy computes perplexity and token accuracy inline and hands
validation predictions to the tracker for epoch-end corpus ROUGE/BLEU. These
tests drive the step directly with a recording tracker stub, mirroring
``test_id_feed.py``.
"""

import math
from contextlib import nullcontext

import pytest
import torch

import neurogen.training.strategies.base  # noqa: F401 — breaks circular import
from neurogen.config.numerics import NumericsConfig
from neurogen.data.datasets.types import TextSequenceBatch
from neurogen.training.strategies.text_sequence import TextSequenceStrategy
from neurogen.training.tracking import TextAutoencoderTracker


class RecordingTracker:
    """Captures ``log_metric`` calls and buffered prediction prefixes."""

    def __init__(self) -> None:
        self.metrics: dict[str, tuple[float, int]] = {}
        self.buffered: list[str] = []

    def log_metric(self, name: str, value: float, weight: int) -> None:
        self.metrics[name] = (value, weight)

    def log_batch_metric(self, name: str, value: float, *, step: int) -> None:  # noqa: ARG002
        return None

    def buffer_predictions(self, *, prefix: str, preds, targets) -> None:  # noqa: ARG002
        self.buffered.append(prefix)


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
    strategy.numerics = NumericsConfig()
    strategy.model = StubModel(_make_logits(batch.y))
    strategy.loss_fn = StubLoss(loss_value)
    strategy.tracker = tracker
    strategy.tokenizer = StubTokenizer()
    strategy.rouge = StubRouge()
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


def test_log_text_metrics_hands_every_prefix_to_the_tracker() -> None:
    """The strategy does not filter; the tracker owns the val-only rule."""
    strategy, tracker = _make_strategy(loss_value=0.5)
    batch = _make_batch()

    strategy._log_text_metrics("val", strategy.model, batch, 0.5)
    strategy._log_text_metrics("train", strategy.model, batch, 0.5)

    assert tracker.buffered == ["val", "train"]


def test_log_text_metrics_buffers_val_only_in_real_tracker() -> None:
    """End-to-end: train predictions never reach the real tracker's buffers."""
    strategy, _ = _make_strategy(loss_value=0.5)
    batch = _make_batch()
    tracker = TextAutoencoderTracker(
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    strategy.tracker = tracker

    strategy._log_text_metrics("val", strategy.model, batch, 0.5)
    strategy._log_text_metrics("train", strategy.model, batch, 0.5)

    assert len(tracker._token_buffer) == 1
    assert len(tracker._target_buffer) == 1


def test_log_text_metrics_weights_by_target_mask() -> None:
    """An offset target pads its tail, so metrics follow ``target_mask``.

    ``target_mask`` is a strict subset of ``mask`` here; a wrong prediction at
    a position only ``mask`` marks valid must not affect the weight or the
    accuracy.
    """
    strategy, tracker = _make_strategy(loss_value=0.5)
    y = torch.tensor([[0, 1, 2], [3, 0, 1]])
    batch = TextSequenceBatch(
        id=torch.tensor([1.0, 2.0]),
        x=y.clone(),
        y=y,
        mask=torch.tensor([[True, True, False], [True, False, True]]),
        target_mask=torch.tensor([[True, False, False], [True, False, False]]),
    )
    # Wrong prediction at (0, 1): valid for ``mask``, padding for target_mask.
    strategy.model.logits = _make_logits(batch.y)
    strategy.model.logits[0, 1, :] = -1.0
    strategy.model.logits[0, 1, 2] = 5.0

    strategy.training_step(batch)

    accuracy, acc_weight = tracker.metrics["train_token_accuracy"]
    assert acc_weight == 2
    assert accuracy == pytest.approx(1.0)

    _, perp_weight = tracker.metrics["train_perplexity"]
    assert perp_weight == 2
