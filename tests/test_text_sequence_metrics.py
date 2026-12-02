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
import torch.nn.functional as F

import neurogen.training.strategies.base  # noqa: F401 — breaks circular import
from neurogen.config.numerics import NumericsConfig
from neurogen.data.datasets.types import TextSequenceBatch
from neurogen.training.strategies.text_sequence import (
    TextSequenceStrategy,
    _MetricCrossEntropy,
)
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


def _masked_perplexity(
    logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor
) -> float:
    """Perplexity from a mean CE over ``mask``, independent of the loss stub."""
    targets = y.masked_fill(~mask, -1)
    ce = F.cross_entropy(
        logits.view(-1, logits.size(-1)).float(),
        targets.view(-1),
        ignore_index=-1,
    )
    return math.exp(float(ce))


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
    strategy.dataset_offset = None
    # Bits-per-byte state normally built in ``__init__``; a sentinel ignore
    # index keeps it off every real target in the small synthetic vocab.
    strategy._metric_ce = _MetricCrossEntropy(ignore_index=-1)
    strategy._special_token_ids = torch.empty(0, dtype=torch.long)
    strategy.bytes_per_token = torch.ones(4, dtype=torch.long)
    return strategy, tracker


def test_training_step_logs_perplexity_and_accuracy() -> None:
    strategy, tracker = _make_strategy(loss_value=0.5)
    batch = _make_batch()

    strategy.training_step(batch)

    perplexity, weight = tracker.metrics["train_perplexity"]
    assert perplexity == pytest.approx(
        _masked_perplexity(strategy.model.logits, batch.y, batch.mask)
    )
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

    strategy._log_text_metrics("val", strategy.model, batch)
    strategy._log_text_metrics("train", strategy.model, batch)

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

    strategy._log_text_metrics("val", strategy.model, batch)
    strategy._log_text_metrics("train", strategy.model, batch)

    assert len(tracker._token_buffer) == 1
    assert len(tracker._target_buffer) == 1


def _offset_batch(*, real_targets: int, length: int = 4) -> TextSequenceBatch:
    """Batch whose target drops ``length - real_targets`` trailing inputs.

    The input mask is fully real, so the dropped tail is exactly the dataset
    offset (``length - real_targets``).
    """
    y = torch.arange(real_targets).repeat(2, 1)
    y = torch.nn.functional.pad(y, (0, length - real_targets), value=3)
    target_mask = torch.zeros(2, length, dtype=torch.bool)
    target_mask[:, :real_targets] = True
    return TextSequenceBatch(
        id=torch.tensor([1.0, 2.0]),
        x=torch.full_like(y, 7),
        y=y,
        mask=torch.ones(2, length, dtype=torch.bool),
        target_mask=target_mask,
    )


def _make_wrong(
    logits: torch.Tensor, row: int, col: int, target: int
) -> None:
    """Force the argmax at ``(row, col)`` to a token other than ``target``."""
    wrong = (int(target) + 1) % logits.shape[-1]
    logits[row, col, :] = -1.0
    logits[row, col, wrong] = 5.0


def test_last_token_accuracy_uses_final_real_target() -> None:
    """Only the final predicted token per row is scored."""
    strategy, tracker = _make_strategy(loss_value=0.5)
    batch = _offset_batch(real_targets=3)
    strategy.model.logits = _make_logits(batch.y)
    # Wrong at row 1's final target (index 2); the earlier miss is ignored.
    _make_wrong(strategy.model.logits, 1, 2, int(batch.y[1, 2]))

    strategy.validation_step(batch)

    accuracy, weight = tracker.metrics["val_last-token-accuracy"]
    assert accuracy == pytest.approx(0.5)
    assert weight == 2


def test_last_token_is_found_from_the_mask() -> None:
    """A padding gap must not be mistaken for the final predicted token."""
    strategy, tracker = _make_strategy(loss_value=0.5)
    y = torch.tensor([[0, 1, 2], [3, 0, 1]])
    # Row 0 has a real gap at index 1; the mask puts its last token at 2.
    target_mask = torch.tensor([[True, False, True], [True, True, True]])
    batch = TextSequenceBatch(
        id=torch.tensor([1.0, 2.0]),
        x=torch.full_like(y, 7),
        y=y,
        mask=target_mask.clone(),
        target_mask=target_mask,
    )
    strategy.model.logits = _make_logits(y)
    # Wrong at the padding gap (0, 1); if the count were used the metric
    # would score this position instead of the real last token at (0, 2).
    _make_wrong(strategy.model.logits, 0, 1, int(y[0, 1]))

    strategy.validation_step(batch)

    accuracy, weight = tracker.metrics["val_last-token-accuracy"]
    assert accuracy == pytest.approx(1.0)
    assert weight == 2


def test_offset_tokens_accuracy_averages_last_offset_predictions() -> None:
    """With offset 2 the last two real target positions are averaged."""
    strategy, tracker = _make_strategy(loss_value=0.5)
    batch = _offset_batch(real_targets=2)
    strategy.model.logits = _make_logits(batch.y)
    # Row 1 is wrong at its final target (index 1) and right at index 0:
    # three of four scored tokens are correct.
    _make_wrong(strategy.model.logits, 1, 1, int(batch.y[1, 1]))

    strategy.validation_step(batch)

    accuracy, weight = tracker.metrics["val_offset-tokens-accuracy"]
    assert accuracy == pytest.approx(3 / 4)
    assert weight == 4


def test_offset_tokens_accuracy_skipped_without_offset() -> None:
    """An offset-0 autoencoder has no offset region but still scores tails."""
    strategy, tracker = _make_strategy(loss_value=0.5)

    strategy.validation_step(_make_batch())

    assert "val_last-token-accuracy" in tracker.metrics
    assert "val_offset-tokens-accuracy" not in tracker.metrics


def test_offset_tokens_accuracy_uses_bound_offset_without_padding() -> None:
    """An explicit dataset offset scores the tail even with no padded target."""
    strategy, tracker = _make_strategy(loss_value=0.5)
    strategy.dataset_offset = 2
    y = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]])
    batch = TextSequenceBatch(
        id=torch.tensor([1.0, 2.0]),
        x=torch.full_like(y, 7),
        y=y,
        mask=torch.ones(2, 4, dtype=torch.bool),
        target_mask=torch.ones(2, 4, dtype=torch.bool),  # no padding at all
    )
    strategy.model.logits = _make_logits(y)
    # Row 1 misses both tail positions; row 0 gets both.
    _make_wrong(strategy.model.logits, 1, 3, int(y[1, 3]))
    _make_wrong(strategy.model.logits, 1, 2, int(y[1, 2]))

    strategy.validation_step(batch)

    accuracy, weight = tracker.metrics["val_offset-tokens-accuracy"]
    assert accuracy == pytest.approx(0.5)
    assert weight == 4


def test_bind_dataset_reads_offset_from_dataset_or_config() -> None:
    strategy, _ = _make_strategy(loss_value=0.5)
    strategy.dataset_offset = None

    strategy.bind_dataset(type("D", (), {"offset": 3})())
    assert strategy.dataset_offset == 3

    config = type("C", (), {"offset": 5})()
    strategy.bind_dataset(type("D", (), {"config": config})())
    assert strategy.dataset_offset == 5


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
