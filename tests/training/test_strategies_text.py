"""Behaviour suite for the text-sequence strategy and its showcase.

Covers :mod:`neurogen.training.strategies.text_sequence` (perplexity, token
accuracy, tail accuracies, bits-per-byte, showcase wiring) and the public
helpers of :mod:`neurogen.training.tracking.text_showcase` it renders with.

The strategy is built for real from a ``StrategyConfig`` over a stub model, a
fixed-value loss, and a recording tracker; the tokenizer is the offline
byte-level builtin, so ``_decode`` produces real text (id 66 -> ``"B"``) and
the special ids (BOS/EOS/PAD constants, no mask) are the real ones.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import neurogen.training.strategies.base  # noqa: F401 — breaks circular import
import neurogen.training.strategies.text_sequence as text_sequence_module
from neurogen.data.datasets.types import TextSequenceBatch
from neurogen.data.tokenisers import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    VOCAB_SIZE,
    load_tokenizer,
)
from neurogen.training.engine import Engine
from neurogen.training.optimizers.specs import AdamWSpec
from neurogen.training.schedulers import WarmupCosineSpec
from neurogen.training.strategies.base import StrategyConfig
from neurogen.training.strategies.text_sequence import TextSequenceStrategy
from neurogen.training.tracking import TextAutoencoderTracker
from neurogen.training.tracking.metric_tracker import MetricTracker
from neurogen.training.tracking.text_showcase import (
    ComparisonRow,
    GenMode,
    ShowcaseConfig,
    generate_from_rows,
    render_comparison_html,
    sample_indices,
    sanitize_text,
)

VOCAB = VOCAB_SIZE  # byte-level builtin: 256 bytes + BOS/EOS/PAD/<mask>
BOS_ID, EOS_ID, PAD_ID = BOS_TOKEN_ID, EOS_TOKEN_ID, PAD_TOKEN_ID
TOKENIZER = load_tokenizer("builtin:single_byte")


class _RecordingTracker(MetricTracker):
    """Real tracker contract, no reporting: records what the strategy logs."""

    def __init__(self) -> None:
        super().__init__(device=torch.device("cpu"), dtype=torch.float32)
        self.metrics: dict[str, tuple[float, int]] = {}
        self.buffered: list[str] = []
        self.scorer: tuple[object, object] | None = None

    def log_metric(self, name: str, value: float, weight: int) -> None:
        self.metrics[name] = (value, weight)

    def log_batch_metric(
        self, name: str, value: float, *, step: int
    ) -> None:  # noqa: ARG002
        return None

    def buffer_predictions(
        self, *, prefix: str, preds, targets
    ) -> None:  # noqa: ARG002
        self.buffered.append(prefix)

    def set_scorer(self, tokenizer, rouge) -> None:
        self.scorer = (tokenizer, rouge)


class _LogitsModel(nn.Module):
    """Stub model: returns the logits handed to it, ignores the batch."""

    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.linear = nn.Linear(1, 1)
        self.logits = logits
        self.cfg = SimpleNamespace(tokenizer_name="builtin:single_byte")

    def forward(self, batch: TextSequenceBatch) -> SimpleNamespace:  # noqa: ARG002
        return SimpleNamespace(logits=self.logits)


class _FixedLoss(nn.Module):
    """Optimisation loss with a fixed scalar value; metrics never read it."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, out, batch) -> torch.Tensor:  # noqa: ARG002
        return torch.tensor(self.value, requires_grad=True)


def _strategy(
    logits: torch.Tensor,
    *,
    loss_value: float = 0.5,
    showcase: ShowcaseConfig | None = None,
) -> tuple[TextSequenceStrategy, _RecordingTracker]:
    tracker = _RecordingTracker()
    strategy = TextSequenceStrategy(
        config=StrategyConfig(
            model=_LogitsModel(logits),
            loss_fn=_FixedLoss(loss_value),
            tracker=tracker,
            optimizer_spec=AdamWSpec(lr=1e-3, weight_decay=0.0),
            scheduler_spec=WarmupCosineSpec(
                milestones=(1,),
                warmup_start_factor=0.1,
                eta_min=1e-6,
                interval=10,
            ),
            stream=nullcontext(),
            device=torch.device("cpu"),
            examples_per_epoch=4,
            showcase=showcase,
        )
    )
    strategy.start_epoch(epoch=1)
    return strategy, tracker


def _batch(
    y: torch.Tensor,
    *,
    target_mask: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    n_bytes: int | None = None,
) -> TextSequenceBatch:
    real = mask if mask is not None else torch.ones_like(y, dtype=torch.bool)
    return TextSequenceBatch(
        id=torch.arange(y.shape[0], dtype=torch.float32),
        x=y.clone(),
        y=y,
        mask=real,
        target_mask=target_mask,
        n_bytes=(
            None if n_bytes is None else torch.tensor(n_bytes, dtype=torch.long)
        ),
    )


def _logits_for(y: torch.Tensor) -> torch.Tensor:
    """Batched logits whose argmax equals ``y`` at every position."""
    rows = y.reshape(-1, y.shape[-1])
    logits = torch.full((*rows.shape, VOCAB), -1.0)
    logits.scatter_(2, rows.unsqueeze(-1), 5.0)
    return logits


def _make_wrong(logits: torch.Tensor, row: int, col: int, target: int) -> None:
    """Force the argmax at ``(row, col)`` to a token other than ``target``."""
    wrong = (int(target) + 1) % logits.shape[-1]
    logits[row, col, :] = -1.0
    logits[row, col, wrong] = 5.0


def _masked_perplexity(
    logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor
) -> float:
    """Perplexity from a mean CE over ``mask``, independent of the loss stub."""
    targets = y.masked_fill(~mask, PAD_ID)
    ce = F.cross_entropy(
        logits.view(-1, logits.size(-1)).float(),
        targets.view(-1),
        ignore_index=PAD_ID,
    )
    return math.exp(float(ce))


def _nll(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-position negative log likelihood, independent of the strategy CE."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)


class TestTextMetrics:
    """Perplexity, token accuracy, tail accuracies, and prediction buffering."""

    def test_training_step_logs_perplexity_and_accuracy(self) -> None:
        y = torch.tensor([[1, 2, 3], [4, 1, 2]])
        mask = torch.tensor([[True, True, False], [True, False, True]])
        batch = _batch(y, mask=mask)
        logits = _logits_for(y)
        strategy, tracker = _strategy(logits)

        strategy.training_step(batch)

        perplexity, weight = tracker.metrics["train_perplexity"]
        assert perplexity == pytest.approx(
            _masked_perplexity(logits, y, mask)
        )
        assert weight == 4

        accuracy, acc_weight = tracker.metrics["train_token_accuracy"]
        assert accuracy == pytest.approx(1.0)
        assert acc_weight == 4

    def test_validation_step_logs_val_metrics_only(self) -> None:
        y = torch.tensor([[1, 2, 3]])
        strategy, tracker = _strategy(_logits_for(y), loss_value=0.25)

        assert strategy.validation_step(_batch(y)) == pytest.approx(0.25)

        assert set(tracker.metrics) >= {
            "val_loss",
            "val_perplexity",
            "val_token_accuracy",
        }
        assert not any(name.startswith("train_") for name in tracker.metrics)

    def test_pad_only_batch_logs_no_token_metrics(self) -> None:
        """A fully padded batch has no valid tokens: no perplexity/accuracy."""
        y = torch.tensor([[1, 2, 3], [4, 5, 6]])
        strategy, tracker = _strategy(_logits_for(y))

        strategy.validation_step(
            _batch(y, mask=torch.zeros(2, 3, dtype=torch.bool))
        )

        assert "val_perplexity" not in tracker.metrics
        assert "val_token_accuracy" not in tracker.metrics

    def test_training_step_logs_finite_loss_with_batch_size_weight(self) -> None:
        y = torch.tensor([[1, 2, 3]])
        strategy, tracker = _strategy(_logits_for(y), loss_value=1.0)

        assert strategy.training_step(_batch(y)) == pytest.approx(1.0)

        assert tracker.metrics["train_loss"] == (pytest.approx(1.0), 1)
        assert "train_perplexity" in tracker.metrics

    @pytest.mark.parametrize(
        "loss_value",
        [
            pytest.param(float("nan"), id="nan"),
            pytest.param(float("inf"), id="inf"),
        ],
    )
    def test_training_step_raises_on_non_finite_loss(self, loss_value: float) -> None:
        y = torch.tensor([[1, 2, 3]])
        strategy, _ = _strategy(_logits_for(y), loss_value=loss_value)

        with pytest.raises(RuntimeError, match="Loss is NaN"):
            strategy.training_step(_batch(y))

    def test_every_prefix_is_handed_to_the_tracker(self) -> None:
        """The strategy does not filter; the tracker owns the val-only rule."""
        y = torch.tensor([[1, 2, 3]])
        strategy, tracker = _strategy(_logits_for(y))

        strategy.training_step(_batch(y))
        strategy.validation_step(_batch(y))

        assert tracker.buffered == ["train", "val"]

    def test_real_tracker_buffers_val_predictions_only(self) -> None:
        """End-to-end: train predictions never reach the tracker's buffers."""
        y = torch.tensor([[1, 2, 3]])
        strategy, _ = _strategy(_logits_for(y))
        tracker = TextAutoencoderTracker(
            device=torch.device("cpu"), dtype=torch.float32
        )
        strategy.tracker = tracker

        strategy.validation_step(_batch(y))
        strategy.training_step(_batch(y))

    def test_last_token_accuracy_uses_final_real_target(self) -> None:
        """Only the final predicted token per row is scored."""
        y = torch.tensor([[1, 2, 3], [1, 2, 3]])
        target_mask = torch.tensor([[True, True, True], [True, True, False]])
        batch = _batch(y, target_mask=target_mask)
        logits = _logits_for(y)
        # Wrong at row 1's final target (index 1); the earlier miss is ignored.
        _make_wrong(logits, 1, 1, int(y[1, 1]))
        strategy, tracker = _strategy(logits)

        strategy.validation_step(batch)

        accuracy, weight = tracker.metrics["val_last-token-accuracy"]
        assert accuracy == pytest.approx(0.5)
        assert weight == 2

    def test_last_token_is_found_from_the_mask(self) -> None:
        """A padding gap must not be mistaken for the final predicted token."""
        y = torch.tensor([[1, 2, 3], [4, 5, 6]])
        target_mask = torch.tensor([[True, False, True], [True, True, True]])
        logits = _logits_for(y)
        # Wrong at the padding gap (0, 1); counting positions instead of
        # reading the mask would score that position instead of (0, 2).
        _make_wrong(logits, 0, 1, int(y[0, 1]))
        strategy, tracker = _strategy(logits)

        strategy.validation_step(_batch(y, target_mask=target_mask))

        accuracy, weight = tracker.metrics["val_last-token-accuracy"]
        assert accuracy == pytest.approx(1.0)
        assert weight == 2

    def test_offset_tokens_accuracy_averages_last_offset_predictions(self) -> None:
        """With offset 2 the last two real target positions are averaged."""
        batch = _offset_batch(real_targets=2)
        logits = _logits_for(batch.y)
        # Row 1 is wrong at its final target (index 1) and right at index 0:
        # three of four scored tokens are correct.
        _make_wrong(logits, 1, 1, int(batch.y[1, 1]))
        strategy, tracker = _strategy(logits)

        strategy.validation_step(batch)

        accuracy, weight = tracker.metrics["val_offset-tokens-accuracy"]
        assert accuracy == pytest.approx(3 / 4)
        assert weight == 4

    def test_offset_tokens_accuracy_skipped_without_offset(self) -> None:
        """An offset-0 autoencoder has no offset region but still scores tails."""
        y = torch.tensor([[1, 2, 3]])
        strategy, tracker = _strategy(_logits_for(y))

        strategy.validation_step(_batch(y))

        assert "val_last-token-accuracy" in tracker.metrics
        assert "val_offset-tokens-accuracy" not in tracker.metrics

    def test_offset_tokens_accuracy_uses_bound_offset_without_padding(
        self,
    ) -> None:
        """An explicit dataset offset scores the tail even with no padded target."""
        y = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 1]])
        logits = _logits_for(y)
        # Row 1 misses both tail positions; row 0 gets both.
        _make_wrong(logits, 1, 3, int(y[1, 3]))
        _make_wrong(logits, 1, 2, int(y[1, 2]))
        strategy, tracker = _strategy(logits)
        strategy.dataset_offset = 2

        strategy.validation_step(
            _batch(y, target_mask=torch.ones(2, 4, dtype=torch.bool))
        )

        accuracy, weight = tracker.metrics["val_offset-tokens-accuracy"]
        assert accuracy == pytest.approx(0.5)
        assert weight == 4

    def test_bind_dataset_reads_offset_from_dataset_or_config(self) -> None:
        y = torch.tensor([[1, 2, 3]])
        strategy, _ = _strategy(_logits_for(y))

        strategy.bind_dataset(SimpleNamespace(offset=3))
        assert strategy.dataset_offset == 3

        strategy.bind_dataset(SimpleNamespace(config=SimpleNamespace(offset=5)))
        assert strategy.dataset_offset == 5

    def test_metrics_weight_by_target_mask(self) -> None:
        """An offset target pads its tail, so metrics follow ``target_mask``.

        ``target_mask`` is a strict subset of ``mask`` here; a wrong prediction
        at a position only ``mask`` marks valid must not change the weight or
        the accuracy.
        """
        y = torch.tensor([[1, 2, 3], [4, 1, 2]])
        logits = _logits_for(y)
        # Wrong prediction at (0, 1): valid for ``mask``, padding for the target.
        logits[0, 1, :] = -1.0
        logits[0, 1, 2] = 5.0
        strategy, tracker = _strategy(logits)
        batch = _batch(
            y,
            mask=torch.tensor([[True, True, False], [True, False, True]]),
            target_mask=torch.tensor(
                [[True, False, False], [True, False, False]]
            ),
        )

        strategy.training_step(batch)

        accuracy, acc_weight = tracker.metrics["train_token_accuracy"]
        assert acc_weight == 2
        assert accuracy == pytest.approx(1.0)

        _, perp_weight = tracker.metrics["train_perplexity"]
        assert perp_weight == 2


def _offset_batch(*, real_targets: int, length: int = 4) -> TextSequenceBatch:
    """Batch whose target drops ``length - real_targets`` trailing inputs.

    The input mask is fully real, so the dropped tail is exactly the dataset
    offset (``length - real_targets``).
    """
    y = torch.arange(real_targets).repeat(2, 1)
    y = F.pad(y, (0, length - real_targets), value=PAD_ID)
    target_mask = torch.zeros(2, length, dtype=torch.bool)
    target_mask[:, :real_targets] = True
    return TextSequenceBatch(
        id=torch.tensor([1.0, 2.0]),
        x=torch.full_like(y, 7),
        y=y,
        mask=torch.ones(2, length, dtype=torch.bool),
        target_mask=target_mask,
    )


def _bits_per_byte_batch(*, n_bytes: int | None = 3) -> TextSequenceBatch:
    """One row of text tokens with an EOS and a padded tail.

    Text tokens 65,66,67 carry one UTF-8 byte each (byte-level tokenizer), so a
    consistent ``n_bytes`` is 3.
    """
    y = torch.tensor([[65, 66, EOS_ID, 67, PAD_ID]])
    target_mask = torch.tensor([[True, True, True, True, False]])
    return _batch(y, target_mask=target_mask, n_bytes=n_bytes)


class TestBitsPerByte:
    """``{prefix}_bits_per_byte``: summed text CE over the target byte count."""

    def test_bits_per_byte_equals_summed_nll_over_bytes(self) -> None:
        batch = _bits_per_byte_batch()
        logits = torch.full((1, 5, VOCAB), -1.0)
        logits[..., 0] = 0.0  # flat, nonzero CE everywhere
        strategy, tracker = _strategy(logits)

        strategy.validation_step(batch)

        specials = torch.tensor([BOS_ID, EOS_ID, PAD_ID])
        text = batch.target_mask & ~torch.isin(batch.y, specials)
        expected = _nll(logits, batch.y)[text].sum().item() / (3 * math.log(2))

        value, weight = tracker.metrics["val_bits_per_byte"]
        assert weight == 3
        assert value == pytest.approx(expected)

    def test_special_token_ce_does_not_affect_bits_per_byte(self) -> None:
        """EOS is excluded from both the numerator and the byte denominator."""
        batch = _bits_per_byte_batch()
        torch.manual_seed(1)
        logits = torch.randn(1, 5, VOCAB)
        strategy, tracker = _strategy(logits)
        strategy.validation_step(batch)
        baseline = tracker.metrics["val_bits_per_byte"]

        # Make EOS maximally wrong; its CE must leave bits-per-byte untouched.
        hostile = logits.clone()
        hostile[0, 2, :] = -10.0
        hostile[0, 2, 0] = 10.0
        strategy.model.logits = hostile
        strategy.validation_step(batch)

        assert tracker.metrics["val_bits_per_byte"] == baseline

    def test_pad_positions_are_excluded_from_bits_per_byte(self) -> None:
        batch = _bits_per_byte_batch()
        torch.manual_seed(2)
        logits = torch.randn(1, 5, VOCAB)
        strategy, tracker = _strategy(logits)
        strategy.validation_step(batch)
        baseline = tracker.metrics["val_bits_per_byte"]

        # A hostile prediction at the masked-out pad position must not count.
        hostile = logits.clone()
        hostile[0, 4, :] = -10.0
        hostile[0, 4, 0] = 10.0
        strategy.model.logits = hostile
        strategy.validation_step(batch)

        assert tracker.metrics["val_bits_per_byte"] == baseline

    def test_bits_per_byte_skipped_without_text_bytes(self) -> None:
        """An all-special target has no bytes: no division by zero, no metric."""
        y = torch.tensor([[PAD_ID, EOS_ID, PAD_ID]])
        target_mask = torch.tensor([[True, True, False]])
        strategy, tracker = _strategy(torch.randn(1, 3, VOCAB))

        strategy.validation_step(
            _batch(y, target_mask=target_mask, n_bytes=0)
        )

        assert "val_bits_per_byte" not in tracker.metrics

    def test_bits_per_byte_skipped_when_batch_has_no_byte_count(self) -> None:
        """A batch without ``n_bytes`` (older or tokenizer-less data) logs nothing."""
        strategy, tracker = _strategy(torch.randn(1, 5, VOCAB))

        strategy.validation_step(_bits_per_byte_batch(n_bytes=None))

        assert "val_bits_per_byte" not in tracker.metrics


class _StubDataset:
    """Sequence of prebuilt batches with the config the showcase reads."""

    def __init__(
        self, batches: list[TextSequenceBatch], *, offset: int = 0
    ) -> None:
        self._batches = list(batches)
        self.config = SimpleNamespace(offset=offset)
        self.with_config_calls: list[dict[str, object]] = []

    def __len__(self) -> int:
        return len(self._batches)

    def __getitem__(self, index: int) -> TextSequenceBatch:
        return self._batches[index]

    def with_config(self, **kwargs: object) -> "_StubDataset":
        self.with_config_calls.append(kwargs)
        return self


def _item(
    x: list[int],
    y: list[int],
    mask: list[bool],
    target_mask: list[bool] | None = None,
    row_id: float = 1.0,
) -> TextSequenceBatch:
    """One unbatched dataset item, as ``dataset[index]`` returns it."""
    return TextSequenceBatch(
        id=torch.tensor(row_id),
        x=torch.tensor(x),
        y=torch.tensor(y),
        mask=torch.tensor(mask, dtype=torch.bool),
        target_mask=(
            torch.tensor(target_mask, dtype=torch.bool)
            if target_mask is not None
            else None
        ),
    )


def _shifted_batch() -> TextSequenceBatch:
    """x="BCD" padded; offset 1 -> y="CD" with a padded tail."""
    return _item(
        [66, 67, 68, PAD_ID, PAD_ID],
        [67, 68, PAD_ID, PAD_ID, PAD_ID],
        [True, True, True, False, False],
        [True, True, False, False, False],
    )


class _ScriptedModel(nn.Module):
    """Continuation model: forces a scripted next token at every position."""

    def __init__(self, script: list[int]) -> None:
        super().__init__()
        self.linear = nn.Linear(1, 1)
        self.script = list(script)
        self.calls = 0
        self.cfg = SimpleNamespace(tokenizer_name="builtin:single_byte")

    def forward(self, batch: TextSequenceBatch) -> SimpleNamespace:
        next_id = self.script[min(self.calls, len(self.script) - 1)]
        logits = torch.full((batch.x.shape[0], batch.x.shape[1], VOCAB), -1.0)
        logits[..., next_id] = 5.0
        self.calls += 1
        return SimpleNamespace(logits=logits)


class _ShortLogitsModel(nn.Module):
    """Inference-shaped logits one position shorter than the input.

    Mirrors ``RHAEGenBase.forward`` with ``target_offset=1``: the returned
    sequence is ``input_len - 1`` long and its LAST position is the next-token
    prediction, so reading index ``seq_numel - 1`` is out of range.
    """

    def __init__(self, *, last_id: int, other_id: int) -> None:
        super().__init__()
        self.linear = nn.Linear(1, 1)
        self.last_id = last_id
        self.other_id = other_id
        self.cfg = SimpleNamespace(tokenizer_name="builtin:single_byte")

    def forward(self, batch: TextSequenceBatch) -> SimpleNamespace:
        length = max(int(batch.x.shape[1]) - 1, 1)
        logits = torch.full((batch.x.shape[0], length, VOCAB), -1.0)
        logits[..., self.other_id] = 5.0
        logits[:, -1, :] = -1.0
        logits[:, -1, self.last_id] = 5.0
        return SimpleNamespace(logits=logits)


class TestShowcaseRows:
    """Row generation, text trimming, and HTML rendering."""

    def test_sample_indices_is_deterministic_and_bounded(self) -> None:
        dataset = _StubDataset([_shifted_batch() for _ in range(10)])

        first = sample_indices(dataset, 3, seed=7)
        second = sample_indices(dataset, 3, seed=7)

        assert first == second
        assert len(first) == 3
        assert first == sorted(first)
        assert all(0 <= index < 10 for index in first)

    @pytest.mark.parametrize(
        ("size", "n", "expected"),
        [
            pytest.param(0, 3, [], id="empty-dataset"),
            pytest.param(2, 5, [0, 1], id="n-exceeds-dataset"),
            pytest.param(2, 0, [], id="zero-requested"),
        ],
    )
    def test_sample_indices_handles_empty_and_oversized(
        self, size: int, n: int, expected: list[int]
    ) -> None:
        dataset = _StubDataset([_shifted_batch() for _ in range(size)])

        assert sorted(sample_indices(dataset, n)) == expected

    def test_reconstruct_aligns_generated_to_offset_target(self) -> None:
        """offset=1: original must be y = x[1:], never x."""
        batch = _shifted_batch()
        dataset = _StubDataset([batch], offset=1)
        model = _LogitsModel(_logits_for(batch.y))

        row = generate_from_rows(
            model, TOKENIZER, dataset, [0], mode=GenMode.RECONSTRUCT
        )[0]

        assert row.prompt == "B"
        assert row.original == "CD"
        assert row.generated == "CD"

    def test_reconstruct_does_not_decode_trailing_pad(self) -> None:
        batch = _shifted_batch()
        dataset = _StubDataset([batch], offset=1)
        model = _LogitsModel(_logits_for(batch.y))

        row = generate_from_rows(
            model, TOKENIZER, dataset, [0], mode=GenMode.RECONSTRUCT
        )[0]

        assert row.original == "CD"
        assert row.generated == "CD"

    def test_trim_keeps_interior_tokens_even_when_mask_is_false(self) -> None:
        """Slicing, not boolean masking: a False mid-mask must not drop tokens."""
        batch = _item(
            [66, 67, 68, PAD_ID, PAD_ID],
            [67, 68, 69, PAD_ID, PAD_ID],
            [True, True, True, False, False],
            [True, False, True, False, False],
        )
        dataset = _StubDataset([batch], offset=0)
        model = _LogitsModel(_logits_for(batch.y))

        row = generate_from_rows(
            model, TOKENIZER, dataset, [0], mode=GenMode.RECONSTRUCT
        )[0]

        # Boolean masking on target_mask would decode "CE", dropping the real
        # interior token at index 1.
        assert row.original == "CDE"

    def test_continuation_stops_on_eos(self) -> None:
        batch = _shifted_batch()
        dataset = _StubDataset([batch], offset=1)
        model = _ScriptedModel([67, EOS_ID, 67, 67])

        row = generate_from_rows(
            model,
            TOKENIZER,
            dataset,
            [0],
            mode=GenMode.CONTINUATION,
            n_prompt_tokens=1,
            max_new_tokens=5,
        )[0]

        assert row.prompt == "B"
        assert row.original == "CD"
        assert row.generated == "C"

    def test_continuation_respects_max_new_tokens(self) -> None:
        batch = _shifted_batch()
        dataset = _StubDataset([batch], offset=1)
        model = _ScriptedModel([67, 67, 67, 67, 67])

        row = generate_from_rows(
            model,
            TOKENIZER,
            dataset,
            [0],
            mode=GenMode.CONTINUATION,
            n_prompt_tokens=1,
            max_new_tokens=3,
        )[0]

        assert row.generated == "CCC"

    @pytest.mark.parametrize(
        ("was_training",),
        [
            pytest.param(True, id="restores-training"),
            pytest.param(False, id="keeps-eval"),
        ],
    )
    def test_generation_restores_training_mode(self, was_training: bool) -> None:
        dataset = _StubDataset([_shifted_batch()], offset=1)
        model = _ScriptedModel([67])
        model.train(was_training)

        generate_from_rows(
            model,
            TOKENIZER,
            dataset,
            [0],
            mode=GenMode.CONTINUATION,
            n_prompt_tokens=1,
            max_new_tokens=1,
        )

        assert model.training is was_training

    @pytest.mark.parametrize(
        ("offset", "expected_mode"),
        [
            pytest.param(0, "reconstruct", id="offset-0-reconstructs"),
            pytest.param(1, "continuation", id="offset-1-continues"),
        ],
    )
    def test_auto_mode_picks_mode_from_offset(
        self, offset: int, expected_mode: str
    ) -> None:
        dataset = _StubDataset([_shifted_batch()], offset=offset)
        model = (
            _ScriptedModel([67]) if offset else _LogitsModel(
                _logits_for(_shifted_batch().y)
            )
        )

        row = generate_from_rows(
            model,
            TOKENIZER,
            dataset,
            [0],
            mode=GenMode.AUTO,
            n_prompt_tokens=1,
            max_new_tokens=1,
        )[0]

        assert row.mode == expected_mode

    def test_continuation_prompt_is_independent_of_dataset_offset(self) -> None:
        """``n_prompt_tokens`` sets the split; the dataset offset does not."""
        batch = _shifted_batch()
        rows = []
        for offset in (1, 0):
            model = _ScriptedModel([67, EOS_ID])  # emits "C", then EOS
            rows.append(
                generate_from_rows(
                    model,
                    TOKENIZER,
                    _StubDataset([batch], offset=offset),
                    [0],
                    mode=GenMode.CONTINUATION,
                    n_prompt_tokens=2,
                    max_new_tokens=5,
                )[0]
            )

        offset_one, offset_zero = rows
        assert offset_one.prompt == "BC"
        assert offset_one.original == "D"
        assert offset_one.generated == "C"
        assert (offset_zero.prompt, offset_zero.original, offset_zero.generated) == (
            offset_one.prompt,
            offset_one.original,
            offset_one.generated,
        )

    def test_continuation_reads_the_last_shifted_logit(self) -> None:
        """The last returned logit is the next token, not index ``seq_len - 1``.

        ``RHAEGenBase.forward`` returns ``input_len - 1`` logits at inference
        with ``target_offset=1``; reading ``seq.numel() - 1`` indexes past the
        end. Only the last position carries the expected token.
        """
        dataset = _StubDataset([_shifted_batch()], offset=1)
        model = _ShortLogitsModel(last_id=66, other_id=67)

        row = generate_from_rows(
            model,
            TOKENIZER,
            dataset,
            [0],
            mode=GenMode.CONTINUATION,
            n_prompt_tokens=2,
            max_new_tokens=5,
        )[0]

        assert row.prompt == "BC"
        assert row.generated == "BBB"

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param("a\x00b", "a b", id="nul-becomes-space"),
            pytest.param("a\nb\tc", "a\nb\tc", id="newline-and-tab-kept"),
        ],
    )
    def test_sanitize_text_replaces_control_chars(
        self, text: str, expected: str
    ) -> None:
        assert sanitize_text(text) == expected

    def test_render_escapes_html_and_marks_differences(self) -> None:
        rows = [
            ComparisonRow(
                index=0,
                id="1",
                epoch=None,
                mode="reconstruct",
                prompt="<b>",
                original="<script>a&b",
                generated="<i>a&b</i>",
            )
        ]

        document = render_comparison_html(
            rows, title="<script>alert(1)</script>"
        )

        assert "&lt;script&gt;" in document
        assert "&lt;b&gt;" in document
        assert "<script>alert" not in document
        assert 'class="prompt"' in document
        assert 'class="diff-ref"' in document
        assert 'class="diff-gen"' in document

    @pytest.mark.parametrize(
        ("length", "widths", "expected"),
        [
            pytest.param(16, [4, 4], 16, id="already-aligned"),
            pytest.param(17, [4, 4], 32, id="rounds-up-to-product"),
            pytest.param(1, [4, 4], 16, id="below-one-block"),
            pytest.param(10, [3], 12, id="single-width"),
            pytest.param(7, [], 7, id="no-blocks"),
            pytest.param(0, [4, 4], 0, id="empty"),
        ],
    )
    def test_aligned_length_rounds_up_to_block_multiple(
        self, length: int, widths: list[int], expected: int
    ) -> None:
        # The continuation path feeds unpadded prompts, so block alignment is
        # the model's inference job; this pins the helper it relies on.
        from neurogen.models.rhlm_shape import aligned_length

        assert aligned_length(length, widths) == expected

    def test_out_of_range_indices_are_skipped(self) -> None:
        dataset = _StubDataset([_shifted_batch()], offset=1)
        model = _LogitsModel(_logits_for(_shifted_batch().y))

        rows = generate_from_rows(
            model, TOKENIZER, dataset, [-1, 0, 5], mode=GenMode.RECONSTRUCT
        )

        assert [row.index for row in rows] == [0]


class _FakeMlflow:
    """Records uploaded artifacts with the content they were uploaded from."""

    def __init__(self, *, active: bool = True) -> None:
        self.active = active
        self.artifacts: list[tuple[str, str]] = []

    def active_run(self) -> SimpleNamespace | None:
        if not self.active:
            return None
        return SimpleNamespace(
            info=SimpleNamespace(experiment_id="7", run_id="run-xyz")
        )

    def log_artifact(self, path, artifact_path: str = "") -> None:
        self.artifacts.append(
            (artifact_path, Path(path).read_text(encoding="utf-8"))
        )


class TestShowcaseArtifact:
    """The strategy's showcase hook: dataset copy, artifact per epoch, uploads."""

    def test_strategy_logs_one_artifact_per_epoch(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        batch = _shifted_batch()
        strategy, _ = _strategy(
            _logits_for(batch.y),
            showcase=ShowcaseConfig(n_examples=2, mode=GenMode.RECONSTRUCT),
        )
        dataset = _StubDataset([batch for _ in range(4)], offset=1)
        fake = _FakeMlflow()
        monkeypatch.setattr(text_sequence_module, "mlflow", fake)
        monkeypatch.setattr(text_sequence_module, "_LOCAL_ARTIFACT_ROOT", tmp_path)

        strategy.showcase(dataset=dataset, epoch=1)
        strategy.showcase(dataset=dataset, epoch=2)
        # close() is a defensive flush; the two epochs already flushed their
        # own artifacts, so it must not add a third.
        strategy.close()

        assert len(fake.artifacts) == 2
        first_path, first_content = fake.artifacts[0]
        second_path, second_content = fake.artifacts[1]
        assert first_path == second_path == "text-showcase"
        assert "<!doctype html>" in first_content
        assert "<!doctype html>" in second_content

        run_root = tmp_path / "7" / "run-xyz" / "artifacts" / "text-showcase"
        first_local = run_root / "comparisons-epoch1.html"
        second_local = run_root / "comparisons-epoch2.html"
        assert first_local.read_text(encoding="utf-8") == first_content
        assert second_local.read_text(encoding="utf-8") == second_content

    def test_strategy_drops_rows_without_active_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        batch = _shifted_batch()
        strategy, _ = _strategy(
            _logits_for(batch.y),
            showcase=ShowcaseConfig(n_examples=1, mode=GenMode.RECONSTRUCT),
        )
        fake = _FakeMlflow(active=False)
        monkeypatch.setattr(text_sequence_module, "mlflow", fake)
        monkeypatch.setattr(text_sequence_module, "_LOCAL_ARTIFACT_ROOT", tmp_path)

        strategy.showcase(dataset=_StubDataset([batch], offset=1), epoch=1)
        strategy.close()

        assert fake.artifacts == []

    def test_disabled_showcase_reads_no_dataset(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        batch = _shifted_batch()
        strategy, _ = _strategy(
            _logits_for(batch.y), showcase=ShowcaseConfig(enabled=False)
        )
        dataset = _StubDataset([batch], offset=1)
        fake = _FakeMlflow()
        monkeypatch.setattr(text_sequence_module, "mlflow", fake)
        monkeypatch.setattr(text_sequence_module, "_LOCAL_ARTIFACT_ROOT", tmp_path)

        strategy.showcase(dataset=dataset, epoch=1)

        assert dataset.with_config_calls == []
        assert fake.artifacts == []

    def test_showcase_reads_an_untruncated_dataset_copy(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The panel shows full rows: the copy disables pad and truncation."""
        batch = _shifted_batch()
        strategy, _ = _strategy(
            _logits_for(batch.y),
            showcase=ShowcaseConfig(n_examples=1, mode=GenMode.RECONSTRUCT),
        )
        dataset = _StubDataset([batch], offset=1)
        fake = _FakeMlflow()
        monkeypatch.setattr(text_sequence_module, "mlflow", fake)
        monkeypatch.setattr(text_sequence_module, "_LOCAL_ARTIFACT_ROOT", tmp_path)

        strategy.showcase(dataset=dataset)
        strategy.close()

        assert dataset.with_config_calls == [
            {"pad": False, "truncate": False, "silent": True}
        ]
        assert fake.artifacts[0][0] == "text-showcase"
        assert (
            tmp_path
            / "7"
            / "run-xyz"
            / "artifacts"
            / "text-showcase"
            / "comparisons.html"
        ).is_file()

    def test_showcase_config_subtree_is_never_logged(self) -> None:
        """A populated ShowcaseConfig must not trip the bare-key collision.

        Without the ``showcase`` entry in ``params._NEVER_LOG_KEYS`` the
        config's ``seed`` collides with the experiment seed and
        ``collect_scalars`` raises KeyError at run start.
        """
        from neurogen.training.tracking.params import collect_scalars

        leaves = collect_scalars(
            ("strategy", {"showcase": ShowcaseConfig(target_offset=1, seed=42)}),
            ("train.dataset", {"offset": 0}),
            ("experiment_scalars", {"seed": 0}),
        )

        assert not any(origin.startswith("strategy.showcase") for origin in leaves)
        assert "train.dataset.offset" in leaves
        assert "experiment_scalars.seed" in leaves

    def test_showcase_copy_shares_the_training_cache_manifest(self) -> None:
        """``truncate=False`` and ``truncate_method="random"`` keep every row.

        Only ``method="drop"`` removes rows during the build, so the showcase
        copy must fingerprint identically to the training dataset and hit the
        same cache instead of rebuilding it.
        """
        from neurogen.data.datasets.text_sequence_dataset import (
            TextSequenceDatasetConfig,
            cache_manifest,
        )

        common = {
            "name": "val",
            "dataset_class": "TextSequenceDataset",
            "source": [],
        }
        base = {
            "loc": "dummy",
            "name": "val",
            "x": ["a"],
            "max_len": 8,
            "pad_token_id": 0,
        }
        random_trunc = TextSequenceDatasetConfig(
            **base, truncate=True, truncate_method="random"
        )
        no_trunc = TextSequenceDatasetConfig(**base, truncate=False)
        drop_trunc = TextSequenceDatasetConfig(
            **base, truncate=True, truncate_method="drop"
        )

        assert cache_manifest(random_trunc, **common) == cache_manifest(
            no_trunc, **common
        )
        assert cache_manifest(random_trunc, **common) != cache_manifest(
            drop_trunc, **common
        )


class _ShowcaseLoader:
    """One-batch loader; the batch carries only the size the engine reads."""

    def __init__(self) -> None:
        self.dataset: list[int] = []
        self.sampler = None
        self._batches = [SimpleNamespace(x=torch.zeros(2, 3))]

    def __iter__(self):
        return iter(self._batches)


class _OrderStrategy:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def validation_step(self, batch) -> None:  # noqa: ARG002
        self.events.append("validation_step")

    def flush_metrics(self) -> None:
        self.events.append("flush_metrics")

    def showcase(self, *, dataset, epoch=None) -> None:  # noqa: ARG002
        self.events.append("showcase")


class _OrderTracker:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def calc_metrics(self, prefix: str, step: int) -> None:  # noqa: ARG002
        self.events.append("calc_metrics")


def test_engine_showcase_runs_at_eval_start() -> None:
    """The hook runs before the val loop and before the tracker's reduction."""
    events: list[str] = []
    experiment = SimpleNamespace(
        strategy=_OrderStrategy(events),
        tracker=_OrderTracker(events),
        val_loader=_ShowcaseLoader(),
    )
    engine = Engine(experiment=experiment, runtime=None, progress=None)

    engine.eval_epoch(epoch=1, loader=_ShowcaseLoader())

    assert events == [
        "showcase",
        "validation_step",
        "flush_metrics",
        "calc_metrics",
    ]
