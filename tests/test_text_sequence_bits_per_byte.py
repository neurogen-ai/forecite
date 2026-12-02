"""Bits-per-byte metric in ``TextSequenceStrategy``.

The numerator is a sum-reduced cross entropy over text tokens only (BOS/EOS/
PAD excluded); the denominator is the UTF-8 byte count of those same tokens,
from a per-token byte table built once from the tokenizer. These tests drive
``_log_text_metrics`` directly with a recording tracker stub.
"""

from __future__ import annotations

import math
from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F

import neurogen.training.strategies.base  # noqa: F401 — breaks circular import
from neurogen.config.numerics import NumericsConfig
from neurogen.data.datasets.text_sequence_dataset import (
    _build_bytes_per_token,
    _is_byte_level_tokenizer,
)
from neurogen.data.datasets.types import TextSequenceBatch
from neurogen.data.tokenisers import load_tokenizer
from neurogen.training.strategies.text_sequence import (
    TextSequenceStrategy,
    _MetricCrossEntropy,
    _validate_loss_config,
)


class _RecordingTracker:
    def __init__(self) -> None:
        self.metrics: dict[str, tuple[float, int]] = {}

    def log_metric(self, name: str, value: float, weight: int) -> None:
        self.metrics[name] = (value, weight)

    def buffer_predictions(self, *, prefix: str, preds, targets) -> None:  # noqa: ARG002
        return None


class _StubModel:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _Out:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


def _make_strategy(
    *,
    special_ids: list[int],
    byte_lengths: list[int],
    ignore_index: int,
    logits: torch.Tensor,
) -> tuple[TextSequenceStrategy, _RecordingTracker]:
    """Strategy stub carrying only the state ``_log_text_metrics`` touches."""
    strategy = object.__new__(TextSequenceStrategy)
    tracker = _RecordingTracker()
    strategy.numerics = NumericsConfig()
    strategy.model = _StubModel(logits)
    strategy.tracker = tracker
    strategy.device = torch.device("cpu")
    strategy.stream = nullcontext()
    strategy.stream_sync = lambda: None
    strategy.dataset_offset = None
    strategy._metric_ce = _MetricCrossEntropy(ignore_index=ignore_index)
    strategy._special_token_ids = torch.tensor(special_ids, dtype=torch.long)
    return strategy, tracker


def _make_batch(
    y: torch.Tensor, target_mask: torch.Tensor, *, n_bytes: int = 4
) -> TextSequenceBatch:
    return TextSequenceBatch(
        id=torch.zeros(y.shape[0]),
        x=y.clone(),
        y=y,
        mask=target_mask.clone(),
        target_mask=target_mask,
        n_bytes=torch.tensor(n_bytes, dtype=torch.long),
    )


def _nll(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-position negative log likelihood, independent of the metric CE."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)


# --- byte table -----------------------------------------------------------


def test_byte_level_table_counts_one_byte_per_byte_token() -> None:
    tokenizer = load_tokenizer("builtin:single_byte_level")

    table = _build_bytes_per_token(tokenizer, byte_level=True)

    assert table.shape[0] == 259
    assert torch.all(table[:256] == 1)
    # BOS=256, EOS=257, PAD=258 carry no text bytes.
    assert torch.all(table[256:] == 0)


def test_general_table_decodes_each_token_to_utf8_length() -> None:
    class _StubTokenizer:
        all_special_ids = [3]

        def __len__(self) -> int:
            return 4

        def convert_ids_to_tokens(self, token_id: int):
            return {0: "ab", 1: "é", 2: None, 3: "<s>"}[token_id]

        def convert_tokens_to_string(self, tokens):
            return "".join(t for t in tokens if t is not None)

    table = _build_bytes_per_token(_StubTokenizer(), byte_level=False)

    # "ab" = 2 bytes, "é" = 2 bytes, a None token and the special id = 0.
    assert table.tolist() == [2, 2, 0, 0]


def test_is_byte_level_tokenizer_matches_both_builtin_aliases() -> None:
    assert _is_byte_level_tokenizer("builtin:single_byte_level")
    assert _is_byte_level_tokenizer("single_byte_level")
    assert not _is_byte_level_tokenizer("openai/gpt-oss-120b")


# --- bits per byte --------------------------------------------------------


def test_bits_per_byte_equals_summed_nll_over_bytes() -> None:
    # Token 3 is EOS, token 4 is PAD; text tokens 0,1,2 are 1,2,1 bytes.
    special_ids = [3, 4]
    byte_lengths = [1, 2, 1, 0, 0]
    y = torch.tensor([[0, 1, 3, 2, 4]])
    target_mask = torch.tensor([[True, True, True, True, False]])
    torch.manual_seed(0)
    logits = torch.randn(1, 5, 5)

    strategy, tracker = _make_strategy(
        special_ids=special_ids,
        byte_lengths=byte_lengths,
        ignore_index=4,
        logits=logits,
    )

    strategy._log_text_metrics("val", _Out(logits), _make_batch(y, target_mask), 0.5)

    text = target_mask & ~torch.isin(y, torch.tensor(special_ids))
    n_bytes = sum(byte_lengths[t] for t in y[text].tolist())
    expected = _nll(logits, y)[text].sum().item() / (n_bytes * math.log(2))

    value, weight = tracker.metrics["val_bits_per_byte"]
    assert weight == n_bytes == 4
    assert value == pytest.approx(expected)


def test_special_token_ce_does_not_affect_bits_per_byte() -> None:
    """EOS is excluded from both the numerator and the byte denominator."""
    special_ids = [3, 4]
    byte_lengths = [1, 2, 1, 0, 0]
    y = torch.tensor([[0, 1, 3, 2, 4]])
    target_mask = torch.tensor([[True, True, True, True, False]])
    torch.manual_seed(1)
    logits = torch.randn(1, 5, 5)

    strategy, tracker = _make_strategy(
        special_ids=special_ids,
        byte_lengths=byte_lengths,
        ignore_index=4,
        logits=logits,
    )
    strategy._log_text_metrics("val", _Out(logits), _make_batch(y, target_mask), 0.5)
    baseline = tracker.metrics["val_bits_per_byte"]

    # Make EOS maximally wrong; its CE must leave BPB untouched.
    hostile = logits.clone()
    hostile[0, 2, :] = -10.0
    hostile[0, 2, 0] = 10.0
    strategy.model.logits = hostile
    strategy._log_text_metrics("val", _Out(hostile), _make_batch(y, target_mask), 0.5)
    after = tracker.metrics["val_bits_per_byte"]

    assert after == baseline


def test_pad_positions_are_excluded_from_bits_per_byte() -> None:
    special_ids = [3, 4]
    byte_lengths = [1, 2, 1, 0, 0]
    y = torch.tensor([[0, 1, 4, 2, 4]])
    target_mask = torch.tensor([[True, True, False, True, False]])
    torch.manual_seed(2)
    logits = torch.randn(1, 5, 5)

    strategy, tracker = _make_strategy(
        special_ids=special_ids,
        byte_lengths=byte_lengths,
        ignore_index=4,
        logits=logits,
    )
    strategy._log_text_metrics("val", _Out(logits), _make_batch(y, target_mask), 0.5)
    baseline = tracker.metrics["val_bits_per_byte"]

    # A hostile prediction at the masked-out pad position must not count.
    hostile = logits.clone()
    hostile[0, 2, :] = -10.0
    hostile[0, 2, 0] = 10.0
    strategy._log_text_metrics("val", _Out(hostile), _make_batch(y, target_mask), 0.5)

    assert tracker.metrics["val_bits_per_byte"] == baseline


def test_bits_per_byte_skipped_without_text_bytes() -> None:
    """An all-special target has no bytes: no division by zero, no metric."""
    y = torch.tensor([[4, 3, 4]])
    target_mask = torch.tensor([[True, True, False]])
    logits = torch.randn(1, 3, 5)

    strategy, tracker = _make_strategy(
        special_ids=[3, 4],
        byte_lengths=[1, 2, 1, 0, 0],
        ignore_index=4,
        logits=logits,
    )

    strategy._log_text_metrics(
        "val", _Out(logits), _make_batch(y, target_mask, n_bytes=0), 0.5
    )

    assert "val_bits_per_byte" not in tracker.metrics


def test_bits_per_byte_skipped_when_batch_has_no_byte_count() -> None:
    """A batch without ``n_bytes`` (older or tokenizer-less data) logs nothing."""
    y = torch.tensor([[0, 1, 2]])
    target_mask = torch.tensor([[True, True, True]])
    logits = torch.randn(1, 3, 5)

    strategy, tracker = _make_strategy(
        special_ids=[3, 4],
        byte_lengths=[1, 2, 1, 0, 0],
        ignore_index=4,
        logits=logits,
    )
    batch = TextSequenceBatch(
        id=torch.zeros(1),
        x=y.clone(),
        y=y,
        mask=target_mask.clone(),
        target_mask=target_mask,
    )

    strategy._log_text_metrics("val", _Out(logits), batch, 0.5)

    assert "val_bits_per_byte" not in tracker.metrics


# --- constructor guards ---------------------------------------------------


class _GuardLoss:
    def __init__(self, reduction: str, ignore_index: int | None) -> None:
        self.reduction = reduction
        self.ignore_index = ignore_index


class _GuardTokenizer:
    pad_token_id = 3


def test_validate_loss_config_accepts_mean_loss_ignoring_pad() -> None:
    _validate_loss_config(_GuardLoss("mean", 3), _GuardTokenizer())


def test_validate_loss_config_defaults_missing_reduction_to_mean() -> None:
    class _NoReduction:
        ignore_index = 3

    _validate_loss_config(_NoReduction(), _GuardTokenizer())


def test_validate_loss_config_rejects_non_mean_reduction() -> None:
    with pytest.raises(ValueError, match="mean-reduced"):
        _validate_loss_config(_GuardLoss("sum", 3), _GuardTokenizer())


def test_validate_loss_config_rejects_mismatched_ignore_index() -> None:
    with pytest.raises(ValueError, match="pad id"):
        _validate_loss_config(_GuardLoss("mean", 2), _GuardTokenizer())
