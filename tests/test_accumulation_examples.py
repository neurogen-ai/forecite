"""Tests for deriving accumulation steps from accumulation examples."""

from __future__ import annotations

import logging

import pytest

from neurogen.training.strategies.base import BaseStrategy


class _StubStrategy(BaseStrategy):
    def configure_optimizers(self):  # type: ignore[override]
        return None, None

    def move_to_device(self, batch):  # type: ignore[override]
        return batch


def _strategy(accumulation_examples: int) -> _StubStrategy:
    strategy = object.__new__(_StubStrategy)
    strategy.accumulation_examples = accumulation_examples
    return strategy


def test_set_batch_size_divides_examples_by_the_batch_size() -> None:
    strategy = _strategy(32)
    strategy.set_batch_size(8)
    assert strategy.accumulation_steps == 4


def test_set_batch_size_floors_a_partial_division(
    caplog: pytest.LogCaptureFixture,
) -> None:
    strategy = _strategy(10)
    with caplog.at_level(logging.WARNING):
        strategy.set_batch_size(4)
    assert strategy.accumulation_steps == 2
    assert "not divisible" in caplog.text


def test_set_batch_size_never_returns_zero(
    caplog: pytest.LogCaptureFixture,
) -> None:
    strategy = _strategy(4)
    with caplog.at_level(logging.WARNING):
        strategy.set_batch_size(8)
    assert strategy.accumulation_steps == 1
    assert "not divisible" not in caplog.text


def test_set_batch_size_rejects_a_non_positive_batch_size() -> None:
    strategy = _strategy(8)
    with pytest.raises(ValueError, match="must be positive"):
        strategy.set_batch_size(0)
