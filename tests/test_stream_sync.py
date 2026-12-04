"""Unit tests for ``BaseStrategy.stream_sync`` and its H2D stream wiring.

``stream_sync`` must wait the caller's stream on the strategy's H2D stream
only, instead of calling ``torch.cuda.synchronize`` (which drains the device).
"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from neurogen.config.numerics import NumericsConfig
import neurogen.training.strategies.base  # noqa: F401 — breaks circular import
from neurogen.training.strategies.base import BaseStrategy
from neurogen.training.strategies.text_sequence import TextSequenceStrategy


class _RecordingStream:
    """Records ``wait_stream`` targets; stands in for ``torch.cuda.Stream``."""

    def __init__(self) -> None:
        self.waited_on: list[object] = []

    def wait_stream(self, other: object) -> None:
        self.waited_on.append(other)


class _StubStrategy(BaseStrategy):
    """Concrete strategy that skips optimizer construction for the wiring test."""

    def configure_optimizers(self):  # type: ignore[override]
        return None, None

    def move_to_device(self, batch):  # type: ignore[override]
        return batch


def _strategy_with_stream(stream: object | None) -> TextSequenceStrategy:
    strategy = object.__new__(TextSequenceStrategy)
    strategy._cuda_stream = stream
    return strategy


def test_stream_sync_waits_current_stream_on_h2d_stream() -> None:
    h2d_stream = object()
    current = _RecordingStream()
    strategy = _strategy_with_stream(h2d_stream)

    with patch("torch.cuda.current_stream", return_value=current):
        strategy.stream_sync()

    assert current.waited_on == [h2d_stream]


def test_stream_sync_is_noop_without_cuda_stream() -> None:
    strategy = _strategy_with_stream(None)

    with patch("torch.cuda.current_stream") as current_stream:
        strategy.stream_sync()

    current_stream.assert_not_called()


def _stub_config(stream: object) -> SimpleNamespace:
    return SimpleNamespace(
        model=torch.nn.Linear(2, 2),
        loss_fn=torch.nn.MSELoss(),
        tracker=object(),
        device=torch.device("cpu"),
        stream=stream,
        accumulation_examples=1,
        examples_per_epoch=1,
        numerics=NumericsConfig(),
        nan_diagnostics=False,
        nan_max_rows=50,
    )


def test_init_stores_underlying_stream_from_stream_context() -> None:
    h2d_stream = object()
    config = _stub_config(torch.cuda.stream(h2d_stream))
    strategy = _StubStrategy(config)

    assert strategy._cuda_stream is h2d_stream
    assert strategy.numerics is config.numerics


def test_init_stores_none_for_nullcontext() -> None:
    strategy = _StubStrategy(_stub_config(nullcontext()))

    assert strategy._cuda_stream is None
