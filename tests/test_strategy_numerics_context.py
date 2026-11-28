"""BaseStrategy owns the numerics autocast context (commit 2 of 4).

Strategies wrap their precision-sensitive forward+loss region in
``numerics_context()``; the engine stays numerics-agnostic. These tests pin
the ``torch.autocast`` arguments the context produces without building a real
model or optimizer.
"""

from contextlib import nullcontext

import torch

import neurogen.training.strategies.base  # noqa: F401 — breaks circular import
from neurogen.config.numerics import NumericsConfig
from neurogen.training.strategies.base import BaseStrategy


class _StubStrategy(BaseStrategy):
    def configure_optimizers(self):  # type: ignore[override]
        return None, None

    def move_to_device(self, batch):  # type: ignore[override]
        return batch


class _RecordingAutocast:
    """Records ``torch.autocast`` calls and yields a no-op region."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def __call__(self, *args: object, **kwargs: object):
        self.calls.append((args, kwargs))
        return nullcontext()


def _strategy(numerics: NumericsConfig) -> _StubStrategy:
    strategy = object.__new__(_StubStrategy)
    strategy.numerics = numerics
    strategy.device = torch.device("cpu")
    return strategy


def test_numerics_context_disables_autocast_by_default(monkeypatch) -> None:
    recorder = _RecordingAutocast()
    monkeypatch.setattr(torch, "autocast", recorder)

    with _strategy(NumericsConfig()).numerics_context():
        pass

    assert recorder.calls == [(("cpu",), {"enabled": False})]


def test_numerics_context_autocasts_to_configured_dtype(monkeypatch) -> None:
    recorder = _RecordingAutocast()
    monkeypatch.setattr(torch, "autocast", recorder)

    numerics = NumericsConfig(autocast=True, autocast_dtype="bf16")
    with _strategy(numerics).numerics_context():
        pass

    assert recorder.calls == [(("cpu",), {"dtype": torch.bfloat16})]
