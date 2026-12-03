"""ClassificationStrategy contract: raw logits only, selected loss called.

The strategy is task-agnostic. It must not apply sigmoid or softmax, must not
inspect the output width, and must never write a ``{prefix}_probs`` store. The
trackers own probability derivation from the stored logits.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from neurogen.config.numerics import NumericsConfig
from neurogen.data.datasets.types import TokenBatch
from neurogen.training.losses import (
    BinaryCrossEntropyLoss,
    CrossEntropyLoss,
    SequenceCrossEntropyLoss,
)
from neurogen.training.strategies.classification import ClassificationStrategy


class RecordingTracker:
    def __init__(self) -> None:
        self.feeds: list[tuple[tuple[torch.Tensor, ...], tuple[str, ...]]] = []

    def process_values(
        self, values: tuple[torch.Tensor, ...], store_names: tuple[str, ...]
    ) -> None:
        self.feeds.append((values, store_names))

    def feed_names(self) -> list[str]:
        return [names[0] for _, names in self.feeds]

    def log_metric(self, name: str, value: float, weight: int) -> None:  # noqa: ARG002
        return None

    def log_batch_metric(self, name: str, value: float, step: int) -> None:  # noqa: ARG002
        return None


class StubModel:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits

    def train(self) -> "StubModel":
        return self

    def eval(self) -> "StubModel":
        return self

    def forward(self, batch: TokenBatch) -> object:  # noqa: ARG002
        return SimpleNamespace(logits=self.logits)


class RecordingLoss:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, out: object, batch: TokenBatch) -> torch.Tensor:  # noqa: ARG002
        self.calls += 1
        assert out.logits.shape[0] == batch.y.shape[0]
        return torch.tensor(0.5, requires_grad=True)


def _make_strategy() -> tuple[ClassificationStrategy, RecordingTracker, RecordingLoss]:
    tracker = RecordingTracker()
    loss = RecordingLoss()
    strategy = object.__new__(ClassificationStrategy)
    strategy.numerics = NumericsConfig()
    strategy.model = StubModel(torch.zeros(2, 1))
    strategy.loss_fn = loss
    strategy.tracker = tracker
    strategy.device = torch.device("cpu")
    strategy.stream = nullcontext()
    strategy.stream_sync = lambda: None
    strategy.accumulation_steps = 2
    strategy.examples_per_epoch = 4
    strategy.epoch_i = 1
    strategy._batch_i = 0
    strategy._batch_steps_i = 0
    strategy._total_steps_i = 0
    return strategy, tracker, loss


def _make_batch() -> TokenBatch:
    return TokenBatch(
        id=torch.tensor([1.0, 2.0]),
        x=torch.zeros(2, 3, dtype=torch.long),
        y=torch.tensor([[0.0], [1.0]]),
        mask=torch.ones(2, 3, dtype=torch.bool),
        weight=None,
        date=None,
    )


def test_training_step_feeds_logits_only_and_calls_selected_loss() -> None:
    strategy, tracker, loss = _make_strategy()

    strategy.training_step(_make_batch())

    assert loss.calls == 1
    assert tracker.feed_names() == ["train_y", "train_ids", "train_logits"]
    assert "train_probs" not in tracker.feed_names()


def test_validation_step_feeds_logits_only_and_calls_selected_loss() -> None:
    strategy, tracker, loss = _make_strategy()

    strategy.validation_step(_make_batch())

    assert loss.calls == 1
    assert tracker.feed_names() == ["val_y", "val_ids", "val_logits"]
    assert "val_probs" not in tracker.feed_names()


def _loss_batch(
    y: torch.Tensor, *, weight: torch.Tensor | None = None
) -> TokenBatch:
    return TokenBatch(
        id=torch.arange(y.size(0)).float(),
        x=torch.zeros(y.size(0), 3, dtype=torch.long),
        y=y,
        mask=torch.ones(y.size(0), 3, dtype=torch.bool),
        weight=weight,
        date=None,
    )


def test_binary_cross_entropy_accepts_long_class_indices() -> None:
    loss_fn = BinaryCrossEntropyLoss(config=None)
    logits = torch.tensor([[2.0], [-2.0], [2.0]], requires_grad=True)
    batch = _loss_batch(torch.tensor([[1], [0], [1]], dtype=torch.long))

    loss = loss_fn(SimpleNamespace(logits=logits), batch)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_binary_cross_entropy_preserves_optional_weights() -> None:
    loss_fn = BinaryCrossEntropyLoss(config=None)
    logits = torch.tensor([[2.0], [-2.0]], requires_grad=True)
    batch = _loss_batch(
        torch.tensor([[1], [0]], dtype=torch.long),
        weight=torch.tensor([1.0, 0.5]),
    )

    loss = loss_fn(SimpleNamespace(logits=logits), batch)

    assert torch.isfinite(loss)


@pytest.mark.parametrize("dtype", [torch.long, torch.float32])
def test_binary_cross_entropy_accepts_multilabel_shapes(dtype: torch.dtype) -> None:
    """The separate multi-label path keeps its (B, K) logits and targets."""
    loss_fn = BinaryCrossEntropyLoss(config=None)
    logits = torch.randn(4, 3, requires_grad=True)
    targets = torch.tensor(
        [[0, 1, 1], [1, 0, 0], [1, 1, 0], [0, 0, 1]], dtype=dtype
    )
    batch = _loss_batch(targets)

    loss = loss_fn(SimpleNamespace(logits=logits), batch)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_binary_cross_entropy_rejects_target_shape_mismatch() -> None:
    loss_fn = BinaryCrossEntropyLoss(config=None)
    batch = _loss_batch(torch.tensor([[1], [0]], dtype=torch.long))

    with pytest.raises(ValueError, match="target element count"):
        loss_fn(SimpleNamespace(logits=torch.zeros(3, 1)), batch)


def test_cross_entropy_accepts_class_indices() -> None:
    loss_fn = CrossEntropyLoss(n_classes=3)
    logits = torch.randn(3, 3, requires_grad=True)
    batch = _loss_batch(torch.tensor([[0], [1], [2]], dtype=torch.long))

    loss = loss_fn(SimpleNamespace(logits=logits), batch)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_cross_entropy_rejects_token_level_logits() -> None:
    """Classification CE must not silently absorb the sequence T axis."""
    loss_fn = CrossEntropyLoss(n_classes=4, ignore_index=0)
    logits = torch.randn(2, 3, 4, requires_grad=True)
    targets = torch.tensor([[0, 1, 2], [3, 0, 1]], dtype=torch.long)
    batch = _loss_batch(targets)

    with pytest.raises(ValueError, match="SequenceCrossEntropyLoss"):
        loss_fn(SimpleNamespace(logits=logits), batch)


def test_sequence_cross_entropy_accepts_token_level_logits() -> None:
    """Sequence CE flattens (B, T, V) text logits to (B*T, V)."""
    loss_fn = SequenceCrossEntropyLoss(n_classes=4, ignore_index=0)
    logits = torch.randn(2, 3, 4, requires_grad=True)
    targets = torch.tensor([[0, 1, 2], [3, 0, 1]], dtype=torch.long)
    batch = _loss_batch(targets)

    loss = loss_fn(SimpleNamespace(logits=logits), batch)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_sequence_cross_entropy_rejects_classification_logits() -> None:
    loss_fn = SequenceCrossEntropyLoss(n_classes=3)
    batch = _loss_batch(torch.tensor([[0], [1], [2]], dtype=torch.long))

    with pytest.raises(ValueError, match="token logits"):
        loss_fn(SimpleNamespace(logits=torch.zeros(3, 3)), batch)


def test_sequence_cross_entropy_rejects_target_shape_mismatch() -> None:
    loss_fn = SequenceCrossEntropyLoss(n_classes=4, ignore_index=0)
    logits = torch.randn(2, 3, 4)
    batch = _loss_batch(torch.zeros(2, 2, dtype=torch.long))

    with pytest.raises(ValueError, match="targets must match"):
        loss_fn(SimpleNamespace(logits=logits), batch)


def test_cross_entropy_rejects_wrong_logit_width() -> None:
    loss_fn = CrossEntropyLoss(n_classes=3)
    batch = _loss_batch(torch.tensor([[0], [1], [2]], dtype=torch.long))

    with pytest.raises(ValueError, match="n_classes"):
        loss_fn(SimpleNamespace(logits=torch.zeros(3, 2)), batch)


def test_cross_entropy_rejects_target_count_mismatch() -> None:
    loss_fn = CrossEntropyLoss(n_classes=3)
    batch = _loss_batch(torch.tensor([[0], [1]], dtype=torch.long))

    with pytest.raises(ValueError, match="targets must have shape"):
        loss_fn(SimpleNamespace(logits=torch.zeros(3, 3)), batch)


def test_cross_entropy_rejects_float_targets() -> None:
    loss_fn = CrossEntropyLoss(n_classes=3)
    batch = _loss_batch(torch.tensor([[0.0], [1.0], [2.0]]))

    with pytest.raises(ValueError, match="integer class indices"):
        loss_fn(SimpleNamespace(logits=torch.zeros(3, 3)), batch)
