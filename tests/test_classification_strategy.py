"""Losses validate logits, targets, and class-index dtypes."""

from types import SimpleNamespace

import pytest
import torch

from neurogen.data.datasets.types import TokenBatch
from neurogen.training.losses import (
    BinaryCrossEntropyLoss,
    CrossEntropyLoss,
)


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


def test_binary_cross_entropy_rejects_multi_logit_outputs() -> None:
    loss_fn = BinaryCrossEntropyLoss(config=None)
    batch = _loss_batch(torch.tensor([[1], [0], [1]], dtype=torch.long))

    with pytest.raises(ValueError, match="single logit"):
        loss_fn(SimpleNamespace(logits=torch.zeros(3, 2)), batch)


def test_binary_cross_entropy_rejects_target_shape_mismatch() -> None:
    loss_fn = BinaryCrossEntropyLoss(config=None)
    batch = _loss_batch(torch.tensor([[1], [0]], dtype=torch.long))

    with pytest.raises(ValueError, match="target shape"):
        loss_fn(SimpleNamespace(logits=torch.zeros(3, 1)), batch)


def test_cross_entropy_accepts_class_indices() -> None:
    loss_fn = CrossEntropyLoss(n_classes=3)
    logits = torch.randn(3, 3, requires_grad=True)
    batch = _loss_batch(torch.tensor([[0], [1], [2]], dtype=torch.long))

    loss = loss_fn(SimpleNamespace(logits=logits), batch)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_cross_entropy_rejects_wrong_logit_width() -> None:
    loss_fn = CrossEntropyLoss(n_classes=3)
    batch = _loss_batch(torch.tensor([[0], [1], [2]], dtype=torch.long))

    with pytest.raises(ValueError, match="n_classes"):
        loss_fn(SimpleNamespace(logits=torch.zeros(3, 2)), batch)


def test_cross_entropy_rejects_target_count_mismatch() -> None:
    loss_fn = CrossEntropyLoss(n_classes=3)
    batch = _loss_batch(torch.tensor([[0], [1]], dtype=torch.long))

    with pytest.raises(ValueError, match="target count"):
        loss_fn(SimpleNamespace(logits=torch.zeros(3, 3)), batch)


def test_cross_entropy_rejects_float_targets() -> None:
    loss_fn = CrossEntropyLoss(n_classes=3)
    batch = _loss_batch(torch.tensor([[0.0], [1.0], [2.0]]))

    with pytest.raises(ValueError, match="integer class indices"):
        loss_fn(SimpleNamespace(logits=torch.zeros(3, 3)), batch)
