from typing import Protocol, override

from torch import Tensor
from torch.nn import Module
from torch.nn.functional import binary_cross_entropy_with_logits

from neurogen.data.datasets.types import TokenBatch

from neurogen.utils import component

from .loss_protocol import LossFn


class BCEOutput(Protocol):
    """Logits-only contract (sub-plan 1.4.3). The loss applies the sigmoid
    internally via ``binary_cross_entropy_with_logits``, which is numerically
    stabler than sigmoid followed by plain BCE.
    """

    logits: Tensor


@component
class BinaryCrossEntropyLoss(Module, LossFn[TokenBatch, BCEOutput]):
    def __init__(self, config):
        super().__init__()

    @staticmethod
    def _validate_shapes(logits: Tensor, targets: Tensor, weight: Tensor | None) -> None:
        """Reject scalar logits and mismatched target or weight counts.

        Binary logits are ``(B,)`` or ``(B, 1)`` and multi-label logits are
        ``(B, K)``. Targets may be ``(B,)``, ``(B, 1)``, or ``(B, K)``; the
        loss flattens both sides to one target per logit element.
        """
        if logits.ndim < 1:
            raise ValueError(
                "BinaryCrossEntropyLoss expects logits with at least one "
                f"dimension; got {tuple(logits.shape)}"
            )
        if targets.numel() != logits.numel():
            raise ValueError(
                "BinaryCrossEntropyLoss target element count must match logits: "
                f"logits {tuple(logits.shape)}, targets {tuple(targets.shape)}"
            )
        if weight is not None and weight.numel() != logits.numel():
            raise ValueError(
                "BinaryCrossEntropyLoss weight element count must match logits: "
                f"logits {tuple(logits.shape)}, weight {tuple(weight.shape)}"
            )

    @override
    def __call__(self, output: BCEOutput, batch: TokenBatch) -> Tensor:
        # Optional weight (sub-plan 1.4.6): datasets emit None when unused.
        weight = batch.weight
        labels = batch.y.reshape(-1).float()
        self._validate_shapes(output.logits, labels, weight)
        return binary_cross_entropy_with_logits(
            input=output.logits.reshape(-1),
            target=labels,
            weight=weight.reshape(-1).float() if weight is not None else None,
        )
