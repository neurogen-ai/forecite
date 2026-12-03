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
        """Reject non-binary logits and mismatched target or weight shapes."""
        if logits.ndim == 0 or logits.ndim > 2:
            raise ValueError(
                "BinaryCrossEntropyLoss expects logits shaped (B,) or (B, 1); "
                f"got {tuple(logits.shape)}"
            )
        if logits.ndim == 2 and logits.size(-1) != 1:
            raise ValueError(
                "BinaryCrossEntropyLoss expects a single logit per example; "
                f"got {tuple(logits.shape)}"
            )
        if targets.numel() != logits.numel():
            raise ValueError(
                "BinaryCrossEntropyLoss target shape must match logits: "
                f"logits {tuple(logits.shape)}, targets {tuple(targets.shape)}"
            )
        if weight is not None and weight.numel() != targets.numel():
            raise ValueError(
                "BinaryCrossEntropyLoss weight shape must match targets: "
                f"targets {tuple(targets.shape)}, weight {tuple(weight.shape)}"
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
