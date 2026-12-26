from typing import override

import torch
from torch import Tensor

from neurogen.utils import component

from .cross_entropy import CEBatch, CEOutput, CrossEntropyLoss


@component
class SequenceCrossEntropyLoss(CrossEntropyLoss):
    """Cross entropy for sequence logits shaped ``(B, T, n_classes)``.

    ``CrossEntropyLoss`` owns classification logits shaped ``(B, n_classes)``.
    This wrapper owns the extra token axis used by text-to-text sequence
    training and flattens ``B`` and ``T`` only to call the shared CE kernel.
    Targets must be integer class indices shaped ``(B, T)``.
    """

    @override
    def __call__(self, output: CEOutput, batch: CEBatch) -> Tensor:
        logits = output.logits
        targets = batch.y
        if logits.ndim != 3 or logits.size(-1) != self.n_classes:
            raise ValueError(
                "SequenceCrossEntropyLoss expects token logits shaped "
                f"(B, T, n_classes={self.n_classes}); got "
                f"{tuple(logits.shape)}"
            )
        if targets.shape != logits.shape[:-1]:
            raise ValueError(
                "SequenceCrossEntropyLoss targets must match the token logits "
                f"shape {tuple(logits.shape[:-1])}; got {tuple(targets.shape)}"
            )
        if torch.is_floating_point(targets) or torch.is_complex(targets):
            raise ValueError(
                "SequenceCrossEntropyLoss targets must be integer class "
                f"indices; got {batch.y.dtype}"
            )

        flat_logits = logits.reshape(-1, self.n_classes).to(dtype=torch.float32)
        return self._CELoss(
            flat_logits,
            targets.reshape(-1),
            weight=self._weight_for(flat_logits),
            ignore_index=self.ignore_index,
        )
