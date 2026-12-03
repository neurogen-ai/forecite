from typing import Protocol, override

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from neurogen.utils import component


class CEBatch(Protocol):
    y: Tensor
    weight: Tensor


class CEOutput(Protocol):
    logits: Tensor


@component
class CrossEntropyLoss(nn.CrossEntropyLoss):
    def __init__(
        self,
        n_classes: int,
        weights: Tensor | None = None,
        ignore_index: int | None = None,
    ):
        super_args = {}
        if ignore_index is not None:
            super_args["ignore_index"] = ignore_index
        super().__init__(**super_args)
        self.n_classes = n_classes
        self._CELoss = F.cross_entropy
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if weights is not None:
            self.weights = weights.to(self.device)
        else:
            self.weights = None

    @override
    def __call__(self, output: CEOutput, batch: CEBatch) -> Tensor:
        """Apply CE to classification logits shaped ``(B, n_classes)``."""
        if output.logits.ndim != 2 or output.logits.size(-1) != self.n_classes:
            raise ValueError(
                "CrossEntropyLoss expects classification logits shaped "
                f"(B, n_classes={self.n_classes}); got "
                f"{tuple(output.logits.shape)}. Use SequenceCrossEntropyLoss "
                "for (B, T, n_classes) token logits."
            )

        targets = batch.y
        if targets.ndim == 2 and targets.size(-1) == 1:
            targets = targets.squeeze(-1)
        if targets.ndim != 1 or targets.size(0) != output.logits.size(0):
            raise ValueError(
                "CrossEntropyLoss targets must have shape (B,) or (B, 1): "
                f"logits {tuple(output.logits.shape)}, targets "
                f"{tuple(batch.y.shape)}"
            )
        if torch.is_floating_point(targets) or torch.is_complex(targets):
            raise ValueError(
                "CrossEntropyLoss targets must be integer class indices; "
                f"got {batch.y.dtype}"
            )

        loss = self._CELoss(
            output.logits.to(dtype=torch.float32),
            targets,
            # weight=self.weights,
            ignore_index=self.ignore_index,
        )
        return loss
