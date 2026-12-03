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
        if output.logits.ndim < 1 or output.logits.size(-1) != self.n_classes:
            raise ValueError(
                "CrossEntropyLoss expects logits with a final dimension of "
                f"n_classes={self.n_classes}; got {tuple(output.logits.shape)}"
            )
        logits = output.logits.reshape(-1, self.n_classes).to(dtype=torch.float32)
        targets = batch.y.reshape(-1)
        if targets.numel() != logits.size(0):
            raise ValueError(
                "CrossEntropyLoss target count must match the flattened logits: "
                f"logits {tuple(output.logits.shape)}, targets {tuple(batch.y.shape)}"
            )
        if torch.is_floating_point(targets) or torch.is_complex(targets):
            raise ValueError(
                "CrossEntropyLoss targets must be integer class indices; "
                f"got {batch.y.dtype}"
            )

        loss = self._CELoss(
            logits,
            targets,
            # weight=self.weights,
            ignore_index=self.ignore_index,
        )
        return loss
