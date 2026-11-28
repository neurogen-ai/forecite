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
        loss = self._CELoss(
            output.logits.view(-1, output.logits.size(-1)).to(dtype=torch.float32),
            batch.y.view(-1),
            # weight=self.weights,
            ignore_index=self.ignore_index,
        )
        return loss
