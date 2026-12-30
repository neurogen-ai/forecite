from typing import Protocol, override

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor, log, mean

from neurogen.utils import component


class Output(Protocol):
    prediction: Tensor
    sigma: Tensor  # variance to smooth loss by


class Batch(Protocol):
    y: Tensor


@component
class MAE(nn.L1Loss):
    def __init__(self, config):
        super().__init__()
        self.fn = nn.L1Loss()

    @override
    def forward(
        self,
        output: Output,
        batch: Batch,
    ) -> Tensor:
        prediction = output.prediction
        target = batch.y
        if target.numel() != prediction.numel():
            raise ValueError(
                "MAE target element count must match prediction: "
                f"prediction {tuple(prediction.shape)}, target {tuple(target.shape)}"
            )
        return self.fn(prediction, target.reshape(prediction.shape))
