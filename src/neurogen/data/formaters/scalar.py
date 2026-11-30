"""Target formatters for scalar-label (classification/regression) datasets.

A formatter turns one raw target value from a source column into the ``y``
tensor the batch carries. It is a constructor argument of
``TextScalarDataset`` rather than a config field, because it runs per item
inside ``__getitem__`` and never shapes the cached frame. Formatters must be
picklable (module-level functions or frozen dataclasses), since the dataset is
served through persistent DataLoader workers and Modal dispatch.
"""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from .base import Formater


def cast_scalar_target(value: Any) -> Tensor:
    """Default formatter: wrap one raw label in a ``(1,)`` float tensor."""
    return torch.tensor([value], dtype=torch.float32)


@dataclass(frozen=True, kw_only=True)
class ThresholdTargetFormater(Formater[Any, Tensor]):
    """Binary target formatter: ``1.0`` when the raw label exceeds ``theta``.

    Replaces the old ``theta`` config field, which thresholded the target
    inside the dataset. It is a frozen dataclass so it stays picklable for
    DataLoader workers.
    """

    theta: float = 0.0

    def __call__(self, value: Any) -> Tensor:
        return torch.tensor([float(value) > self.theta], dtype=torch.float32)
