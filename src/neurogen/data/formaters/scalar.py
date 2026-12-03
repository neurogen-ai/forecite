"""Target formatters for scalar-label (classification/regression) datasets.

A formatter turns one raw target value from a source column into the ``y``
tensor the batch carries. It is a constructor argument of
``TextScalarDataset`` rather than a config field, because it runs per item
inside ``__getitem__`` and never shapes the cached frame. Formatters must be
picklable (module-level functions or frozen dataclasses), since the dataset is
served through persistent DataLoader workers and Modal dispatch.
"""

import math
from collections.abc import Sequence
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
    """Map a continuous target to a ``(1,)`` ``torch.long`` class index.

    ``thresholds`` are the inner boundaries between adjacent classes, so the
    class count is ``len(thresholds) + 1``. Binary classification is a single
    boundary, for example ``ThresholdTargetFormater(thresholds=[0.5])``.
    A value equal to a boundary stays in the lower class, matching the old
    ``value > theta`` rule.

    The boundaries are normalised to a tuple so the frozen field stays
    immutable and hashable and a caller cannot mutate the configured classes
    after construction. Lists were already picklable. The boundaries must be
    finite and strictly increasing; an empty list is rejected because it has
    no meaningful class split.
    """

    thresholds: Sequence[float]

    def __post_init__(self) -> None:
        thresholds = tuple(float(value) for value in self.thresholds)
        if not thresholds:
            raise ValueError("thresholds must contain at least one boundary")
        for value in thresholds:
            if not math.isfinite(value):
                raise ValueError(f"thresholds must be finite, got {value!r}")
        for previous, value in zip(thresholds, thresholds[1:]):
            if value <= previous:
                raise ValueError(
                    "thresholds must be strictly increasing, got "
                    f"{thresholds!r}"
                )
        object.__setattr__(self, "thresholds", thresholds)

    def __call__(self, value: Any) -> Tensor:
        boundaries = torch.tensor(self.thresholds, dtype=torch.float32)
        return torch.bucketize(
            torch.tensor([float(value)], dtype=torch.float32),
            boundaries,
            right=False,
        ).long()
