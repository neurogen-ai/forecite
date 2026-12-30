"""Target formatters for scalar and multi-value label datasets.

A formatter turns raw target values from the cached target column into the
``y`` tensor the batch carries. It is a constructor argument of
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


def cast_target(value: Any) -> Tensor:
    """Default formatter: return raw target values as a tensor.

    A scalar stays a 0-d tensor. A sequence or tensor keeps its shape, so a
    multi-column target arrives as a ``(n_targets,)`` tensor. The dtype
    follows ``torch.as_tensor``, so integer targets stay integer and float
    targets stay floating point. ``default_collate`` stacks 0-d targets into
    ``(B,)`` and sequence targets into ``(B, n_targets)``.
    """
    return torch.as_tensor(value)


def cast_scalar_target(value: Any) -> Tensor:
    """Legacy formatter: wrap one raw label in a ``(1,)`` float tensor."""
    return torch.tensor([value], dtype=torch.float32)


@dataclass(frozen=True, kw_only=True)
class ThresholdTargetFormater(Formater[Any, Tensor]):
    """Map continuous target values to ``torch.long`` class indices.

    Each element is thresholded independently. A scalar returns a 0-d class
    index, while a list or tensor returns the same shape with each value
    replaced by its class index. This lets a multi-column target produce one
    class index per target column.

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
        values = torch.as_tensor(value, dtype=torch.float32)
        boundaries = torch.as_tensor(
            self.thresholds, dtype=torch.float32, device=values.device
        )
        return torch.bucketize(values, boundaries, right=False).long()
