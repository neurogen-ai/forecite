from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn
    from torch.utils.data import DataLoader

    from neurogen.training.checkpointing import CheckpointProcessor
    from neurogen.training.strategies import Strategy
    from neurogen.training.tracking.base import MetricTracker


@dataclass(kw_only=True)
# Lazy-import invariant (docs/design/lazy-import-boundary.md): nothing may
# call typing.get_type_hints on this dataclass at runtime; heavy annotation
# names live behind TYPE_CHECKING and resolve only for static type checkers.
class Experiment[T_Batch]:
    """Fully material experiment configuration.

    Everything needed to reproduce a training/evaluation run lives here.
    Runtime concerns (device, dtype, compile flags) are injected by
    the caller and do not appear in this dataclass.
    """

    experiment_name: str
    seed: int | None = None
    model: nn.Module
    strategy: Strategy[T_Batch]
    tracker: MetricTracker
    train_loader: DataLoader[T_Batch]
    val_loader: DataLoader[T_Batch]
    checkpoints: CheckpointProcessor
    epochs: int
    eval_interval: int
    checkpoint_interval: int
    # Parameter counts captured at model construction (see
    # utils.param_count) so the train pipeline can log them as MLflow
    # params without recounting the model.
    param_counts: dict[str, int] | None = None
