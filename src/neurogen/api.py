"""Public API hub for Neurogen.

The frozen 1.0 surface (plans/releases/1.0.0.md section 5.5) resolves on
first attribute access, so importing ``neurogen.api`` never pulls torch or
the other heavy dependencies. Several frozen names (``Strategy``,
``OptimizerSpec``, scheduler and checkpoint specs) live in torch-carrying
modules, which is exactly why the hub is lazy
(docs/design/lazy-import-boundary.md).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from neurogen.config.env import Env
    from neurogen.config.experiment import Experiment
    from neurogen.config.runtime import RunContext
    from neurogen.data.datasets.text_sequence_dataset import (
        TextSequenceDatasetConfig,
    )
    from neurogen.data.datasets.types import WindowedDataset
    from neurogen.data.formaters.base import Formater
    from neurogen.data.sources.base import DataSource
    from neurogen.training.checkpointing.base import (
        Checkpoint,
        CheckpointProcessor,
        CheckpointRef,
    )
    from neurogen.training.optimizers.specs import AdamWSpec, OptimizerSpec
    from neurogen.training.schedulers import (
        LRSchedulerSpec,
        WarmupCosineAnnealingSpec,
        WarmupCosineSpec,
    )
    from neurogen.training.strategies import Strategy, StrategyConfig
    from neurogen.training.tracking.base import MetricTracker

#: ``name -> (module, attribute)`` for the lazy re-export table.
_SYMBOLS: dict[str, tuple[str, str]] = {
    "AdamWSpec": ("neurogen.training.optimizers.specs", "AdamWSpec"),
    "Checkpoint": ("neurogen.training.checkpointing.base", "Checkpoint"),
    "CheckpointProcessor": (
        "neurogen.training.checkpointing.base",
        "CheckpointProcessor",
    ),
    "CheckpointRef": ("neurogen.training.checkpointing.base", "CheckpointRef"),
    "DataSource": ("neurogen.data.sources.base", "DataSource"),
    "Env": ("neurogen.config.env", "Env"),
    "Experiment": ("neurogen.config.experiment", "Experiment"),
    "Formater": ("neurogen.data.formaters.base", "Formater"),
    "LRSchedulerSpec": ("neurogen.training.schedulers", "LRSchedulerSpec"),
    "MetricTracker": ("neurogen.training.tracking.base", "MetricTracker"),
    "OptimizerSpec": ("neurogen.training.optimizers.specs", "OptimizerSpec"),
    "RunContext": ("neurogen.config.runtime", "RunContext"),
    "Strategy": ("neurogen.training.strategies", "Strategy"),
    "StrategyConfig": ("neurogen.training.strategies", "StrategyConfig"),
    "TextSequenceDatasetConfig": (
        "neurogen.data.datasets.text_sequence_dataset",
        "TextSequenceDatasetConfig",
    ),
    "WarmupCosineAnnealingSpec": (
        "neurogen.training.schedulers",
        "WarmupCosineAnnealingSpec",
    ),
    "WarmupCosineSpec": ("neurogen.training.schedulers", "WarmupCosineSpec"),
    "WindowedDataset": ("neurogen.data.datasets.types", "WindowedDataset"),
}

__all__ = sorted(_SYMBOLS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _SYMBOLS[name]
    except KeyError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from None
    import importlib

    return getattr(importlib.import_module(module_name), attribute)
