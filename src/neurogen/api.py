"""Public API hub for Neurogen.

The frozen 0.1 surface (plans/releases/archive/0.1.md section 5.5) resolves on
first attribute access, so importing ``neurogen.api`` never pulls torch or
the other heavy dependencies. Several frozen names (``Strategy``,
``OptimizerSpec``, scheduler and checkpoint specs) live in torch-carrying
modules, which is exactly why the hub is lazy
(docs/design/lazy-import-boundary.md).

Contracts
=========

*CLI contract*: the console script ``neurogen`` (and ``python -m neurogen``)
exposes ``init``, ``train``, ``eval``, ``tune``, ``preprocess``, ``describe``,
``engineer``, ``cache`` and ``deploy``. The root accepts ``--experiment/-e`` and
``--project``; a subcommand's experiment resolves to the same
``ExperimentRef`` regardless of the accepted form.

*Experiment-module contract*: a module selected with ``-e`` provides a
module-level ``experiment_name: str`` and a callable
``build(runtime, env) -> Experiment`` (:data:`ExperimentBuilder`). The name may
be assigned in the experiment file or imported from its instance config. The
loader validates both members before calling ``build``
(:func:`neurogen.config.loader.load_experiment`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import TypeAlias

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

    #: The experiment-module entry point: ``build(runtime, env) -> Experiment``.
    ExperimentBuilder: TypeAlias = Callable[[RunContext, Env], Experiment[Any]]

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

__all__ = [*sorted(_SYMBOLS), "ExperimentBuilder"]


def __getattr__(name: str) -> Any:
    if name == "ExperimentBuilder":
        # The experiment-module contract: ``build(runtime, env) -> Experiment``.
        from collections.abc import Callable

        from neurogen.config.env import Env
        from neurogen.config.experiment import Experiment
        from neurogen.config.runtime import RunContext

        return Callable[[RunContext, Env], Experiment[Any]]
    try:
        module_name, attribute = _SYMBOLS[name]
    except KeyError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from None
    import importlib

    return getattr(importlib.import_module(module_name), attribute)
