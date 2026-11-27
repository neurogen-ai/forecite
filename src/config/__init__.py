"""Lazy re-exports: heavy config classes resolve on first attribute access.

The package root must stay torch-free on the CLI import path
(docs/design/lazy-import-boundary.md); importing config.loader executes this
__init__, which previously pulled torch via the eager Experiment re-export.
"""

from typing import TYPE_CHECKING, Any

from .loader import (
    available_experiments,
    load_experiment,
    load_experiment_from_path,
    resolve_experiment_name,
)

if TYPE_CHECKING:
    from .experiment import Experiment
    from .numerics import NumericsConfig
    from .runtime import RunContext

__all__ = [
    "Experiment",
    "NumericsConfig",
    "RunContext",
    "available_experiments",
    "load_experiment",
    "load_experiment_from_path",
    "resolve_experiment_name",
]


def __getattr__(name: str) -> Any:
    if name == "Experiment":
        from .experiment import Experiment

        return Experiment
    if name == "NumericsConfig":
        from .numerics import NumericsConfig

        return NumericsConfig
    if name == "RunContext":
        from .runtime import RunContext

        return RunContext
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
