"""Lazy re-export for the torch-carrying helper.

Importing a submodule executes this package __init__, so ``param_count``
(which imports torch) resolves lazily on first use
(docs/design/lazy-import-boundary.md). Project discovery lives in
:mod:`neurogen.project`, which owns the config-root walk that ``get_root_dir``
used to provide (plans/releases/archive/0.1.md section 7.3).
"""

from typing import TYPE_CHECKING, Any

from .export_parquet import export_parquet
from .import_all_local import import_all_local
from .logging import setup_logger
from .registry import component

if TYPE_CHECKING:
    from .param_count import print_param_counts

__all__ = [
    "component",
    "setup_logger",
    "export_parquet",
    "import_all_local",
    "print_param_counts",
]


def __getattr__(name: str) -> Any:
    if name == "print_param_counts":
        from .param_count import print_param_counts

        return print_param_counts
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
