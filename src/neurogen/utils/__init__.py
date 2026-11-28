"""Lazy re-export for the torch-carrying helper.

``utils.get_root_dir`` must stay stdlib/light (release 2.5.0 §3.1): the
loader imports it, and importing a submodule executes this package __init__,
so ``param_count`` (which imports torch) resolves lazily on first use
(docs/design/lazy-import-boundary.md).
"""

from typing import TYPE_CHECKING, Any

from .export_parquet import export_parquet
from .get_root_dir import get_root_dir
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
    "get_root_dir",
    "print_param_counts",
]


def __getattr__(name: str) -> Any:
    if name == "print_param_counts":
        from .param_count import print_param_counts

        return print_param_counts
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
