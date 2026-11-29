"""Neurogen: forecast outcomes from text corpora over time.

The package root imports nothing heavy. Public names resolve through a
PEP 562 :func:`__getattr__` that delegates to :mod:`neurogen.api`, so
``import neurogen`` and ``import neurogen.cli`` stay free of torch,
transformers, mlflow, seaborn, and sklearn
(docs/design/lazy-import-boundary.md).
"""

from importlib.metadata import PackageNotFoundError, version
from typing import Any

from .api import __all__ as _API_ALL

try:
    __version__ = version("neurogen")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0.2.0"

__all__ = ["__version__", *_API_ALL]


def __getattr__(name: str) -> Any:
    if name in _API_ALL:
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
