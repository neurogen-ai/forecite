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
except PackageNotFoundError as exc:
    raise ImportError(
        "neurogen is not installed: no distribution metadata was found. "
        "Install it with `pip install neurogen` (or `uv sync` in a checkout) "
        "before importing it."
    ) from exc

__all__ = ["__version__", *_API_ALL]


def __getattr__(name: str) -> Any:
    if name in _API_ALL:
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
