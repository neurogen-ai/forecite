"""Lazy package root.

The PortionSampler re-export is deferred behind a PEP 562 module
``__getattr__`` so importing ``data`` (or any submodule such as
``data.preprocess.embed_registry``) does not execute
``samplers/portion_sampler.py``, which imports torch at module scope. See
docs/design/lazy-import-boundary.md.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .samplers.portion_sampler import PortionSampler

__all__ = ["PortionSampler"]


def __getattr__(name: str):
    if name == "PortionSampler":
        from .samplers.portion_sampler import PortionSampler

        return PortionSampler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
