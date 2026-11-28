"""Lazy package root.

The PortionSampler and StratifiedClassSampler re-exports are deferred
behind a PEP 562 module ``__getattr__`` so importing ``data`` (or any
submodule such as ``data.preprocess.embed_registry``) does not execute
``samplers/*.py``, which import torch at module scope. See
docs/design/lazy-import-boundary.md.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .samplers.portion_sampler import PortionSampler
    from .samplers.stratified_class_sampler import StratifiedClassSampler

__all__ = ["PortionSampler", "StratifiedClassSampler"]


def __getattr__(name: str):
    if name == "PortionSampler":
        from .samplers.portion_sampler import PortionSampler

        return PortionSampler
    if name == "StratifiedClassSampler":
        from .samplers.stratified_class_sampler import StratifiedClassSampler

        return StratifiedClassSampler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
