"""Runtime context injected by the CLI apps.

Runtime values describe *how* a run executes (device, compile flags, subsample)
and are intentionally separated from experiment-relevant configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True, kw_only=True)
# Lazy-import invariant (docs/design/lazy-import-boundary.md): nothing may
# call typing.get_type_hints on this dataclass at runtime; torch stays off
# this module's import path.
class RunContext:
    """Runtime-only concerns passed to ``Experiment.build``."""

    device: torch.device
    dtype: torch.dtype
    compile_mode: str = ""
    fullgraph: bool = False
    subsample: int | None = None
