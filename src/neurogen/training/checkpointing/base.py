from pathlib import Path
from typing import Any, NamedTuple, Protocol, runtime_checkable

import torch
from torch import Tensor


class Checkpoint(NamedTuple):
    """Dict-style checkpoint (E2).  No backwards compatibility with old
    model-only checkpoints (I3).

    ``rng`` carries the main-process RNG state captured at save time
    (``checkpointing/rng.py``). It is optional so checkpoints written before
    the field existed still load; those resume from the base seed.
    """

    model: dict[str, Tensor]
    optimizer: dict[str, Any] | None
    scheduler: dict[str, Any] | None
    epoch: int
    rng: dict[str, Any] | None = None


class CheckpointRef(NamedTuple):
    run_id: str
    epoch: int


def get_filesize(path: Path) -> int:
    """Return the size in bytes of the checkpoint file at ``path``.

    This is the shared on-disk implementation for local checkpoint
    processors; each local class assigns it as the ``get_filesize`` method so
    they all report sizes the same way.  Processors that persist to remote
    storage (Modal volumes, S3-style object stores, ...) can override the
    method with logic that fits their backend, because the canonical artifact
    may not be a local file, may need a network round-trip to measure, or may
    not expose a byte size at all.
    """
    return path.stat().st_size


@runtime_checkable
class CheckpointProcessor(Protocol):
    """Persistence strategy for :class:`Checkpoint` dicts."""

    def save(self, *, state: Checkpoint, run_id: str) -> str: ...

    def load(self, *, ref: CheckpointRef, map_location: torch.device) -> Checkpoint: ...

    def get_filesize(self, path: Path) -> int:
        """Return the size in bytes of the checkpoint saved at ``path``."""
        ...


@runtime_checkable
class ExperimentFileStore(Protocol):
    """Mixin-like protocol for processors that also handle experiment-file
    artifacts (B4/E5/J1)."""

    def save_experiment_file(self, *, path: Path) -> None: ...

    def experiment_file_exists(self, *, run_id: str) -> bool: ...

    def download_experiment_file(self, *, run_id: str, dest: Path) -> Path: ...
