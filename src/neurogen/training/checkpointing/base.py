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


class ArtifactNotFoundError(FileNotFoundError):
    """The requested checkpoint or named artifact does not exist.

    Artifact processors raise this for a genuine missing object only. Backend
    failures (authentication, transport, server errors) propagate unchanged so
    a composite reader can distinguish "not here" from "this read failed".
    """


def get_filesize(path: Path) -> int:
    """Return the size in bytes of the checkpoint file at ``path``.

    This is the shared on-disk implementation for local artifact processors;
    each local class assigns it as the ``get_filesize`` method so they all
    report sizes the same way.  Processors that persist to remote storage
    (Modal volumes, S3-style object stores, ...) can override the method with
    logic that fits their backend, because the canonical artifact may not be a
    local file, may need a network round-trip to measure, or may not expose a
    byte size at all.
    """
    return path.stat().st_size


@runtime_checkable
class ArtifactProcessor(Protocol):
    """Persistence strategy for checkpoints and small named artifacts.

    ``save`` and ``save_artifact`` return the accepting backend's locator, or
    ``None`` when this processor declines the object (for example an MLflow
    processor refusing a checkpoint above its byte limit). A composite writer
    fans a write out to every child that accepts it, so ``None`` is a decline,
    not an error.
    """

    def save(
        self, *, state: Checkpoint, run_id: str, experiment_id: str
    ) -> str | None:
        """Persist a checkpoint and return its locator, or ``None`` to decline."""
        ...

    def load(
        self, *, ref: CheckpointRef, map_location: torch.device
    ) -> Checkpoint:
        """Load a checkpoint or raise :class:`ArtifactNotFoundError`."""
        ...

    def save_artifact(
        self,
        *,
        path: Path,
        name: str,
        run_id: str,
        experiment_id: str,
    ) -> str | None:
        """Persist ``path`` under the stable artifact ``name``.

        Returns the accepting backend's locator, or ``None`` to decline.
        """
        ...

    def artifact_exists(
        self, *, name: str, run_id: str, experiment_id: str
    ) -> bool:
        """True when the named artifact exists for ``run_id``."""
        ...

    def download_artifact(
        self,
        *,
        name: str,
        run_id: str,
        experiment_id: str,
        dest: Path,
    ) -> Path:
        """Download a named artifact into ``dest`` or raise
        :class:`ArtifactNotFoundError`."""
        ...

    def get_filesize(self, path: Path) -> int:
        """Return the size in bytes of the artifact saved at ``path``."""
        ...
