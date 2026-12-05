import os
import shutil
import tempfile
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path

import torch

from neurogen.utils.logging import setup_logger

from .base import (
    ArtifactNotFoundError,
    ArtifactProcessor,
    Checkpoint,
    CheckpointRef,
    get_filesize,
)

logger = getLogger(__name__)
_ = setup_logger(logger)


@dataclass(kw_only=True)
class LocalArtifactProcessor(ArtifactProcessor):
    """Atomic local-filesystem artifact processor.

    Checkpoints and named artifacts write through a temporary file in the
    target directory and rename into place so readers never see a partial
    artifact.
    """

    artifact_loc: Path

    # Local processors share the on-disk size helper from the base interface.
    get_filesize = staticmethod(get_filesize)

    def _path(self, run_id: str, epoch: int) -> Path:
        return self.artifact_loc / run_id / f"epoch-{epoch}.pt"

    def _artifact_path(self, run_id: str, name: str) -> Path:
        return self.artifact_loc / run_id / name

    @staticmethod
    def _atomic_write(target: Path, write) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_path = tempfile.mkstemp(
            dir=target.parent,
            prefix=f"{target.stem}-",
            suffix=f"{target.suffix}.tmp",
        )
        try:
            with os.fdopen(tmp_fd, "wb") as tmp_file:
                write(tmp_file)
            os.replace(tmp_path, target)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def save(
        self, *, state: Checkpoint, run_id: str, experiment_id: str
    ) -> str:
        path = self._path(run_id, state.epoch)
        self._atomic_write(path, lambda f: torch.save(state._asdict(), f))

        logger.info(f"Checkpoint saved to {path} ({self.get_filesize(path):,} bytes)")
        return str(path)

    def load(self, *, ref: CheckpointRef, map_location: torch.device) -> Checkpoint:
        path = self._path(ref.run_id, ref.epoch)
        if not path.exists():
            raise ArtifactNotFoundError(f"Checkpoint not found at {path}")
        raw = torch.load(path, map_location=map_location, weights_only=False)
        if not isinstance(raw, dict):
            raise TypeError(f"Checkpoint at {path} is not a dict")
        return Checkpoint(
            model=raw["model"],
            optimizer=raw.get("optimizer"),
            scheduler=raw.get("scheduler"),
            epoch=raw["epoch"],
            rng=raw.get("rng"),
        )

    def save_artifact(
        self,
        *,
        path: Path,
        name: str,
        run_id: str,
        experiment_id: str,
    ) -> str:
        target = self._artifact_path(run_id, name)
        self._atomic_write(target, lambda f: shutil.copyfileobj(path.open("rb"), f))
        logger.info(f"Artifact {name!r} saved to {target}")
        return str(target)

    def artifact_exists(
        self, *, name: str, run_id: str, experiment_id: str
    ) -> bool:
        return self._artifact_path(run_id, name).is_file()

    def download_artifact(
        self,
        *,
        name: str,
        run_id: str,
        experiment_id: str,
        dest: Path,
    ) -> Path:
        source = self._artifact_path(run_id, name)
        if not source.is_file():
            raise ArtifactNotFoundError(
                f"Artifact {name!r} not found for run {run_id} at {source}"
            )
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / name
        shutil.copyfile(source, target)
        return target
