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
)

logger = getLogger(__name__)
_ = setup_logger(logger)


@dataclass(kw_only=True)
class CompositeArtifactProcessor(ArtifactProcessor):
    """Ordered fan-out writer and first-hit reader over artifact processors.

    Writes go to every child that accepts the object; a child returning
    ``None`` declines and the composite keeps going. Reads try children in
    constructor order and stop at the first hit, logging which child served
    it. Only :class:`ArtifactNotFoundError` advances to the next child;
    authentication, connectivity, and verification errors propagate so a
    broken backend is never silently bypassed.
    """

    processors: tuple[ArtifactProcessor, ...]

    def save(self, *, state: Checkpoint, run_id: str, experiment_id: str) -> str | None:
        locator: str | None = None
        for processor in self.processors:
            result = processor.save(
                state=state, run_id=run_id, experiment_id=experiment_id
            )
            if locator is None and result is not None:
                locator = result
        return locator

    def load(self, *, ref: CheckpointRef, map_location: torch.device) -> Checkpoint:
        for processor in self.processors:
            try:
                checkpoint = processor.load(ref=ref, map_location=map_location)
            except ArtifactNotFoundError:
                continue
            logger.info(
                "Checkpoint for run %s at epoch %d served by %s",
                ref.run_id,
                ref.epoch,
                type(processor).__name__,
            )
            return checkpoint
        raise ArtifactNotFoundError(
            f"Checkpoint not found for run {ref.run_id} at epoch {ref.epoch} "
            "in any artifact processor"
        )

    def save_artifact(
        self,
        *,
        path: Path,
        name: str,
        run_id: str,
        experiment_id: str,
    ) -> str | None:
        locator: str | None = None
        for processor in self.processors:
            result = processor.save_artifact(
                path=path,
                name=name,
                run_id=run_id,
                experiment_id=experiment_id,
            )
            if locator is None and result is not None:
                locator = result
        return locator

    def artifact_exists(
        self, *, name: str, run_id: str, experiment_id: str
    ) -> bool:
        for processor in self.processors:
            try:
                exists = processor.artifact_exists(
                    name=name, run_id=run_id, experiment_id=experiment_id
                )
            except ArtifactNotFoundError:
                continue
            if exists:
                logger.info(
                    "Artifact %r for run %s served by %s",
                    name,
                    run_id,
                    type(processor).__name__,
                )
                return True
        return False

    def download_artifact(
        self,
        *,
        name: str,
        run_id: str,
        experiment_id: str,
        dest: Path,
    ) -> Path:
        for processor in self.processors:
            try:
                downloaded = processor.download_artifact(
                    name=name,
                    run_id=run_id,
                    experiment_id=experiment_id,
                    dest=dest,
                )
            except ArtifactNotFoundError:
                continue
            logger.info(
                "Artifact %r for run %s served by %s",
                name,
                run_id,
                type(processor).__name__,
            )
            return downloaded
        raise ArtifactNotFoundError(
            f"Artifact {name!r} not found for run {run_id} in any artifact processor"
        )

    def get_filesize(self, path: Path) -> int:
        return self.processors[0].get_filesize(path)
