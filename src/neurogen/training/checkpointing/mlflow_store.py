import os
import shutil
import tempfile
from dataclasses import dataclass, field
from logging import getLogger
from pathlib import Path
from typing import Any

import mlflow
import torch
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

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

# Default checkpoint acceptance limit for the MLflow backend. Checkpoints are
# usually hundreds of megabytes to gigabytes; the tracking store is meant for
# metadata and small artifacts, so anything above this is left to the other
# processors (in the builtin stack, S3). An experiment that deliberately wants
# MLflow checkpoints raises this constructor field.
DEFAULT_MAX_OBJECT_BYTES = 100 * 1024 * 1024


@dataclass(kw_only=True)
class MLflowArtifactProcessor(ArtifactProcessor):
    """MLflow-backed artifact processor.

    Saves/loads checkpoints through MLflow artifacts when the serialised
    checkpoint is at or below ``max_object_bytes``; above the limit the
    checkpoint is skipped and ``save`` returns ``None`` so another processor
    can accept it. Named small artifacts are always accepted, which is how
    ``experiment.py``, ``config_override.py``, and model source are mirrored
    into MLflow.

    ``configure_mlflow_auth()`` runs in ``__post_init__``: eval asks for the
    experiment artifact before the run-lifecycle auth gate, so every processor
    must install the Cloudflare Access headers before its first client call.
    """

    tracking_uri: str
    experiment_name: str
    include_optimizer: bool = True
    include_scheduler: bool = True
    max_object_bytes: int = DEFAULT_MAX_OBJECT_BYTES
    # Local staging root for serialised checkpoints and downloads. ``None``
    # uses a per-run directory under the system temporary directory; callers
    # that want a durable staging location (eval's checkpoint directory) pass
    # one explicitly.
    staging_dir: Path | None = None

    # Local processors share the on-disk size helper from the base interface.
    get_filesize = staticmethod(get_filesize)

    _client: MlflowClient = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Eval calls artifact_exists() before the run-lifecycle auth gate, so
        # configure the Cloudflare Access headers here too.
        from neurogen.runtime.mlflow_auth import configure_mlflow_auth

        configure_mlflow_auth()
        mlflow.set_tracking_uri(self.tracking_uri)
        self._client = MlflowClient()

    def _staging_root(self) -> Path:
        if self.staging_dir is not None:
            return self.staging_dir
        return Path(tempfile.gettempdir()) / "neurogen-artifacts"

    def _local_path(self, run_id: str, epoch: int) -> Path:
        return self._staging_root() / run_id / f"epoch-{epoch}.pt"

    def _artifact_path(self, epoch: int) -> str:
        return f"epoch-{epoch}.pt"

    def _slim_state(self, state: Checkpoint) -> dict[str, Any]:
        slim_state: dict[str, Any] = {
            "model": state.model,
            "epoch": state.epoch,
        }
        if self.include_optimizer:
            slim_state["optimizer"] = state.optimizer
        if self.include_scheduler:
            slim_state["scheduler"] = state.scheduler
        slim_state["rng"] = state.rng
        return slim_state

    @staticmethod
    def _is_missing_object(exc: MlflowException) -> bool:
        return getattr(exc, "error_code", "") == "RESOURCE_DOES_NOT_EXIST"

    def save(
        self, *, state: Checkpoint, run_id: str, experiment_id: str
    ) -> str | None:
        path = self._local_path(run_id, state.epoch)
        path.parent.mkdir(parents=True, exist_ok=True)

        tmp_fd, tmp_path = tempfile.mkstemp(
            dir=path.parent,
            prefix=f"epoch-{state.epoch}-",
            suffix=".pt.tmp",
        )
        try:
            with os.fdopen(tmp_fd, "wb") as tmp_file:
                torch.save(self._slim_state(state), tmp_file)
            os.replace(tmp_path, path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        size = self.get_filesize(path)
        if size > self.max_object_bytes:
            # Decline checkpoint-sized objects so the composite writer can
            # leave them to the other processors.
            try:
                path.unlink()
            except OSError:
                pass
            logger.info(
                "Checkpoint for run %s is %s bytes, above the MLflow limit of "
                "%s bytes; leaving it to the other artifact processors",
                run_id,
                f"{size:,}",
                f"{self.max_object_bytes:,}",
            )
            return None

        mlflow.log_artifact(str(path), artifact_path="", run_id=run_id)
        logger.info(
            f"Checkpoint saved to MLflow run {run_id}: {path.name} "
            f"({size:,} bytes)"
        )
        return str(path)

    def load(self, *, ref: CheckpointRef, map_location: torch.device) -> Checkpoint:
        path = self._local_path(ref.run_id, ref.epoch)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                self._client.download_artifacts(
                    ref.run_id,
                    self._artifact_path(ref.epoch),
                    str(path.parent),
                )
            except MlflowException as exc:
                if self._is_missing_object(exc):
                    raise ArtifactNotFoundError(
                        f"Checkpoint not found for run {ref.run_id} at "
                        f"epoch {ref.epoch}"
                    ) from exc
                raise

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
        with tempfile.TemporaryDirectory() as tmp_dir:
            standardized_path = Path(tmp_dir) / name
            standardized_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(path), str(standardized_path))
            mlflow.log_artifact(
                str(standardized_path), artifact_path="", run_id=run_id
            )
        logger.info(f"Artifact {name!r} saved to MLflow run {run_id}")
        return str(path)

    def artifact_exists(
        self, *, name: str, run_id: str, experiment_id: str
    ) -> bool:
        artifacts = self._client.list_artifacts(run_id, path="")
        return any(a.path == name for a in artifacts)

    def download_artifact(
        self,
        *,
        name: str,
        run_id: str,
        experiment_id: str,
        dest: Path,
    ) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        try:
            self._client.download_artifacts(run_id, name, str(dest))
        except MlflowException as exc:
            if self._is_missing_object(exc):
                raise ArtifactNotFoundError(
                    f"Artifact {name!r} not found for run {run_id}"
                ) from exc
            raise
        target = dest / name
        if not target.exists():
            raise ArtifactNotFoundError(
                f"Artifact {name!r} not found for run {run_id} after download"
            )
        return target
