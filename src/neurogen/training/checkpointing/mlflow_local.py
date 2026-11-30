import os
import tempfile
from dataclasses import dataclass, field
from logging import getLogger
from pathlib import Path
from typing import Any

import torch

from neurogen.utils.logging import setup_logger

from .base import Checkpoint, CheckpointRef
from .mlflow_store import MlflowCheckpointProcessor

logger = getLogger(__name__)
_ = setup_logger(logger)


@dataclass(kw_only=True)
class MlflowLocalCheckpointProcessor(MlflowCheckpointProcessor):
    """MLflow checkpoint processor that writes checkpoints directly into the
    run's artifact directory on the local filesystem.

    Writes
    ``<artifact_loc>/<experiment_id>/<run_id>/artifacts/epoch-N.pt`` — the
    exact layout MLflow expects for a run artifact directory — with an atomic
    rename, bypassing ``log_artifact`` entirely (no HTTP upload, no
    server-side temp copy).  This is agnostic to the run's recorded artifact
    URI scheme (``file:`` or ``mlflow-artifacts:``): readers resolve either
    to the same directory as long as the server is launched with its artifact
    root/destination pointing at ``artifact_loc`` (``--default-artifact-root
    file:<artifact_loc>`` or ``--artifacts-destination <artifact_loc>``).

    The run's ``experiment_id`` is resolved via the tracking server once per
    run and cached; a mismatch between the recorded artifact URI and the
    derived path is logged as a warning.

    Experiment-file artifact I/O is inherited unchanged from
    :class:`MlflowCheckpointProcessor`.  No separate local cache is kept.
    """

    _artifact_dirs: dict[str, Path] = field(
        default_factory=dict, init=False, repr=False
    )

    def _run_artifact_dir(self, run_id: str) -> Path:
        """Resolve and cache the run's artifact directory under
        ``artifact_loc`` using MLflow's canonical layout."""
        if run_id not in self._artifact_dirs:
            info = self._client.get_run(run_id).info
            artifact_dir = self.artifact_loc / info.experiment_id / run_id / "artifacts"
            self._artifact_dirs[run_id] = artifact_dir
            if not info.artifact_uri.rstrip("/").endswith(
                f"{info.experiment_id}/{run_id}/artifacts"
            ):
                logger.warning(
                    f"Run {run_id} recorded artifact URI {info.artifact_uri!r} does "
                    f"not mirror the local artifact directory {artifact_dir}; ensure "
                    "the MLflow server's artifact root/destination points at "
                    f"{self.artifact_loc}."
                )
        return self._artifact_dirs[run_id]

    def _save_state(self, state: Checkpoint) -> dict[str, Any]:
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

    def _load_raw(self, path: Path, map_location: torch.device) -> Checkpoint:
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

    def save(self, *, state: Checkpoint, run_id: str) -> str:
        slim_state = self._save_state(state)
        artifact_dir = self._run_artifact_dir(run_id)
        path = artifact_dir / f"epoch-{state.epoch}.pt"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_path = tempfile.mkstemp(
            dir=artifact_dir,
            prefix=f"epoch-{state.epoch}-",
            suffix=".pt.tmp",
        )
        try:
            with os.fdopen(tmp_fd, "wb") as tmp_file:
                torch.save(slim_state, tmp_file)
            os.replace(tmp_path, path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        logger.info(
            f"Checkpoint saved to MLflow artifacts: {path} "
            f"({self.get_filesize(path):,} bytes)"
        )
        return str(path)

    def load(self, *, ref: CheckpointRef, map_location: torch.device) -> Checkpoint:
        path = self._run_artifact_dir(ref.run_id) / f"epoch-{ref.epoch}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {path}")
        return self._load_raw(path, map_location)
