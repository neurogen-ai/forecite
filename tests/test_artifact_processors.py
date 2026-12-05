"""Artifact processor contract: MLflow byte limit, mirroring, and errors."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlflow
import pytest
import torch
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INVALID_PARAMETER_VALUE,
    RESOURCE_DOES_NOT_EXIST,
)

import neurogen.training.engine as engine_module
from neurogen.training.checkpointing import (
    ArtifactNotFoundError,
    ArtifactProcessor,
    Checkpoint,
    CheckpointRef,
    LocalArtifactProcessor,
    MLflowArtifactProcessor,
)
from neurogen.training.engine import Engine


def _processor(tmp_path: Path, *, limit: int = 10_000) -> MLflowArtifactProcessor:
    return MLflowArtifactProcessor(
        tracking_uri="sqlite:///%s" % (tmp_path / "mlflow.db"),
        experiment_name="artifact-processor-tests",
        max_object_bytes=limit,
        staging_dir=tmp_path / "staging",
    )


def _checkpoint(epoch: int = 1) -> Checkpoint:
    return Checkpoint(
        model={"weight": torch.zeros(4)},
        optimizer=None,
        scheduler=None,
        epoch=epoch,
        rng=None,
    )


def test_local_and_mlflow_implement_the_protocol(tmp_path: Path) -> None:
    assert isinstance(LocalArtifactProcessor(artifact_loc=tmp_path), ArtifactProcessor)
    assert isinstance(_processor(tmp_path), ArtifactProcessor)


def test_mlflow_save_at_or_below_limit_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: list[tuple[str, str]] = []

    def fake_log_artifact(
        path: str, artifact_path: str = "", run_id: str | None = None
    ):
        logged.append((Path(path).name, Path(path).read_bytes().decode("latin-1")))

    monkeypatch.setattr(mlflow, "log_artifact", fake_log_artifact)
    processor = _processor(tmp_path, limit=10_000)

    locator = processor.save(state=_checkpoint(), run_id="run-1", experiment_id="7")

    assert locator is not None
    assert Path(locator).is_file()
    assert [name for name, _ in logged] == ["epoch-1.pt"]


def test_mlflow_save_above_limit_is_declined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logged: list[str] = []
    monkeypatch.setattr(
        mlflow,
        "log_artifact",
        lambda path, artifact_path="", run_id=None: logged.append(path),
    )
    processor = _processor(tmp_path, limit=1)

    locator = processor.save(state=_checkpoint(), run_id="run-1", experiment_id="7")

    # ``None`` is the protocol's decline signal for a composite writer; the
    # staged copy must not be left behind either.
    assert locator is None
    assert logged == []
    assert not (tmp_path / "staging" / "run-1" / "epoch-1.pt").exists()


def test_named_artifact_mirrors_the_same_bytes_to_local_and_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "upload-tmp"
    source.write_bytes(b"EXPERIMENT = True\n")
    mirrored: dict[str, bytes] = {}

    def fake_log_artifact(
        path: str, artifact_path: str = "", run_id: str | None = None
    ):
        mirrored[Path(path).name] = Path(path).read_bytes()

    monkeypatch.setattr(mlflow, "log_artifact", fake_log_artifact)
    local = LocalArtifactProcessor(artifact_loc=tmp_path / "local")
    mlflow_processor = _processor(tmp_path)

    local_locator = local.save_artifact(
        path=source,
        name="experiment.py",
        run_id="run-1",
        experiment_id="7",
    )
    mlflow_locator = mlflow_processor.save_artifact(
        path=source,
        name="experiment.py",
        run_id="run-1",
        experiment_id="7",
    )

    expected = b"EXPERIMENT = True\n"
    assert local_locator is not None and mlflow_locator is not None
    assert Path(local_locator).read_bytes() == expected
    assert mirrored == {"experiment.py": expected}
    assert local.artifact_exists(
        name="experiment.py", run_id="run-1", experiment_id="7"
    )
    downloaded = local.download_artifact(
        name="experiment.py",
        run_id="run-1",
        experiment_id="7",
        dest=tmp_path / "restored",
    )
    assert downloaded.read_bytes() == expected


class _FakeMlflowClient:
    def __init__(
        self, *, download_error: Exception | None, artifact: bytes = b""
    ) -> None:
        self._download_error = download_error
        self._artifact = artifact
        self.downloads: list[tuple[str, str, str]] = []

    def download_artifacts(self, run_id: str, path: str, dst_path: str) -> str:
        self.downloads.append((run_id, path, dst_path))
        if self._download_error is not None:
            raise self._download_error
        target = Path(dst_path) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self._artifact)
        return dst_path


def _processor_with_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: _FakeMlflowClient
) -> MLflowArtifactProcessor:
    monkeypatch.setattr(
        "neurogen.training.checkpointing.mlflow_store.MlflowClient",
        lambda: client,
    )
    return _processor(tmp_path)


def test_missing_named_artifact_is_normalized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeMlflowClient(
        download_error=MlflowException(
            "artifact not found", error_code=RESOURCE_DOES_NOT_EXIST
        )
    )
    processor = _processor_with_client(tmp_path, monkeypatch, client)

    with pytest.raises(ArtifactNotFoundError, match="experiment.py"):
        processor.download_artifact(
            name="experiment.py",
            run_id="run-1",
            experiment_id="7",
            dest=tmp_path / "dest",
        )


def test_non_missing_mlflow_error_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeMlflowClient(
        download_error=MlflowException(
            "permission denied", error_code=INVALID_PARAMETER_VALUE
        )
    )
    processor = _processor_with_client(tmp_path, monkeypatch, client)

    with pytest.raises(MlflowException, match="permission denied"):
        processor.download_artifact(
            name="experiment.py",
            run_id="run-1",
            experiment_id="7",
            dest=tmp_path / "dest",
        )


def test_missing_checkpoint_is_normalized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeMlflowClient(
        download_error=MlflowException(
            "checkpoint not found", error_code=RESOURCE_DOES_NOT_EXIST
        )
    )
    processor = _processor_with_client(tmp_path, monkeypatch, client)

    with pytest.raises(ArtifactNotFoundError):
        processor.load(
            ref=CheckpointRef(run_id="run-1", epoch=3),
            map_location=torch.device("cpu"),
        )
    assert client.downloads and client.downloads[0][1] == "epoch-3.pt"


class _FakeLoader:
    def __init__(self) -> None:
        self.dataset = [0]
        self.sampler = None

    def __iter__(self):
        return iter([])


class _FakeTracker:
    def calc_metrics(self, prefix: str, step: int) -> None:
        return None

    def report(self, progress_bar: Any, epoch: int) -> dict[str, float]:
        return {}

    def clear(self) -> None:
        return None


class _RecordingCheckpoints:
    def __init__(self) -> None:
        self.save_calls: list[dict[str, Any]] = []

    def save(
        self, *, state: Checkpoint, run_id: str, experiment_id: str
    ) -> str:
        self.save_calls.append(
            {"run_id": run_id, "experiment_id": experiment_id, "epoch": state.epoch}
        )
        return "checkpoint"


def _engine_experiment() -> SimpleNamespace:
    loader = _FakeLoader()
    checkpoints = _RecordingCheckpoints()
    strategy = SimpleNamespace(
        scheduler=SimpleNamespace(state_dict=lambda: {}),
        optimizer=SimpleNamespace(state_dict=lambda: {}),
        start_epoch=lambda epoch: None,
        training_step=lambda batch: None,
        scheduler_step=lambda: None,
        validation_step=lambda batch: None,
        flush_metrics=lambda: None,
        close=lambda: None,
    )
    return SimpleNamespace(
        epochs=1,
        checkpoint_interval=1,
        eval_interval=0,
        train_loader=loader,
        val_loader=loader,
        model=SimpleNamespace(state_dict=lambda: {}),
        strategy=strategy,
        tracker=_FakeTracker(),
        checkpoints=checkpoints,
    )


def test_engine_threads_explicit_experiment_id_to_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_module, "log_lrs", lambda *a, **k: None)
    monkeypatch.setattr(engine_module.mlflow, "log_metrics", lambda *a, **k: None)
    experiment = _engine_experiment()

    Engine(experiment=experiment, runtime=None, progress=None).fit(
        start_epoch=1, run_id="run-1", experiment_id="7"
    )

    assert experiment.checkpoints.save_calls == [
        {"run_id": "run-1", "experiment_id": "7", "epoch": 1}
    ]

