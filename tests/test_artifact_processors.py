"""Artifact processor contract: MLflow byte limit, mirroring, and errors."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlflow
import pytest
import torch
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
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
    CompositeArtifactProcessor,
    LocalArtifactProcessor,
    MLflowArtifactProcessor,
    S3ArtifactProcessor,
)
from neurogen.training.checkpointing import composite as composite_module
from neurogen.training.checkpointing import s3 as s3_module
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


def test_mlflow_byte_limit_boundary_is_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buffer = io.BytesIO()
    torch.save(_checkpoint()._asdict(), buffer)
    serialized_bytes = len(buffer.getvalue())
    logged: list[str] = []
    monkeypatch.setattr(
        mlflow,
        "log_artifact",
        lambda path, artifact_path="", run_id=None: logged.append(path),
    )

    at_limit = _processor(tmp_path, limit=serialized_bytes).save(
        state=_checkpoint(), run_id="run-at-limit", experiment_id="7"
    )
    above_limit = _processor(tmp_path, limit=serialized_bytes - 1).save(
        state=_checkpoint(), run_id="run-above-limit", experiment_id="7"
    )

    assert at_limit is not None
    assert above_limit is None
    assert [Path(path).name for path in logged] == ["epoch-1.pt"]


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



class _FakeClientError(Exception):
    def __init__(self, code: str, status: int = 400) -> None:
        super().__init__(f"{code} (HTTP {status})")
        self.response = {
            "Error": {"Code": code},
            "ResponseMetadata": {"HTTPStatusCode": status},
        }


class _FakeS3Client:
    """In-memory S3 stand-in that exercises the real failure paths."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.upload_calls: list[tuple[str, str]] = []
        self.head_calls: list[tuple[str, str]] = []
        self.download_calls: list[tuple[str, str]] = []
        self.pending_upload_errors: list[Exception] = []
        self.head_error: Exception | None = None
        self.download_error: Exception | None = None
        self.content_length_delta = 0
        self.etag_overrides: dict[tuple[str, str], str] = {}

    def upload_file(
        self,
        Filename: str,
        Bucket: str,
        Key: str,
        ExtraArgs: dict[str, Any] | None = None,
        Config: Any = None,
    ) -> None:
        self.upload_calls.append((Bucket, Key))
        if self.pending_upload_errors:
            raise self.pending_upload_errors.pop(0)
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        self.head_calls.append((Bucket, Key))
        if self.head_error is not None:
            raise self.head_error
        if (Bucket, Key) not in self.objects:
            raise _FakeClientError("NoSuchKey", 404)
        data = self.objects[(Bucket, Key)]
        etag = self.etag_overrides.get(
            (Bucket, Key), f'"{hashlib.md5(data).hexdigest()}"'
        )
        return {
            "ContentLength": len(data) + self.content_length_delta,
            "ETag": etag,
        }

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None:
        self.download_calls.append((Bucket, Key))
        if self.download_error is not None:
            raise self.download_error
        if (Bucket, Key) not in self.objects:
            raise _FakeClientError("NoSuchKey", 404)
        Path(Filename).write_bytes(self.objects[(Bucket, Key)])


class _FakeRunLookupClient:
    def __init__(self, experiment_id: str = "42") -> None:
        self.experiment_id = experiment_id
        self.get_run_calls: list[str] = []

    def get_run(self, run_id: str) -> SimpleNamespace:
        self.get_run_calls.append(run_id)
        return SimpleNamespace(info=SimpleNamespace(experiment_id=self.experiment_id))


def _s3_processor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: _FakeS3Client,
    *,
    artifact_uri: str = "s3://bucket/artifacts",
    local_cache_bytes: int = 20 * 1024**3,
    upload_retries: int = 3,
    resolved_experiment_id: str = "42",
) -> S3ArtifactProcessor:
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(
        s3_module,
        "_s3_client",
        lambda endpoint_url, region, path_style: client,
    )
    monkeypatch.setattr(
        s3_module,
        "_mlflow_client",
        lambda: _FakeRunLookupClient(resolved_experiment_id),
    )
    return S3ArtifactProcessor(
        artifact_uri=artifact_uri,
        endpoint_url="https://objects.example.invalid",
        local_cache_bytes=local_cache_bytes,
        upload_retries=upload_retries,
    )


def test_s3_save_and_load_round_trip_uses_exact_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    processor = _s3_processor(tmp_path, monkeypatch, client)

    locator = processor.save(
        state=_checkpoint(3), run_id="run-abc", experiment_id="42"
    )

    key = "artifacts/42/run-abc/epoch-3.pt"
    assert locator == f"s3://bucket/{key}"
    assert key in [object_key for _, object_key in client.objects]
    local = processor._local_checkpoint("run-abc", 3)
    assert local.is_file()
    assert processor._marker_path(local).is_file()

    # Force the read back through S3 rather than the local cache.
    local.unlink()
    processor._marker_path(local).unlink()
    loaded = processor.load(
        ref=CheckpointRef(run_id="run-abc", epoch=3),
        map_location=torch.device("cpu"),
    )

    assert loaded.epoch == 3
    assert torch.equal(loaded.model["weight"], torch.zeros(4))
    assert client.download_calls == [("bucket", key)]
    assert local.is_file()
    assert processor._marker_path(local).is_file()
    assert processor.get_filesize(local) == len(client.objects[("bucket", key)])


def test_s3_resolves_run_experiment_id_once_and_caches_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    processor = _s3_processor(tmp_path, monkeypatch, client)
    mlflow_client = _FakeRunLookupClient("42")
    monkeypatch.setattr(s3_module, "_mlflow_client", lambda: mlflow_client)

    assert processor._experiment_id("run-abc") == "42"
    assert processor._experiment_id("run-abc") == "42"

    assert mlflow_client.get_run_calls == ["run-abc"]


def test_s3_missing_object_is_normalized_to_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    processor = _s3_processor(tmp_path, monkeypatch, client)

    assert (
        processor.artifact_exists(
            name="experiment.py", run_id="run-abc", experiment_id="42"
        )
        is False
    )
    with pytest.raises(ArtifactNotFoundError, match="experiment.py"):
        processor.download_artifact(
            name="experiment.py",
            run_id="run-abc",
            experiment_id="42",
            dest=tmp_path / "download",
        )
    with pytest.raises(ArtifactNotFoundError, match="epoch-5"):
        processor.load(
            ref=CheckpointRef(run_id="run-abc", epoch=5),
            map_location=torch.device("cpu"),
        )


def test_s3_auth_and_connectivity_errors_are_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    processor = _s3_processor(tmp_path, monkeypatch, client)
    client.head_error = _FakeClientError("AccessDenied", 403)

    with pytest.raises(_FakeClientError, match="AccessDenied"):
        processor.artifact_exists(
            name="experiment.py", run_id="run-abc", experiment_id="42"
        )

    client.head_error = None
    client.objects[("bucket", "artifacts/42/run-abc/epoch-1.pt")] = b"remote"
    client.download_error = ConnectionError("endpoint unreachable")
    with pytest.raises(ConnectionError, match="unreachable"):
        processor.load(
            ref=CheckpointRef(run_id="run-abc", epoch=1),
            map_location=torch.device("cpu"),
        )


def test_s3_nosuch_bucket_is_not_a_missing_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    processor = _s3_processor(tmp_path, monkeypatch, client)
    client.head_error = _FakeClientError("NoSuchBucket", 404)

    with pytest.raises(_FakeClientError, match="NoSuchBucket"):
        processor.artifact_exists(
            name="experiment.py", run_id="run-abc", experiment_id="42"
        )
    with pytest.raises(_FakeClientError, match="NoSuchBucket"):
        processor.download_artifact(
            name="experiment.py",
            run_id="run-abc",
            experiment_id="42",
            dest=tmp_path / "download",
        )


def test_s3_bounded_upload_retries_then_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    client.pending_upload_errors = [ConnectionError("transient")] * 2
    processor = _s3_processor(
        tmp_path, monkeypatch, client, upload_retries=2
    )
    monkeypatch.setattr(s3_module.time, "sleep", lambda seconds: None)

    locator = processor.save(
        state=_checkpoint(1), run_id="run-abc", experiment_id="42"
    )

    assert locator == "s3://bucket/artifacts/42/run-abc/epoch-1.pt"
    assert len(client.upload_calls) == 3
    assert ("bucket", "artifacts/42/run-abc/epoch-1.pt") in client.objects


def test_s3_exhausted_upload_retries_name_key_and_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    client.pending_upload_errors = [ConnectionError("transient")] * 3
    processor = _s3_processor(
        tmp_path, monkeypatch, client, upload_retries=2
    )
    monkeypatch.setattr(s3_module.time, "sleep", lambda seconds: None)

    with pytest.raises(
        RuntimeError,
        match=re.escape("artifacts/42/run-abc/epoch-1.pt") + r".*run-abc",
    ):
        processor.save(
            state=_checkpoint(1), run_id="run-abc", experiment_id="42"
        )

    assert len(client.upload_calls) == 3
    local = processor._local_checkpoint("run-abc", 1)
    assert local.is_file()
    assert not processor._marker_path(local).exists()


def test_s3_upload_content_length_mismatch_is_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    client.content_length_delta = 1
    processor = _s3_processor(tmp_path, monkeypatch, client)

    with pytest.raises(RuntimeError, match="ContentLength"):
        processor.save(
            state=_checkpoint(1), run_id="run-abc", experiment_id="42"
        )

    assert not processor._marker_path(
        processor._local_checkpoint("run-abc", 1)
    ).exists()


def test_s3_download_etag_mismatch_is_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    processor = _s3_processor(tmp_path, monkeypatch, client)
    processor.save(state=_checkpoint(1), run_id="run-abc", experiment_id="42")
    local = processor._local_checkpoint("run-abc", 1)
    local.unlink()
    processor._marker_path(local).unlink()
    client.etag_overrides[("bucket", "artifacts/42/run-abc/epoch-1.pt")] = '"deadbeef"'

    with pytest.raises(RuntimeError, match="ETag"):
        processor.load(
            ref=CheckpointRef(run_id="run-abc", epoch=1),
            map_location=torch.device("cpu"),
        )

    assert not local.exists()


def test_s3_prunes_only_marked_checkpoints_over_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    processor = _s3_processor(
        tmp_path, monkeypatch, client, local_cache_bytes=2000
    )

    processor.save(state=_checkpoint(1), run_id="run-abc", experiment_id="42")
    processor.save(state=_checkpoint(2), run_id="run-abc", experiment_id="42")

    first = processor._local_checkpoint("run-abc", 1)
    second = processor._local_checkpoint("run-abc", 2)
    assert not first.exists()
    assert not processor._marker_path(first).exists()
    assert second.exists()
    assert processor._marker_path(second).exists()
    # Pruning is local only; the uploaded object stays available for resume.
    assert ("bucket", "artifacts/42/run-abc/epoch-1.pt") in client.objects


def test_s3_temp_debris_does_not_prune_the_only_marked_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    processor = _s3_processor(
        tmp_path, monkeypatch, client, local_cache_bytes=1000
    )
    cache_dir = processor._run_cache_dir("run-abc")
    cache_dir.mkdir(parents=True)
    marked = cache_dir / "epoch-1.pt"
    marked.write_bytes(b"c" * 100)
    processor._marker_path(marked).write_text("", encoding="utf-8")
    temp_debris = cache_dir / "epoch-2-abc.pt.tmp"
    temp_debris.write_bytes(b"d" * 5000)
    download_debris = cache_dir / "epoch-3-abc.pt.download"
    download_debris.write_bytes(b"e" * 5000)

    processor._prune_local_cache("run-abc", "42")

    assert marked.is_file()
    assert processor._marker_path(marked).is_file()
    assert temp_debris.is_file()
    assert download_debris.is_file()


def test_s3_pruning_never_deletes_unmarked_or_unconfirmed_large_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    processor = _s3_processor(
        tmp_path, monkeypatch, client, local_cache_bytes=2500
    )
    cache_dir = processor._run_cache_dir("run-abc")
    cache_dir.mkdir(parents=True)
    uploading = cache_dir / "epoch-1.pt"
    uploading.write_bytes(b"u" * 5000)
    marked = cache_dir / "epoch-2.pt"
    marked.write_bytes(b"m" * 1641)
    processor._marker_path(marked).write_text("", encoding="utf-8")

    processor._prune_local_cache("run-abc")

    # The unmarked file may still be uploading and is never a prune candidate.
    assert uploading.exists()
    assert not marked.exists()

    oversized = cache_dir / "epoch-3.pt"
    oversized.write_bytes(b"o" * 5000)
    processor._marker_path(oversized).write_text("", encoding="utf-8")
    processor._prune_local_cache("run-abc")
    assert oversized.exists()  # S3 presence was not confirmed

    client.objects[("bucket", "artifacts/42/run-abc/epoch-3.pt")] = b"remote"
    processor._prune_local_cache("run-abc")
    assert not oversized.exists()
    assert not processor._marker_path(oversized).exists()


class _StubProcessor:
    def __init__(
        self,
        *,
        name: str,
        save_locator: str | None = None,
        artifact_locator: str | None = None,
        checkpoint: Checkpoint | None = None,
        load_error: Exception | None = None,
        exists: bool = False,
    ) -> None:
        self.name = name
        self.save_locator = save_locator
        self.artifact_locator = artifact_locator
        self.checkpoint = checkpoint
        self.load_error = load_error
        self.exists = exists
        self.save_calls = 0
        self.artifact_calls: list[str] = []
        self.load_calls = 0
        self.download_calls = 0

    def save(self, *, state: Checkpoint, run_id: str, experiment_id: str) -> str | None:
        self.save_calls += 1
        return self.save_locator

    def load(self, *, ref: CheckpointRef, map_location: torch.device) -> Checkpoint:
        self.load_calls += 1
        if self.load_error is not None:
            raise self.load_error
        assert self.checkpoint is not None
        return self.checkpoint

    def save_artifact(
        self, *, path: Path, name: str, run_id: str, experiment_id: str
    ) -> str | None:
        self.artifact_calls.append(name)
        return self.artifact_locator

    def artifact_exists(self, *, name: str, run_id: str, experiment_id: str) -> bool:
        return self.exists

    def download_artifact(
        self, *, name: str, run_id: str, experiment_id: str, dest: Path
    ) -> Path:
        self.download_calls += 1
        if self.load_error is not None:
            raise self.load_error
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / name
        target.write_text(self.name)
        return target

    def get_filesize(self, path: Path) -> int:
        return path.stat().st_size


def test_composite_fans_out_writes_and_returns_first_accepting_locator(
    tmp_path: Path,
) -> None:
    declining = _StubProcessor(name="declining", save_locator=None)
    accepting = _StubProcessor(name="accepting", save_locator="s3://bucket/key")
    composite = CompositeArtifactProcessor(processors=(declining, accepting))

    locator = composite.save(
        state=_checkpoint(), run_id="run-abc", experiment_id="42"
    )

    assert locator == "s3://bucket/key"
    assert declining.save_calls == 1
    assert accepting.save_calls == 1


def test_composite_save_artifact_fans_out_in_order_and_returns_first_locator(
    tmp_path: Path,
) -> None:
    source = tmp_path / "experiment.py"
    source.write_text("EXPERIMENT = None\n", encoding="utf-8")
    declining = _StubProcessor(name="declining", artifact_locator=None)
    accepting = _StubProcessor(name="accepting", artifact_locator="s3://bucket/key")
    composite = CompositeArtifactProcessor(processors=(declining, accepting))

    locator = composite.save_artifact(
        path=source,
        name="experiment.py",
        run_id="run-abc",
        experiment_id="42",
    )

    assert locator == "s3://bucket/key"
    assert declining.artifact_calls == ["experiment.py"]
    assert accepting.artifact_calls == ["experiment.py"]


def test_composite_load_stops_at_first_hit_and_logs_the_serving_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    messages: list[str] = []
    monkeypatch.setattr(
        composite_module.logger, "info", lambda message, *args: messages.append(message % args)
    )
    first = _StubProcessor(
        name="first", load_error=ArtifactNotFoundError("not in S3")
    )
    second = _StubProcessor(name="second", checkpoint=_checkpoint(4))
    third = _StubProcessor(name="third", checkpoint=_checkpoint(5))
    composite = CompositeArtifactProcessor(processors=(first, second, third))

    checkpoint = composite.load(
        ref=CheckpointRef(run_id="run-abc", epoch=4),
        map_location=torch.device("cpu"),
    )

    assert checkpoint.epoch == 4
    assert first.load_calls == 1
    assert second.load_calls == 1
    assert third.load_calls == 0
    assert any("_StubProcessor" in message and "served" in message for message in messages)


def test_composite_propagates_non_missing_errors_without_falling_through(
    tmp_path: Path,
) -> None:
    first = _StubProcessor(
        name="s3", load_error=PermissionError("access denied")
    )
    second = _StubProcessor(name="mlflow", checkpoint=_checkpoint())
    composite = CompositeArtifactProcessor(processors=(first, second))

    with pytest.raises(PermissionError, match="access denied"):
        composite.load(
            ref=CheckpointRef(run_id="run-abc", epoch=1),
            map_location=torch.device("cpu"),
        )
    assert second.load_calls == 0


def test_composite_does_not_fall_through_on_bucket_level_404(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    client.head_error = _FakeClientError("NoSuchBucket", 404)
    s3_processor = _s3_processor(tmp_path, monkeypatch, client)
    fallback = _StubProcessor(name="mlflow", checkpoint=_checkpoint(), exists=True)
    composite = CompositeArtifactProcessor(processors=(s3_processor, fallback))

    with pytest.raises(_FakeClientError, match="NoSuchBucket"):
        composite.load(
            ref=CheckpointRef(run_id="run-abc", epoch=1),
            map_location=torch.device("cpu"),
        )
    with pytest.raises(_FakeClientError, match="NoSuchBucket"):
        composite.download_artifact(
            name="experiment.py",
            run_id="run-abc",
            experiment_id="42",
            dest=tmp_path / "download",
        )

    assert fallback.load_calls == 0
    assert fallback.download_calls == 0


def test_composite_artifact_reads_fall_through_on_missing_only(
    tmp_path: Path,
) -> None:
    missing = _StubProcessor(
        name="s3", load_error=ArtifactNotFoundError("missing"), exists=False
    )
    serving = _StubProcessor(name="mlflow", exists=True)
    composite = CompositeArtifactProcessor(processors=(missing, serving))

    downloaded = composite.download_artifact(
        name="experiment.py",
        run_id="run-abc",
        experiment_id="42",
        dest=tmp_path / "download",
    )

    assert downloaded.read_text() == "mlflow"
    assert missing.download_calls == 1
    assert serving.download_calls == 1
    assert composite.artifact_exists(
        name="experiment.py", run_id="run-abc", experiment_id="42"
    )


def test_composite_s3_first_read_falls_back_to_real_mlflow_and_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    experiment_id = client.create_experiment("composite-fallback")
    created = client.create_run(experiment_id)
    fallback = MLflowArtifactProcessor(
        tracking_uri=tracking_uri,
        experiment_name="composite-fallback",
        staging_dir=tmp_path / "mlflow-staging",
    )
    fallback.save(
        state=_checkpoint(2),
        run_id=created.info.run_id,
        experiment_id=experiment_id,
    )

    s3_client = _FakeS3Client()
    s3_processor = _s3_processor(
        tmp_path,
        monkeypatch,
        s3_client,
        resolved_experiment_id=experiment_id,
    )
    messages: list[str] = []
    monkeypatch.setattr(
        composite_module.logger,
        "info",
        lambda message, *args: messages.append(message % args),
    )
    composite = CompositeArtifactProcessor(processors=(s3_processor, fallback))

    checkpoint = composite.load(
        ref=CheckpointRef(run_id=created.info.run_id, epoch=2),
        map_location=torch.device("cpu"),
    )

    assert checkpoint.epoch == 2
    assert s3_client.download_calls == []
    assert (
        "bucket",
        f"artifacts/{experiment_id}/{created.info.run_id}/epoch-2.pt",
    ) in s3_client.head_calls
    assert any(
        "MLflowArtifactProcessor" in message and "served" in message
        for message in messages
    )


def test_s3_and_composite_implement_the_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    s3_processor = _s3_processor(tmp_path, monkeypatch, client)

    assert isinstance(s3_processor, ArtifactProcessor)
    assert isinstance(
        CompositeArtifactProcessor(processors=(s3_processor,)),
        ArtifactProcessor,
    )


def test_s3_upload_etag_mismatch_is_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    processor = _s3_processor(tmp_path, monkeypatch, client)
    client.etag_overrides[("bucket", "artifacts/42/run-abc/epoch-1.pt")] = (
        '"deadbeef"'
    )

    with pytest.raises(RuntimeError, match="ETag"):
        processor.save(
            state=_checkpoint(1), run_id="run-abc", experiment_id="42"
        )

    assert not processor._marker_path(
        processor._local_checkpoint("run-abc", 1)
    ).exists()


def test_s3_load_ignores_unmarked_local_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _FakeS3Client()
    processor = _s3_processor(tmp_path, monkeypatch, client)
    processor.save(state=_checkpoint(1), run_id="run-abc", experiment_id="42")
    local = processor._local_checkpoint("run-abc", 1)
    processor._marker_path(local).unlink()

    loaded = processor.load(
        ref=CheckpointRef(run_id="run-abc", epoch=1),
        map_location=torch.device("cpu"),
    )

    assert loaded.epoch == 1
    assert client.download_calls == [("bucket", "artifacts/42/run-abc/epoch-1.pt")]
    assert processor._marker_path(local).is_file()
