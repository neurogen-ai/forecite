"""Checkpointing behaviour: layout, byte limits, mirroring, and reads.

One suite for ``training/checkpointing``. Every processor is driven through the
public ``ArtifactProcessor`` protocol against boundary fakes (an in-memory S3
stand-in, a fake MLflow client) so the failures that matter — missing object,
auth error, truncated transfer — are observable without a network. Files the
processors write are asserted on disk using the two layouts the source
documents: ``<artifact_loc>/<run_id>/epoch-N.pt`` for the local processor and
``<cache root>/checkpoints/<run_id>/epoch-N.pt`` (plus the ``.uploaded``
marker) for the S3 checkpoint cache.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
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
from mlflow.tracking import MlflowClient

import neurogen.training.engine as engine_module
from neurogen.config.env import Env
from neurogen.experiments import rhae, rhae_gen_base, rhlm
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

_REPO_ROOT = Path(__file__).resolve().parents[2]

#: Subdirectory of the cache root that holds the per-run S3 checkpoint cache.
_CACHE_SUBDIR = "checkpoints"

#: Default factory for the S3 cache root, set per test through the environment.
_CACHE_DIR_VAR = "FORECITE_CACHE_DIR"

_S3_ENDPOINT = "https://objects.example.invalid"
_RUN_ID = "run-abc"
_EXPERIMENT_ID = "42"


def _mlflow_processor(
    tmp_path: Path, *, limit: int = 10_000
) -> MLflowArtifactProcessor:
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


def _run_cache(tmp_path: Path, run_id: str) -> Path:
    return tmp_path / "cache" / _CACHE_SUBDIR / run_id


def _cached_checkpoint(tmp_path: Path, run_id: str, epoch: int) -> Path:
    return _run_cache(tmp_path, run_id) / f"epoch-{epoch}.pt"


def _upload_marker(checkpoint: Path) -> Path:
    return checkpoint.with_name(f"{checkpoint.name}.uploaded")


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
    def __init__(self, experiment_id: str = _EXPERIMENT_ID) -> None:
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
    resolved_experiment_id: str = _EXPERIMENT_ID,
    lookup_client: _FakeRunLookupClient | None = None,
) -> S3ArtifactProcessor:
    monkeypatch.setenv(_CACHE_DIR_VAR, str(tmp_path / "cache"))
    lookup = lookup_client or _FakeRunLookupClient(resolved_experiment_id)
    monkeypatch.setattr(
        s3_module,
        "_s3_client",
        lambda endpoint_url, region, path_style: client,
    )
    monkeypatch.setattr(s3_module, "_mlflow_client", lambda: lookup)
    return S3ArtifactProcessor(
        artifact_uri=artifact_uri,
        endpoint_url=_S3_ENDPOINT,
        local_cache_bytes=local_cache_bytes,
        upload_retries=upload_retries,
    )


def _processor_of_kind(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> ArtifactProcessor:
    if kind == "local":
        return LocalArtifactProcessor(artifact_loc=tmp_path / "local")
    if kind == "mlflow":
        return _mlflow_processor(tmp_path)
    s3 = _s3_processor(tmp_path, monkeypatch, _FakeS3Client())
    if kind == "s3":
        return s3
    return CompositeArtifactProcessor(processors=(s3,))


class TestProcessorProtocol:
    """Every backend is usable wherever an ``ArtifactProcessor`` is expected."""

    @pytest.mark.parametrize("kind", ["local", "mlflow", "s3", "composite"])
    def test_processor_implements_the_protocol(
        self, kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        processor = _processor_of_kind(kind, tmp_path, monkeypatch)
        assert isinstance(processor, ArtifactProcessor)


class TestMlflowByteLimit:
    """The MLflow backend declines checkpoint-sized objects above its limit."""

    def test_save_at_or_below_limit_is_accepted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        logged: list[tuple[str, bytes]] = []

        def fake_log_artifact(
            path: str, artifact_path: str = "", run_id: str | None = None
        ) -> None:
            logged.append((Path(path).name, Path(path).read_bytes()))

        monkeypatch.setattr(mlflow, "log_artifact", fake_log_artifact)
        processor = _mlflow_processor(tmp_path, limit=10_000)

        locator = processor.save(state=_checkpoint(), run_id="run-1", experiment_id="7")

        assert locator is not None
        assert Path(locator).is_file()
        # The staged serialised checkpoint is what reaches the backend.
        assert [name for name, _ in logged] == ["epoch-1.pt"]
        assert logged[0][1] == Path(locator).read_bytes()

    def test_save_above_limit_is_declined(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        logged: list[str] = []
        monkeypatch.setattr(
            mlflow,
            "log_artifact",
            lambda path, artifact_path="", run_id=None: logged.append(path),
        )
        processor = _mlflow_processor(tmp_path, limit=1)

        locator = processor.save(state=_checkpoint(), run_id="run-1", experiment_id="7")

        # ``None`` is the protocol's decline signal for a composite writer; the
        # staged copy must not be left behind either.
        assert locator is None
        assert logged == []
        assert not (tmp_path / "staging" / "run-1" / "epoch-1.pt").exists()

    def test_byte_limit_boundary_is_exact(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

        at_limit = _mlflow_processor(tmp_path, limit=serialized_bytes).save(
            state=_checkpoint(), run_id="run-at-limit", experiment_id="7"
        )
        above_limit = _mlflow_processor(tmp_path, limit=serialized_bytes - 1).save(
            state=_checkpoint(), run_id="run-above-limit", experiment_id="7"
        )

        assert at_limit is not None
        assert above_limit is None
        assert [Path(path).name for path in logged] == ["epoch-1.pt"]


class TestNamedArtifactMirroring:
    """Small named artifacts are mirrored with identical bytes on every backend."""

    def test_same_bytes_reach_local_and_mlflow(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = tmp_path / "upload-tmp"
        source.write_bytes(b"EXPERIMENT = True\n")
        mirrored: dict[str, bytes] = {}

        def fake_log_artifact(
            path: str, artifact_path: str = "", run_id: str | None = None
        ) -> None:
            mirrored[Path(path).name] = Path(path).read_bytes()

        monkeypatch.setattr(mlflow, "log_artifact", fake_log_artifact)
        local = LocalArtifactProcessor(artifact_loc=tmp_path / "local")
        mlflow_processor = _mlflow_processor(tmp_path)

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


class TestMlflowErrorNormalisation:
    """Only a genuine missing object becomes ``ArtifactNotFoundError``."""

    def _processor_with_client(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        client: _FakeMlflowClient,
    ) -> MLflowArtifactProcessor:
        monkeypatch.setattr(
            "neurogen.training.checkpointing.mlflow_store.MlflowClient",
            lambda: client,
        )
        return _mlflow_processor(tmp_path)

    def test_missing_named_artifact_is_normalized(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeMlflowClient(
            download_error=MlflowException(
                "artifact not found", error_code=RESOURCE_DOES_NOT_EXIST
            )
        )
        processor = self._processor_with_client(tmp_path, monkeypatch, client)

        with pytest.raises(ArtifactNotFoundError, match="experiment.py"):
            processor.download_artifact(
                name="experiment.py",
                run_id="run-1",
                experiment_id="7",
                dest=tmp_path / "dest",
            )

    def test_non_missing_error_propagates(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeMlflowClient(
            download_error=MlflowException(
                "permission denied", error_code=INVALID_PARAMETER_VALUE
            )
        )
        processor = self._processor_with_client(tmp_path, monkeypatch, client)

        with pytest.raises(MlflowException, match="permission denied"):
            processor.download_artifact(
                name="experiment.py",
                run_id="run-1",
                experiment_id="7",
                dest=tmp_path / "dest",
            )

    def test_missing_checkpoint_is_normalized(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeMlflowClient(
            download_error=MlflowException(
                "checkpoint not found", error_code=RESOURCE_DOES_NOT_EXIST
            )
        )
        processor = self._processor_with_client(tmp_path, monkeypatch, client)

        with pytest.raises(ArtifactNotFoundError):
            processor.load(
                ref=CheckpointRef(run_id="run-1", epoch=3),
                map_location=torch.device("cpu"),
            )
        assert client.downloads and client.downloads[0][1] == "epoch-3.pt"


class TestS3Layout:
    """Objects live at ``<prefix>/<experiment-id>/<run-id>/<name>``."""

    @pytest.mark.parametrize(
        ("artifact_uri", "prefix"),
        [
            pytest.param(
                "s3://artifact-bucket/checkpoints", "checkpoints", id="prefix"
            ),
            pytest.param("s3://artifact-bucket", "", id="no-prefix"),
        ],
    )
    def test_checkpoint_key_uses_numeric_experiment_id_and_run_id(
        self,
        artifact_uri: str,
        prefix: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        client = _FakeS3Client()
        processor = _s3_processor(
            tmp_path, monkeypatch, client, artifact_uri=artifact_uri
        )
        run_id = "3f7c2b04-9f5e-4d3a-8c1b-2a6e9d0f4c11"

        locator = processor.save(
            state=_checkpoint(7), run_id=run_id, experiment_id=_EXPERIMENT_ID
        )

        key = "/".join(
            part for part in (prefix, _EXPERIMENT_ID, run_id, "epoch-7.pt") if part
        )
        assert client.upload_calls == [("artifact-bucket", key)]
        assert locator == f"s3://artifact-bucket/{key}"

    def test_named_artifacts_use_stable_names_within_the_run_scope(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeS3Client()
        processor = _s3_processor(
            tmp_path, monkeypatch, client, artifact_uri="s3://artifact-bucket"
        )
        source = tmp_path / "model-source.py"
        source.write_bytes(b"MODEL = None\n")
        run_id = "0d1f8a76-2b4c-49e1-a3d5-6f7e8a9b0c12"
        names = ("experiment.py", "config_override.py", "model-source.py")

        locators = [
            processor.save_artifact(
                path=source,
                name=name,
                run_id=run_id,
                experiment_id=_EXPERIMENT_ID,
            )
            for name in names
        ]

        expected_keys = [f"{_EXPERIMENT_ID}/{run_id}/{name}" for name in names]
        assert [key for _, key in client.upload_calls] == expected_keys
        assert locators == [f"s3://artifact-bucket/{key}" for key in expected_keys]
        assert [key.rsplit("/", 1)[-1] for _, key in client.upload_calls] == list(names)


class TestS3RoundTrip:
    """Save then load through S3 reproduces the checkpoint and its cache state."""

    def test_round_trip_uses_exact_layout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeS3Client()
        processor = _s3_processor(tmp_path, monkeypatch, client)

        locator = processor.save(
            state=_checkpoint(3), run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
        )

        key = f"artifacts/{_EXPERIMENT_ID}/{_RUN_ID}/epoch-3.pt"
        assert locator == f"s3://bucket/{key}"
        assert key in [object_key for _, object_key in client.objects]
        local = _cached_checkpoint(tmp_path, _RUN_ID, 3)
        assert local.is_file()
        assert _upload_marker(local).is_file()

        # Force the read back through S3 rather than the local cache.
        local.unlink()
        _upload_marker(local).unlink()
        loaded = processor.load(
            ref=CheckpointRef(run_id=_RUN_ID, epoch=3),
            map_location=torch.device("cpu"),
        )

        assert loaded.epoch == 3
        assert torch.equal(loaded.model["weight"], torch.zeros(4))
        assert client.download_calls == [("bucket", key)]
        assert local.is_file()
        assert _upload_marker(local).is_file()
        assert processor.get_filesize(local) == len(client.objects[("bucket", key)])

    def test_unmarked_local_checkpoint_is_not_authoritative(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeS3Client()
        processor = _s3_processor(tmp_path, monkeypatch, client)
        processor.save(
            state=_checkpoint(1), run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
        )
        local = _cached_checkpoint(tmp_path, _RUN_ID, 1)
        _upload_marker(local).unlink()

        loaded = processor.load(
            ref=CheckpointRef(run_id=_RUN_ID, epoch=1),
            map_location=torch.device("cpu"),
        )

        assert loaded.epoch == 1
        assert client.download_calls == [
            ("bucket", f"artifacts/{_EXPERIMENT_ID}/{_RUN_ID}/epoch-1.pt")
        ]
        assert _upload_marker(local).is_file()


class TestS3ExperimentIdResolution:
    """Reads resolve a run's experiment id once and reuse it."""

    def test_run_experiment_id_is_resolved_once_per_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        lookup = _FakeRunLookupClient(_EXPERIMENT_ID)
        processor = _s3_processor(
            tmp_path,
            monkeypatch,
            _FakeS3Client(),
            lookup_client=lookup,
        )

        for epoch in (1, 2):
            with pytest.raises(ArtifactNotFoundError):
                processor.load(
                    ref=CheckpointRef(run_id=_RUN_ID, epoch=epoch),
                    map_location=torch.device("cpu"),
                )

        assert lookup.get_run_calls == [_RUN_ID]


class TestS3MissingObjectNormalisation:
    """A 404/NoSuchKey is "not here"; every other failure is fatal."""

    def test_missing_object_is_normalized_to_not_found(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeS3Client()
        processor = _s3_processor(tmp_path, monkeypatch, client)

        assert (
            processor.artifact_exists(
                name="experiment.py", run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
            )
            is False
        )
        with pytest.raises(ArtifactNotFoundError, match="experiment.py"):
            processor.download_artifact(
                name="experiment.py",
                run_id=_RUN_ID,
                experiment_id=_EXPERIMENT_ID,
                dest=tmp_path / "download",
            )
        with pytest.raises(ArtifactNotFoundError, match="epoch-5"):
            processor.load(
                ref=CheckpointRef(run_id=_RUN_ID, epoch=5),
                map_location=torch.device("cpu"),
            )

    def test_auth_and_connectivity_errors_are_fatal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeS3Client()
        processor = _s3_processor(tmp_path, monkeypatch, client)
        client.head_error = _FakeClientError("AccessDenied", 403)

        with pytest.raises(_FakeClientError, match="AccessDenied"):
            processor.artifact_exists(
                name="experiment.py", run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
            )

        client.head_error = None
        client.objects[
            ("bucket", f"artifacts/{_EXPERIMENT_ID}/{_RUN_ID}/epoch-1.pt")
        ] = b"remote"
        client.download_error = ConnectionError("endpoint unreachable")
        with pytest.raises(ConnectionError, match="unreachable"):
            processor.load(
                ref=CheckpointRef(run_id=_RUN_ID, epoch=1),
                map_location=torch.device("cpu"),
            )

    def test_nosuch_bucket_is_not_a_missing_object(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeS3Client()
        processor = _s3_processor(tmp_path, monkeypatch, client)
        client.head_error = _FakeClientError("NoSuchBucket", 404)

        with pytest.raises(_FakeClientError, match="NoSuchBucket"):
            processor.artifact_exists(
                name="experiment.py", run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
            )
        with pytest.raises(_FakeClientError, match="NoSuchBucket"):
            processor.download_artifact(
                name="experiment.py",
                run_id=_RUN_ID,
                experiment_id=_EXPERIMENT_ID,
                dest=tmp_path / "download",
            )


class TestS3UploadVerification:
    """Uploads are retried, then verified by size and ETag before marking."""

    def _epoch_key(self, epoch: int) -> tuple[str, str]:
        return ("bucket", f"artifacts/{_EXPERIMENT_ID}/{_RUN_ID}/epoch-{epoch}.pt")

    def test_bounded_retries_then_success(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeS3Client()
        client.pending_upload_errors = [ConnectionError("transient")] * 2
        processor = _s3_processor(
            tmp_path, monkeypatch, client, upload_retries=2
        )
        monkeypatch.setattr(s3_module.time, "sleep", lambda seconds: None)

        locator = processor.save(
            state=_checkpoint(1), run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
        )

        assert locator == f"s3://bucket/{self._epoch_key(1)[1]}"
        assert len(client.upload_calls) == 3
        assert self._epoch_key(1) in client.objects

    def test_exhausted_retries_name_key_and_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeS3Client()
        client.pending_upload_errors = [ConnectionError("transient")] * 3
        processor = _s3_processor(
            tmp_path, monkeypatch, client, upload_retries=2
        )
        monkeypatch.setattr(s3_module.time, "sleep", lambda seconds: None)

        with pytest.raises(
            RuntimeError,
            match=re.escape(self._epoch_key(1)[1]) + r".*run-abc",
        ):
            processor.save(
                state=_checkpoint(1), run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
            )

        assert len(client.upload_calls) == 3
        local = _cached_checkpoint(tmp_path, _RUN_ID, 1)
        assert local.is_file()
        assert not _upload_marker(local).exists()

    @pytest.mark.parametrize(
        ("failure", "match"),
        [
            pytest.param("content_length", "ContentLength", id="content-length"),
            pytest.param("etag", "ETag", id="etag"),
        ],
    )
    def test_upload_verification_failure_leaves_no_marker(
        self,
        failure: str,
        match: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        client = _FakeS3Client()
        processor = _s3_processor(tmp_path, monkeypatch, client)
        if failure == "content_length":
            client.content_length_delta = 1
        else:
            client.etag_overrides[self._epoch_key(1)] = '"deadbeef"'

        with pytest.raises(RuntimeError, match=match):
            processor.save(
                state=_checkpoint(1), run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
            )

        assert not _upload_marker(_cached_checkpoint(tmp_path, _RUN_ID, 1)).exists()

    def test_download_etag_mismatch_is_fatal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeS3Client()
        processor = _s3_processor(tmp_path, monkeypatch, client)
        processor.save(
            state=_checkpoint(1), run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
        )
        local = _cached_checkpoint(tmp_path, _RUN_ID, 1)
        local.unlink()
        _upload_marker(local).unlink()
        client.etag_overrides[self._epoch_key(1)] = '"deadbeef"'

        with pytest.raises(RuntimeError, match="ETag"):
            processor.load(
                ref=CheckpointRef(run_id=_RUN_ID, epoch=1),
                map_location=torch.device("cpu"),
            )

        assert not local.exists()


class TestS3LocalCacheRetention:
    """Pruning deletes only confirmed, marked checkpoints over the budget."""

    def test_prunes_only_marked_checkpoints_over_budget(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeS3Client()
        processor = _s3_processor(
            tmp_path, monkeypatch, client, local_cache_bytes=2000
        )

        processor.save(
            state=_checkpoint(1), run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
        )
        processor.save(
            state=_checkpoint(2), run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
        )

        first = _cached_checkpoint(tmp_path, _RUN_ID, 1)
        second = _cached_checkpoint(tmp_path, _RUN_ID, 2)
        assert not first.exists()
        assert not _upload_marker(first).exists()
        assert second.exists()
        assert _upload_marker(second).exists()
        # Pruning is local only; the uploaded object stays available for resume.
        assert (
            "bucket",
            f"artifacts/{_EXPERIMENT_ID}/{_RUN_ID}/epoch-1.pt",
        ) in client.objects

    def test_cache_debris_does_not_consume_the_budget(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeS3Client()
        processor = _s3_processor(
            tmp_path, monkeypatch, client, local_cache_bytes=3000
        )
        cache_dir = _run_cache(tmp_path, _RUN_ID)
        cache_dir.mkdir(parents=True)
        marked = cache_dir / "epoch-1.pt"
        marked.write_bytes(b"c" * 100)
        _upload_marker(marked).write_text("", encoding="utf-8")
        os.utime(_upload_marker(marked), (1, 1))
        temp_debris = cache_dir / "epoch-2-abc.pt.tmp"
        temp_debris.write_bytes(b"d" * 20_000)
        download_debris = cache_dir / "epoch-3-abc.pt.download"
        download_debris.write_bytes(b"e" * 20_000)

        processor.save(
            state=_checkpoint(4), run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
        )

        # Headroom is still available for the marked checkpoint: the debris is
        # neither budgeted nor deleted.
        assert marked.is_file()
        assert _upload_marker(marked).is_file()
        assert temp_debris.is_file()
        assert download_debris.is_file()

    def test_never_deletes_unmarked_checkpoints(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeS3Client()
        processor = _s3_processor(
            tmp_path, monkeypatch, client, local_cache_bytes=2500
        )
        cache_dir = _run_cache(tmp_path, _RUN_ID)
        cache_dir.mkdir(parents=True)
        uploading = cache_dir / "epoch-1.pt"
        uploading.write_bytes(b"u" * 5000)
        marked = cache_dir / "epoch-2.pt"
        marked.write_bytes(b"m" * 1641)
        _upload_marker(marked).write_text("", encoding="utf-8")
        os.utime(_upload_marker(marked), (1, 1))

        processor.save(
            state=_checkpoint(4), run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
        )

        # The unmarked file may still be uploading and is never a prune candidate.
        assert uploading.exists()
        assert not marked.exists()

    def test_keeps_an_oversized_checkpoint_until_s3_confirms_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeS3Client()
        processor = _s3_processor(
            tmp_path, monkeypatch, client, local_cache_bytes=2500
        )
        cache_dir = _run_cache(tmp_path, _RUN_ID)
        cache_dir.mkdir(parents=True)
        oversized = cache_dir / "epoch-3.pt"
        oversized.write_bytes(b"o" * 5000)
        _upload_marker(oversized).write_text("", encoding="utf-8")
        os.utime(_upload_marker(oversized), (1, 1))

        processor.save(
            state=_checkpoint(4), run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
        )

        assert oversized.exists()  # S3 presence was not confirmed

        client.objects[
            ("bucket", f"artifacts/{_EXPERIMENT_ID}/{_RUN_ID}/epoch-3.pt")
        ] = b"remote"
        processor.save(
            state=_checkpoint(5), run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
        )

        assert not oversized.exists()
        assert not _upload_marker(oversized).exists()


class _StubProcessor:
    """Records protocol calls and returns canned results."""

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


class TestCompositeFanOut:
    """Writes reach every accepting child; reads stop at the first hit."""

    def test_save_fans_out_and_returns_first_accepting_locator(
        self, tmp_path: Path
    ) -> None:
        declining = _StubProcessor(name="declining", save_locator=None)
        accepting = _StubProcessor(name="accepting", save_locator="s3://bucket/key")
        composite = CompositeArtifactProcessor(processors=(declining, accepting))

        locator = composite.save(
            state=_checkpoint(), run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
        )

        assert locator == "s3://bucket/key"
        assert declining.save_calls == 1
        assert accepting.save_calls == 1

    def test_save_artifact_fans_out_in_order_and_returns_first_locator(
        self, tmp_path: Path
    ) -> None:
        source = tmp_path / "experiment.py"
        source.write_text("EXPERIMENT = None\n", encoding="utf-8")
        declining = _StubProcessor(name="declining", artifact_locator=None)
        accepting = _StubProcessor(name="accepting", artifact_locator="s3://bucket/key")
        composite = CompositeArtifactProcessor(processors=(declining, accepting))

        locator = composite.save_artifact(
            path=source,
            name="experiment.py",
            run_id=_RUN_ID,
            experiment_id=_EXPERIMENT_ID,
        )

        assert locator == "s3://bucket/key"
        assert declining.artifact_calls == ["experiment.py"]
        assert accepting.artifact_calls == ["experiment.py"]

    def test_load_stops_at_first_hit_and_logs_the_serving_child(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        messages: list[str] = []
        monkeypatch.setattr(
            composite_module.logger,
            "info",
            lambda message, *args: messages.append(message % args),
        )
        first = _StubProcessor(
            name="first", load_error=ArtifactNotFoundError("not in S3")
        )
        second = _StubProcessor(name="second", checkpoint=_checkpoint(4))
        third = _StubProcessor(name="third", checkpoint=_checkpoint(5))
        composite = CompositeArtifactProcessor(processors=(first, second, third))

        checkpoint = composite.load(
            ref=CheckpointRef(run_id=_RUN_ID, epoch=4),
            map_location=torch.device("cpu"),
        )

        assert checkpoint.epoch == 4
        assert first.load_calls == 1
        assert second.load_calls == 1
        assert third.load_calls == 0
        assert any(
            "_StubProcessor" in message and "served" in message
            for message in messages
        )

    def test_artifact_reads_fall_through_on_missing_only(
        self, tmp_path: Path
    ) -> None:
        missing = _StubProcessor(
            name="s3", load_error=ArtifactNotFoundError("missing"), exists=False
        )
        serving = _StubProcessor(name="mlflow", exists=True)
        composite = CompositeArtifactProcessor(processors=(missing, serving))

        downloaded = composite.download_artifact(
            name="experiment.py",
            run_id=_RUN_ID,
            experiment_id=_EXPERIMENT_ID,
            dest=tmp_path / "download",
        )

        assert downloaded.read_text() == "mlflow"
        assert missing.download_calls == 1
        assert serving.download_calls == 1
        assert composite.artifact_exists(
            name="experiment.py", run_id=_RUN_ID, experiment_id=_EXPERIMENT_ID
        )


class TestCompositeErrorPropagation:
    """A broken backend is never silently bypassed."""

    def test_non_missing_errors_do_not_fall_through(self, tmp_path: Path) -> None:
        first = _StubProcessor(
            name="s3", load_error=PermissionError("access denied")
        )
        second = _StubProcessor(name="mlflow", checkpoint=_checkpoint())
        composite = CompositeArtifactProcessor(processors=(first, second))

        with pytest.raises(PermissionError, match="access denied"):
            composite.load(
                ref=CheckpointRef(run_id=_RUN_ID, epoch=1),
                map_location=torch.device("cpu"),
            )
        assert second.load_calls == 0

    def test_bucket_level_404_does_not_fall_through(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _FakeS3Client()
        client.head_error = _FakeClientError("NoSuchBucket", 404)
        s3_processor = _s3_processor(tmp_path, monkeypatch, client)
        fallback = _StubProcessor(name="mlflow", checkpoint=_checkpoint(), exists=True)
        composite = CompositeArtifactProcessor(processors=(s3_processor, fallback))

        with pytest.raises(_FakeClientError, match="NoSuchBucket"):
            composite.load(
                ref=CheckpointRef(run_id=_RUN_ID, epoch=1),
                map_location=torch.device("cpu"),
            )
        with pytest.raises(_FakeClientError, match="NoSuchBucket"):
            composite.download_artifact(
                name="experiment.py",
                run_id=_RUN_ID,
                experiment_id=_EXPERIMENT_ID,
                dest=tmp_path / "download",
            )

        assert fallback.load_calls == 0
        assert fallback.download_calls == 0

    def test_s3_first_read_falls_back_to_real_mlflow_and_logs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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


class _RecordingCheckpoints:
    def __init__(self) -> None:
        self.save_calls: list[dict[str, Any]] = []

    def save(self, *, state: Checkpoint, run_id: str, experiment_id: str) -> str:
        self.save_calls.append(
            {"run_id": run_id, "experiment_id": experiment_id, "epoch": state.epoch}
        )
        return "checkpoint"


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


def _engine_experiment() -> SimpleNamespace:
    loader = _FakeLoader()
    return SimpleNamespace(
        epochs=1,
        checkpoint_interval=1,
        eval_interval=0,
        train_loader=loader,
        val_loader=loader,
        model=SimpleNamespace(state_dict=lambda: {}),
        strategy=SimpleNamespace(
            scheduler=SimpleNamespace(state_dict=lambda: {}),
            optimizer=SimpleNamespace(state_dict=lambda: {}),
            start_epoch=lambda epoch: None,
            training_step=lambda batch: None,
            scheduler_step=lambda: None,
            validation_step=lambda batch: None,
            flush_metrics=lambda: None,
            close=lambda: None,
        ),
        tracker=_FakeTracker(),
        checkpoints=_RecordingCheckpoints(),
    )


class TestEngineCheckpointWiring:
    """The engine hands the checkpoint processor the run's explicit ids."""

    def test_explicit_experiment_id_reaches_save(
        self, monkeypatch: pytest.MonkeyPatch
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


_BUILTINS = [rhae, rhlm, rhae_gen_base]
_S3_SOURCE = {
    "endpoint_url": _S3_ENDPOINT,
    "region": "auto",
    "path_style": True,
    "staging_dir": "/workspace/data-staging",
}


class TestBuiltinArtifactStacks:
    """The shipped experiments build the explicit processor stack."""

    @pytest.fixture(autouse=True)
    def _skip_mlflow_client(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Construct processors without touching a tracking server."""
        monkeypatch.setattr(
            MLflowArtifactProcessor, "__post_init__", lambda self: None
        )

    @pytest.mark.parametrize("module", _BUILTINS)
    def test_mlflow_uri_builds_an_mlflow_processor(self, module) -> None:
        env = Env(tracking_uri="sqlite:///mlflow.db", artifact_uri="mlflow://")

        processor = module._build_checkpoints(env, "demo")

        assert isinstance(processor, MLflowArtifactProcessor)
        assert processor.tracking_uri == "sqlite:///mlflow.db"
        assert processor.experiment_name == "demo"
        assert processor.max_object_bytes == module.CHECKPOINT_MLFLOW_LIMIT
        assert module.CHECKPOINT_MLFLOW_LIMIT == 512 * 1024**2

    @pytest.mark.parametrize("module", _BUILTINS)
    def test_s3_uri_builds_the_explicit_composite(self, module) -> None:
        env = Env(
            tracking_uri="sqlite:///mlflow.db",
            artifact_uri="s3://artifact-bucket/prefix",
            source={"s3": dict(_S3_SOURCE)},
        )

        processor = module._build_checkpoints(env, "demo")

        assert isinstance(processor, CompositeArtifactProcessor)
        s3, mlflow = processor.processors
        assert isinstance(s3, S3ArtifactProcessor)
        assert isinstance(mlflow, MLflowArtifactProcessor)
        assert s3.artifact_uri == "s3://artifact-bucket/prefix"
        assert s3.endpoint_url == _S3_ENDPOINT
        assert s3.region == "auto"
        assert s3.path_style is True
        assert s3.local_cache_bytes == module.LOCAL_CHECKPOINT_BYTES
        assert module.LOCAL_CHECKPOINT_BYTES == 20 * 1024**3
        assert mlflow.max_object_bytes == module.CHECKPOINT_MLFLOW_LIMIT

    @pytest.mark.parametrize("module", _BUILTINS)
    @pytest.mark.parametrize(
        ("uri", "canonical"),
        [
            pytest.param("MLFLOW://", "mlflow://", id="mlflow-scheme"),
            pytest.param(
                "S3://Artifact-Bucket/Prefix",
                "s3://Artifact-Bucket/Prefix",
                id="s3-scheme",
            ),
        ],
    )
    def test_mixed_case_uri_scheme_builds_the_same_stack(
        self, module, uri: str, canonical: str
    ) -> None:
        env = Env(
            tracking_uri="sqlite:///mlflow.db",
            artifact_uri=uri,
            source={"s3": dict(_S3_SOURCE)},
        )

        processor = module._build_checkpoints(env, "demo")

        if canonical == "mlflow://":
            assert isinstance(processor, MLflowArtifactProcessor)
        else:
            s3, mlflow = processor.processors
            assert isinstance(s3, S3ArtifactProcessor)
            assert isinstance(mlflow, MLflowArtifactProcessor)
            # Only the scheme is normalised; bucket and prefix keep their case.
            assert s3.artifact_uri == "s3://Artifact-Bucket/Prefix"

    @pytest.mark.parametrize("module", _BUILTINS)
    def test_s3_uri_without_transport_settings_fails_clearly(self, module) -> None:
        env = Env(
            tracking_uri="sqlite:///mlflow.db",
            artifact_uri="s3://artifact-bucket/prefix",
        )

        with pytest.raises(ValueError, match=r"\[source\.s3\]\.endpoint_url"):
            module._build_checkpoints(env, "demo")

    @pytest.mark.parametrize(
        "filename",
        ["builtin_experiment.py.tmpl", "local_experiment.py.tmpl"],
    )
    def test_scaffold_templates_name_the_explicit_stack(self, filename: str) -> None:
        template = (
            _REPO_ROOT
            / "src"
            / "neurogen"
            / "examples"
            / "classification"
            / filename
        ).read_text(encoding="utf-8")

        assert "MlflowLocalArtifactProcessor" not in template
        for name in (
            "CompositeArtifactProcessor",
            "S3ArtifactProcessor",
            "MLflowArtifactProcessor",
            "LOCAL_CHECKPOINT_BYTES",
            "CHECKPOINT_MLFLOW_LIMIT",
        ):
            assert name in template
        assert "--artifact-loc" not in template
