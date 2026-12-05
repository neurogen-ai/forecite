"""S3 artifact layout: numeric experiment ids, run ids, and stable names."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from neurogen.training.checkpointing import Checkpoint, S3ArtifactProcessor
from neurogen.training.checkpointing import s3 as s3_module


class _RecordingS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.uploads: list[tuple[str, str]] = []

    def upload_file(
        self,
        Filename: str,
        Bucket: str,
        Key: str,
        ExtraArgs: dict[str, Any] | None = None,
        Config: Any = None,
    ) -> None:
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()
        self.uploads.append((Bucket, Key))

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise FileNotFoundError(Key)
        return {"ContentLength": len(self.objects[(Bucket, Key)])}


def _processor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: _RecordingS3Client,
    artifact_uri: str,
) -> S3ArtifactProcessor:
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(
        s3_module,
        "_s3_client",
        lambda endpoint_url, region, path_style: client,
    )
    return S3ArtifactProcessor(
        artifact_uri=artifact_uri,
        endpoint_url="https://objects.example.invalid",
    )


def _checkpoint(epoch: int) -> Checkpoint:
    return Checkpoint(
        model={"weight": torch.zeros(2)},
        optimizer=None,
        scheduler=None,
        epoch=epoch,
        rng=None,
    )


def test_checkpoint_key_uses_prefix_numeric_experiment_id_and_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _RecordingS3Client()
    processor = _processor(
        tmp_path,
        monkeypatch,
        client,
        "s3://artifact-bucket/checkpoints",
    )
    run_id = "3f7c2b04-9f5e-4d3a-8c1b-2a6e9d0f4c11"

    locator = processor.save(
        state=_checkpoint(7), run_id=run_id, experiment_id="42"
    )

    key = f"checkpoints/42/{run_id}/epoch-7.pt"
    assert client.uploads == [("artifact-bucket", key)]
    assert locator == f"s3://artifact-bucket/{key}"


def test_named_artifacts_use_stable_names_within_the_run_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _RecordingS3Client()
    processor = _processor(
        tmp_path, monkeypatch, client, "s3://artifact-bucket"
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
            experiment_id="42",
        )
        for name in names
    ]

    expected_keys = [f"42/{run_id}/{name}" for name in names]
    assert [key for _, key in client.uploads] == expected_keys
    assert locators == [
        f"s3://artifact-bucket/{key}" for key in expected_keys
    ]
    assert [key.rsplit("/", 1)[-1] for _, key in client.uploads] == list(names)
