"""Tests for the read-only ``source`` discovery app."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from typer.testing import CliRunner

from neurogen.apps.source import app
from neurogen.config.env import Env
from neurogen.data.sources.s3 import S3SourceHandler

runner = CliRunner()


def _env(tmp_path: Path, **source: object) -> Env:
    base = {
        "default": "local",
        "local": {"base_dir": str(tmp_path / "data")},
        "modal": {"volume": "test-volume"},
    }
    base.update(source)
    return Env(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        artifact_uri="mlflow://",
        source=base,
    )


@pytest.fixture
def patched_env(monkeypatch: pytest.MonkeyPatch):
    def install(env: Env) -> None:
        monkeypatch.setattr(
            "neurogen.apps.source.load_env_for_ctx", lambda _obj: env
        )

    return install


def test_list_reports_default_and_sections_without_validation(
    tmp_path: Path, patched_env
) -> None:
    env = _env(
        tmp_path,
        local={"base_dir": str(tmp_path / "does-not-exist")},
        s3={"endpoint_url": "https://objects.example.invalid"},
    )
    patched_env(env)

    result = runner.invoke(app, ["list"])

    assert result.exit_code == 0, result.output
    assert "default: local" in result.output
    assert "[source.local]:" in result.output
    assert "[source.s3]:" in result.output
    assert "does-not-exist" in result.output


def test_list_json_is_machine_readable(tmp_path: Path, patched_env) -> None:
    patched_env(_env(tmp_path))

    result = runner.invoke(app, ["list", "--json"])

    assert result.exit_code == 0, result.output
    assert '"default": "local"' in result.output
    assert '"local"' in result.output


def test_check_reports_a_local_dataset(tmp_path: Path, patched_env) -> None:
    data = tmp_path / "data" / "train"
    data.mkdir(parents=True)
    (data / "part.0.parquet").write_bytes(b"x")
    patched_env(_env(tmp_path))

    result = runner.invoke(app, ["check", "train"])

    assert result.exit_code == 0, result.output
    assert "backend: local" in result.output
    assert f"resolved path: {data}" in result.output
    assert "parquet files: 1" in result.output


def test_check_s3_does_not_validate_local_base_dir(
    tmp_path: Path, patched_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _env(
        tmp_path,
        local={"base_dir": str(tmp_path / "no-such-local-dir")},
        s3={
            "endpoint_url": "https://objects.example.invalid",
            "staging_dir": str(tmp_path / "staging"),
            "max_workers": 1,
        },
    )
    patched_env(env)

    class FakeS3:
        def list_objects_v2(self, **kwargs: object) -> dict[str, object]:
            return {
                "Contents": [
                    {
                        "Key": "prefix/a.parquet",
                        "Size": 1,
                        "ETag": '"0cc175b9c0f1b6a831c399e269772661"',
                    }
                ],
                "IsTruncated": False,
            }

        def get_object(self, **kwargs: object) -> dict[str, object]:
            return {
                "ContentLength": 1,
                "ETag": '"0cc175b9c0f1b6a831c399e269772661"',
                "Body": io.BytesIO(b"a"),
            }

    monkeypatch.setattr(
        S3SourceHandler, "_client", lambda self: FakeS3()
    )

    result = runner.invoke(app, ["check", "s3://bucket/prefix"])

    assert result.exit_code == 0, result.output
    assert "backend: s3" in result.output
    assert "resolved path:" in result.output
    assert "parquet files: 1" in result.output


def test_check_prints_the_canonical_error_for_a_missing_dataset(
    tmp_path: Path, patched_env
) -> None:
    (tmp_path / "data").mkdir()
    patched_env(_env(tmp_path))

    result = runner.invoke(app, ["check", "train"])

    assert result.exit_code == 1
    assert "Source resolution failed." in result.output
    assert "config: [source.local]" in result.output
    assert "dataset directory does not exist" in result.output
    assert "Traceback" not in result.output


def test_check_output_does_not_require_the_dataset_to_exist(
    tmp_path: Path, patched_env
) -> None:
    (tmp_path / "data").mkdir()
    patched_env(_env(tmp_path))

    result = runner.invoke(app, ["check", "--purpose", "output", "new-dataset"])

    assert result.exit_code == 0, result.output
    assert "purpose: output" in result.output
    assert "exists: False" in result.output
