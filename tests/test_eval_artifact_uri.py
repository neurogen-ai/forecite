"""Eval's artifact-URI resolution and read-stack selection.

An eval run reads where the *training* run wrote: the explicit
``--artifact-uri`` first, then the ``ARTIFACT_URI`` the run's uploaded config
artifact records, and otherwise fails. Resolving that value is a metadata
bootstrap through MLflow only; the checkpoint backend is always the resolved
URI, never a default.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurogen.config.env import Env
from neurogen.training.checkpointing import (
    ArtifactNotFoundError,
    CompositeArtifactProcessor,
    MLflowArtifactProcessor,
    S3ArtifactProcessor,
)
from neurogen.training.pipeline import EvalJob
from neurogen.training.pipeline.eval import (
    build_read_processor,
    read_artifact_uri,
    resolve_artifact_uri,
    run_eval_pipeline,
)
from neurogen.training.pipeline.train import (
    ARTIFACT_URI_VAR,
    CONFIG_ARTIFACT_NAME,
)

_S3_SOURCE = {
    "endpoint_url": "https://objects.example.invalid",
    "region": "auto",
    "path_style": True,
    "staging_dir": "/workspace/data-staging",
}


def _env(**source: object) -> Env:
    return Env(
        tracking_uri="sqlite:///mlflow.db",
        artifact_uri="mlflow://",
        source=dict(source) if source else {},
    )


def _job(**kwargs: object) -> EvalJob:
    return EvalJob(
        run_id="train-run-1",
        epoch=3,
        env=_env(),
        **kwargs,
    )


class _FakeReader:
    """Stand-in for the MLflow metadata reader."""

    def __init__(
        self,
        config: bytes | None,
        *,
        exists: bool = False,
        fail_on_exists: bool = False,
    ) -> None:
        self.config = config
        self.recorded_exists = exists
        self.fail_on_exists = fail_on_exists
        self.downloads: list[str] = []

    def download_artifact(
        self,
        *,
        name: str,
        run_id: str,
        experiment_id: str,
        dest: Path,
    ) -> Path:
        self.downloads.append(name)
        if self.config is None:
            raise ArtifactNotFoundError(f"Artifact {name!r} not found")
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / name
        target.write_bytes(self.config)
        return target

    def artifact_exists(
        self, *, name: str, run_id: str, experiment_id: str
    ) -> bool:
        if self.fail_on_exists:
            raise AssertionError("a fallback read must not be reached")
        return self.recorded_exists


class TestReadArtifactUri:
    def test_reads_the_appended_assignment(self, tmp_path: Path) -> None:
        path = tmp_path / CONFIG_ARTIFACT_NAME
        path.write_text(
            "EPOCHS = 2\n"
            f'{ARTIFACT_URI_VAR} = "s3://artifact-bucket/prefix"\n',
            encoding="utf-8",
        )

        assert read_artifact_uri(path) == "s3://artifact-bucket/prefix"

    def test_last_module_level_assignment_wins(self, tmp_path: Path) -> None:
        path = tmp_path / CONFIG_ARTIFACT_NAME
        path.write_text(
            f'{ARTIFACT_URI_VAR} = "mlflow://"\n'
            f'{ARTIFACT_URI_VAR} = "s3://artifact-bucket"\n',
            encoding="utf-8",
        )

        assert read_artifact_uri(path) == "s3://artifact-bucket"

    def test_trailing_bare_annotation_keeps_the_earlier_assignment(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / CONFIG_ARTIFACT_NAME
        path.write_text(
            f'{ARTIFACT_URI_VAR} = "s3://artifact-bucket/prefix"\n'
            f"{ARTIFACT_URI_VAR}: str\n",
            encoding="utf-8",
        )

        # A bare annotation declares the name without assigning it, so it
        # must not erase the earlier value.
        assert read_artifact_uri(path) == "s3://artifact-bucket/prefix"

    def test_missing_assignment_is_none(self, tmp_path: Path) -> None:
        path = tmp_path / CONFIG_ARTIFACT_NAME
        path.write_text("EPOCHS = 2\n", encoding="utf-8")

        assert read_artifact_uri(path) is None

    def test_non_literal_assignment_is_not_guessed(self, tmp_path: Path) -> None:
        path = tmp_path / CONFIG_ARTIFACT_NAME
        path.write_text(
            f"{ARTIFACT_URI_VAR} = ''.join(['s3://', 'bucket'])\n",
            encoding="utf-8",
        )

        assert read_artifact_uri(path) is None

    def test_recovery_does_not_execute_the_artifact(self, tmp_path: Path) -> None:
        marker = tmp_path / "executed"
        path = tmp_path / CONFIG_ARTIFACT_NAME
        path.write_text(
            "from pathlib import Path\n"
            f"Path({str(marker)!r}).write_text('ran')\n"
            f'{ARTIFACT_URI_VAR} = "s3://artifact-bucket/prefix"\n',
            encoding="utf-8",
        )

        assert read_artifact_uri(path) == "s3://artifact-bucket/prefix"
        assert not marker.exists()


class TestResolveArtifactUri:
    def test_explicit_override_wins_without_recovery(
        self, tmp_path: Path
    ) -> None:
        reader = _FakeReader(f'{ARTIFACT_URI_VAR} = "mlflow://"\n'.encode())

        uri = resolve_artifact_uri(
            explicit="s3://explicit-bucket/prefix",
            run_id="train-run-1",
            experiment_id="7",
            config_reader=reader,
            dest=tmp_path,
        )

        assert uri == "s3://explicit-bucket/prefix"
        assert reader.downloads == []

    def test_recorded_uri_is_used(self, tmp_path: Path) -> None:
        reader = _FakeReader(
            f'{ARTIFACT_URI_VAR} = "s3://artifact-bucket/prefix"\n'.encode()
        )

        uri = resolve_artifact_uri(
            explicit="",
            run_id="train-run-1",
            experiment_id="7",
            config_reader=reader,
            dest=tmp_path,
        )

        assert uri == "s3://artifact-bucket/prefix"
        assert reader.downloads == [CONFIG_ARTIFACT_NAME]

    def test_explicit_override_canonicalizes_the_scheme(
        self, tmp_path: Path
    ) -> None:
        reader = _FakeReader(f'{ARTIFACT_URI_VAR} = "mlflow://"\n'.encode())

        uri = resolve_artifact_uri(
            explicit="S3://Explicit-Bucket/Prefix",
            run_id="train-run-1",
            experiment_id="7",
            config_reader=reader,
            dest=tmp_path,
        )

        assert uri == "s3://Explicit-Bucket/Prefix"

    def test_recorded_uri_canonicalizes_the_scheme(
        self, tmp_path: Path
    ) -> None:
        reader = _FakeReader(
            f'{ARTIFACT_URI_VAR} = "S3://Artifact-Bucket/Prefix"\n'.encode()
        )

        uri = resolve_artifact_uri(
            explicit="",
            run_id="train-run-1",
            experiment_id="7",
            config_reader=reader,
            dest=tmp_path,
        )

        assert uri == "s3://Artifact-Bucket/Prefix"

    def test_no_config_artifact_fails_naming_the_flag(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="--artifact-uri") as excinfo:
            resolve_artifact_uri(
                explicit="",
                run_id="train-run-1",
                experiment_id="7",
                config_reader=_FakeReader(None),
                dest=tmp_path,
            )
        assert "0.12.0" in str(excinfo.value)

    def test_legacy_artifact_without_uri_fails_naming_the_flag(
        self, tmp_path: Path
    ) -> None:
        reader = _FakeReader(b"EPOCHS = 2\n")

        with pytest.raises(ValueError, match="--artifact-uri") as excinfo:
            resolve_artifact_uri(
                explicit="",
                run_id="train-run-1",
                experiment_id="7",
                config_reader=reader,
                dest=tmp_path,
            )
        assert ARTIFACT_URI_VAR in str(excinfo.value)


class TestBuildReadProcessor:
    def test_mlflow_uri_reads_through_the_mlflow_reader(self) -> None:
        reader = _FakeReader(None)

        assert (
            build_read_processor(
                artifact_uri="mlflow://", env=_env(), mlflow_reader=reader
            )
            is reader
        )

    def test_s3_uri_reads_s3_first_with_the_mlflow_fallback(self) -> None:
        reader = _FakeReader(None)

        processor = build_read_processor(
            artifact_uri="s3://artifact-bucket/prefix",
            env=_env(s3=dict(_S3_SOURCE)),
            mlflow_reader=reader,
        )

        assert isinstance(processor, CompositeArtifactProcessor)
        s3, fallback = processor.processors
        assert isinstance(s3, S3ArtifactProcessor)
        assert s3.artifact_uri == "s3://artifact-bucket/prefix"
        assert s3.endpoint_url == "https://objects.example.invalid"
        assert fallback is reader

    def test_s3_uri_without_transport_settings_fails_clearly(self) -> None:
        with pytest.raises(ValueError, match=r"\[source\.s3\]\.endpoint_url"):
            build_read_processor(
                artifact_uri="s3://artifact-bucket/prefix",
                env=_env(),
                mlflow_reader=_FakeReader(None),
            )

    def test_unsupported_scheme_fails_clearly(self) -> None:
        with pytest.raises(ValueError, match="Unsupported artifact URI"):
            build_read_processor(
                artifact_uri="http://server/artifacts",
                env=_env(),
                mlflow_reader=_FakeReader(None),
            )

    def test_s3_serves_before_the_mlflow_mirror(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reader = _FakeReader(None, fail_on_exists=True)
        processor = build_read_processor(
            artifact_uri="s3://artifact-bucket/prefix",
            env=_env(s3=dict(_S3_SOURCE)),
            mlflow_reader=reader,
        )
        monkeypatch.setattr(
            S3ArtifactProcessor,
            "artifact_exists",
            lambda self, *, name, run_id, experiment_id: True,
        )

        assert processor.artifact_exists(
            name="experiment.py", run_id="train-run-1", experiment_id="7"
        )

    def test_s3_miss_falls_back_to_the_mlflow_mirror(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reader = _FakeReader(None, exists=True)
        processor = build_read_processor(
            artifact_uri="s3://artifact-bucket/prefix",
            env=_env(s3=dict(_S3_SOURCE)),
            mlflow_reader=reader,
        )
        monkeypatch.setattr(
            S3ArtifactProcessor,
            "artifact_exists",
            lambda self, *, name, run_id, experiment_id: False,
        )

        assert processor.artifact_exists(
            name="experiment.py", run_id="train-run-1", experiment_id="7"
        )


class TestEvalAppArtifactUri:
    def test_artifact_uri_flag_reaches_the_eval_job(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from typer.testing import CliRunner

        import neurogen.cli as main
        from neurogen.runtime.base import RunResult

        captured: list[EvalJob] = []

        class _CapturingRuntime:
            def run_eval(self, job: EvalJob) -> RunResult:
                captured.append(job)
                return RunResult(run_id="captured", status="completed")

        monkeypatch.setattr(
            "neurogen.runtime.factory.build_runtime",
            lambda name, env: _CapturingRuntime(),
        )

        result = CliRunner().invoke(
            main.app,
            [
                "-e",
                "neurogen:rhae",
                "eval",
                "--run-id",
                "run-1",
                "--epoch",
                "0",
                "--artifact-uri",
                "S3://Bucket/Prefix",
            ],
        )

        assert result.exit_code == 0, result.output
        assert captured[0].artifact_uri == "S3://Bucket/Prefix"


class TestEvalPipelineResolution:
    """The pipeline resolves before it touches the experiment file."""

    @pytest.fixture(autouse=True)
    def _stub_tracking(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            MLflowArtifactProcessor, "__post_init__", lambda self: None
        )
        monkeypatch.setattr(
            "neurogen.training.pipeline.eval.MlflowClient.get_run",
            lambda self, run_id: SimpleNamespace(
                info=SimpleNamespace(experiment_id="7")
            ),
        )

    def test_recorded_uri_selects_the_s3_first_stack(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        config = (
            f'{ARTIFACT_URI_VAR} = "s3://artifact-bucket/prefix"\n'.encode()
        )
        downloads: list[str] = []

        def fake_download(
            self: object,
            *,
            name: str,
            run_id: str,
            experiment_id: str,
            dest: Path,
        ) -> Path:
            downloads.append(name)
            dest.mkdir(parents=True, exist_ok=True)
            target = dest / name
            target.write_bytes(config)
            return target

        s3_reads: list[str] = []

        def fake_exists(
            self: object, *, name: str, run_id: str, experiment_id: str
        ) -> bool:
            s3_reads.append(name)
            return False

        monkeypatch.setattr(
            MLflowArtifactProcessor, "download_artifact", fake_download
        )
        monkeypatch.setattr(
            MLflowArtifactProcessor,
            "artifact_exists",
            lambda self, *, name, run_id, experiment_id: False,
        )
        monkeypatch.setattr(S3ArtifactProcessor, "artifact_exists", fake_exists)

        job = replace(
            _job(temp_dir=str(tmp_path)), eval_run_id="eval-run-1"
        )
        job = replace(job, env=_env(s3=dict(_S3_SOURCE)))

        with pytest.raises(ValueError, match="No experiment file found"):
            run_eval_pipeline(job)

        assert downloads == [CONFIG_ARTIFACT_NAME]
        assert s3_reads == ["experiment.py"]

    def test_explicit_override_skips_recovery(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        def no_recovery(*args: object, **kwargs: object) -> Path:
            raise AssertionError("explicit --artifact-uri must not recover")

        monkeypatch.setattr(
            MLflowArtifactProcessor, "download_artifact", no_recovery
        )
        monkeypatch.setattr(
            MLflowArtifactProcessor,
            "artifact_exists",
            lambda self, *, name, run_id, experiment_id: False,
        )

        job = replace(
            _job(temp_dir=str(tmp_path)),
            eval_run_id="eval-run-1",
            artifact_uri="mlflow://",
        )

        with pytest.raises(ValueError, match="No experiment file found"):
            run_eval_pipeline(job)

    def test_neither_available_fails_before_the_experiment_lookup(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        def missing_config(*args: object, **kwargs: object) -> Path:
            raise ArtifactNotFoundError("no config artifact")

        def must_not_look_up(*args: object, **kwargs: object) -> bool:
            raise AssertionError("resolution must fail before experiment.py")

        monkeypatch.setattr(
            MLflowArtifactProcessor, "download_artifact", missing_config
        )
        monkeypatch.setattr(
            MLflowArtifactProcessor, "artifact_exists", must_not_look_up
        )

        job = replace(_job(temp_dir=str(tmp_path)), eval_run_id="eval-run-1")

        with pytest.raises(ValueError, match="--artifact-uri"):
            run_eval_pipeline(job)
