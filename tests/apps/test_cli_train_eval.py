"""The ``train`` and ``eval`` CLI apps.

``train``: the ``--config`` source flag (0.9.0 config-override expansion), the
retired ``--config-file`` spelling, and the early-stop help surface.

``eval``: an eval run reads where the *training* run wrote — the explicit
``--artifact-uri`` first, then the ``ARTIFACT_URI`` that the run's uploaded
config artifact records, and otherwise fails. Resolving that value is a
metadata bootstrap through MLflow only; the checkpoint backend is always the
resolved URI, never a default.

Both apps stamp the same config identity on the job they hand the runtime.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import neurogen.cli as main
from neurogen.apps.train import app as train_app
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
from neurogen.runtime.base import RunResult

runner = CliRunner()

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


class _CapturingRuntime:
    """Records the job either app dispatches and reports a completed run."""

    def __init__(self) -> None:
        self.job: object | None = None

    def run_train(self, job: object) -> RunResult:
        self.job = job
        return RunResult(run_id="captured", status="completed")

    def run_eval(self, job: object) -> RunResult:
        self.job = job
        return RunResult(run_id="captured", status="completed")


def _capture(monkeypatch: pytest.MonkeyPatch) -> _CapturingRuntime:
    runtime = _CapturingRuntime()
    monkeypatch.setattr(
        "neurogen.runtime.factory.build_runtime", lambda name, env: runtime
    )
    return runtime


class TestTrainConfigFlag:
    def test_missing_config_path_is_a_parameter_error(self) -> None:
        result = runner.invoke(
            train_app,
            [
                "-e",
                "neurogen:rhae",
                "--name",
                "cli-probe",
                "--config",
                "/nonexistent/config.py",
            ],
        )
        assert result.exit_code != 0
        assert "Config file not found" in result.output

    def test_the_retired_config_file_flag_is_rejected(self) -> None:
        result = runner.invoke(train_app, ["--config-file", "/tmp/config.py"])
        assert result.exit_code != 0
        assert "--config-file" in result.output


class TestTrainHelpSurface:
    def test_help_lists_config_and_the_new_early_stop_flags(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import typer.rich_utils

        # Widen the help panel so rich does not ellipsise the long option names.
        monkeypatch.setattr(typer.rich_utils, "MAX_WIDTH", 240)
        result = runner.invoke(train_app, ["--help"])
        assert result.exit_code == 0
        assert "--config" in result.output
        assert "--config-file" not in result.output
        for flag in (
            "--early-stop",
            "--early-stop-threshold",
            "--early-stop-patience",
            "--early-stop-mode",
            "--early-stop-auto-parent",
            "--no-early-stop-auto-parent",
            "--early-stop-parent-id",
            "--early-stop-run-name",
        ):
            assert flag in result.output, flag
        assert "--early-stop-metric" not in result.output
        assert "--early-stop-align-step" not in result.output
        assert "all_any_epoch" in result.output
        assert "all_to_epoch" in result.output
        assert "align_to_best" in result.output
        assert "align_to_best_at_epoch" in result.output
        assert "m=mode" in result.output
        assert "specs without m=" in result.output


class TestReadArtifactUri:
    """The recorded URI is read from the config artifact's source, never executed."""

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            pytest.param(
                "EPOCHS = 2\n"
                f'{ARTIFACT_URI_VAR} = "s3://artifact-bucket/prefix"\n',
                "s3://artifact-bucket/prefix",
                id="appended-assignment",
            ),
            pytest.param(
                f'{ARTIFACT_URI_VAR} = "mlflow://"\n'
                f'{ARTIFACT_URI_VAR} = "s3://artifact-bucket"\n',
                "s3://artifact-bucket",
                id="last-assignment-wins",
            ),
            pytest.param(
                f'{ARTIFACT_URI_VAR} = "s3://artifact-bucket/prefix"\n'
                f"{ARTIFACT_URI_VAR}: str\n",
                "s3://artifact-bucket/prefix",
                id="trailing-bare-annotation",
            ),
            pytest.param("EPOCHS = 2\n", None, id="missing-assignment"),
            pytest.param(
                f"{ARTIFACT_URI_VAR} = ''.join(['s3://', 'bucket'])\n",
                None,
                id="non-literal-is-not-guessed",
            ),
        ],
    )
    def test_module_level_assignment_is_read(
        self, tmp_path: Path, source: str, expected: str | None
    ) -> None:
        path = tmp_path / CONFIG_ARTIFACT_NAME
        path.write_text(source, encoding="utf-8")

        assert read_artifact_uri(path) == expected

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

    @pytest.mark.parametrize(
        ("explicit", "recorded"),
        [
            pytest.param("S3://Explicit-Bucket/Prefix", None, id="explicit"),
            pytest.param("", "S3://Artifact-Bucket/Prefix", id="recorded"),
        ],
    )
    def test_the_resolved_uri_canonicalizes_the_scheme(
        self, tmp_path: Path, explicit: str, recorded: str | None
    ) -> None:
        reader = _FakeReader(
            None
            if recorded is None
            else f"{ARTIFACT_URI_VAR} = {recorded!r}\n".encode()
        )
        expected = "s3://" + (
            "Explicit-Bucket/Prefix" if explicit else "Artifact-Bucket/Prefix"
        )

        uri = resolve_artifact_uri(
            explicit=explicit,
            run_id="train-run-1",
            experiment_id="7",
            config_reader=reader,
            dest=tmp_path,
        )

        assert uri == expected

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

    @pytest.mark.parametrize(
        ("s3_exists", "fallback_exists"),
        [
            pytest.param(True, False, id="s3-serves"),
            pytest.param(False, True, id="s3-miss-mirrors"),
        ],
    )
    def test_s3_is_consulted_before_the_mlflow_mirror(
        self,
        monkeypatch: pytest.MonkeyPatch,
        s3_exists: bool,
        fallback_exists: bool,
    ) -> None:
        reader = _FakeReader(None, exists=fallback_exists)
        processor = build_read_processor(
            artifact_uri="s3://artifact-bucket/prefix",
            env=_env(s3=dict(_S3_SOURCE)),
            mlflow_reader=reader,
        )
        monkeypatch.setattr(
            S3ArtifactProcessor,
            "artifact_exists",
            lambda self, *, name, run_id, experiment_id: s3_exists,
        )

        assert processor.artifact_exists(
            name="experiment.py", run_id="train-run-1", experiment_id="7"
        )


class TestEvalAppFlags:
    def test_artifact_uri_flag_reaches_the_eval_job(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runtime = _capture(monkeypatch)

        result = runner.invoke(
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
        assert runtime.job.artifact_uri == "S3://Bucket/Prefix"

    def test_the_retired_config_file_flag_is_rejected(self) -> None:
        result = runner.invoke(
            main.app,
            ["-e", "neurogen:rhae", "eval", "--config-file", "/tmp/config.py"],
        )
        assert result.exit_code != 0
        assert "--config-file" in result.output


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

        job = replace(_job(temp_dir=str(tmp_path)), eval_run_id="eval-run-1")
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


class TestConfigIdentityOnTheJob:
    """train/eval pin one config identity: module, bytes, source, and sha256."""

    def test_train_carries_the_builtin_config_identity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runtime = _capture(monkeypatch)
        cfg = tmp_path / "override.py"
        cfg.write_text("EPOCHS = 2\n", encoding="utf-8")

        result = runner.invoke(
            main.app,
            [
                "-e",
                "neurogen:rhae",
                "train",
                "--name",
                "probe",
                "--config",
                str(cfg),
            ],
        )

        assert result.exit_code == 0, result.output
        job = runtime.job
        assert job.config_module == "neurogen.config.experiment_configs.rhae"
        assert job.config_override == cfg.read_bytes()
        assert job.config_source == cfg.resolve().as_uri()
        assert job.config_sha256 == hashlib.sha256(cfg.read_bytes()).hexdigest()
        assert job.experiment_name == "rhae"

    def test_eval_carries_the_builtin_config_identity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runtime = _capture(monkeypatch)

        result = runner.invoke(
            main.app,
            [
                "-e",
                "neurogen:rhae",
                "eval",
                "--run-id",
                "run-1",
                "--epoch",
                "0",
                "--start-date",
                "2020-01-01",
                "--interval",
                "1",
            ],
        )

        assert result.exit_code == 0, result.output
        job = runtime.job
        assert job.config_module == "neurogen.config.experiment_configs.rhae"
        assert job.config_override is not None
        assert job.config_source == "module:neurogen.config.experiment_configs.rhae"
        assert job.config_sha256 == hashlib.sha256(job.config_override).hexdigest()

    def test_eval_accepts_a_config_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runtime = _capture(monkeypatch)
        cfg = tmp_path / "eval-override.py"
        cfg.write_text("EPOCHS = 2\n", encoding="utf-8")

        result = runner.invoke(
            main.app,
            [
                "-e",
                "neurogen:rhae",
                "eval",
                "--run-id",
                "run-1",
                "--epoch",
                "0",
                "--config",
                str(cfg),
            ],
        )

        assert result.exit_code == 0, result.output
        job = runtime.job
        assert job.config_module == "neurogen.config.experiment_configs.rhae"
        assert job.config_override == cfg.read_bytes()
        assert job.config_source == cfg.resolve().as_uri()
        assert job.config_sha256 == hashlib.sha256(cfg.read_bytes()).hexdigest()

    def test_config_is_rejected_for_an_inline_config_experiment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A project experiment with inline config has no module to pin, so
        ``--config`` fails loudly rather than being ignored."""
        import sys

        (tmp_path / "neurogen.toml").write_text(
            '[project]\npackage = "demo"\n', encoding="utf-8"
        )
        experiments = tmp_path / "demo" / "experiments"
        experiments.mkdir(parents=True)
        (tmp_path / "demo" / "__init__.py").write_text("", encoding="utf-8")
        (experiments / "__init__.py").write_text("", encoding="utf-8")
        (experiments / "inline.py").write_text(
            'experiment_name = "inline"\n\n\ndef build(runtime, env):\n'
            "    raise NotImplementedError\n",
            encoding="utf-8",
        )
        _capture(monkeypatch)
        cfg = tmp_path / "override.py"
        cfg.write_text("X = 1\n", encoding="utf-8")

        try:
            result = runner.invoke(
                main.app,
                [
                    "--project",
                    str(tmp_path),
                    "-e",
                    "inline",
                    "train",
                    "--name",
                    "probe",
                    "--config",
                    str(cfg),
                ],
            )
        finally:
            for name in list(sys.modules):
                if name == "demo" or name.startswith("demo."):
                    sys.modules.pop(name, None)

        assert result.exit_code != 0
        assert "inline config" in result.output
