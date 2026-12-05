"""Tests for the train/eval pipeline jobs (2.0 step 3)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace

import pytest
import torch

from neurogen.config.env import Env
from neurogen.runtime.base import RunResult
from neurogen.training.pipeline import (
    EvalJob,
    TrainJob,
    effective_compile_mode,
    run_eval_pipeline,
)
from neurogen.training.pipeline._common import (
    build_run_context,
    experiment_file,
    model_source_file,
)
from neurogen.training.pipeline.eval import _dry_run_config


def _env() -> Env:
    return Env(
        tracking_uri="http://127.0.0.1:5000",
        artifact_uri="mlflow://",
    )


def _train_job() -> TrainJob:
    return TrainJob(
        experiment_name="graph_embed_class",
        experiment_source=b"# experiment module",
        run_name="test-run",
        env=_env(),
    )


def _eval_job() -> EvalJob:
    return EvalJob(
        run_id="abc123",
        epoch=1,
        start_date=datetime(1990, 1, 1),
        interval=1,
        env=_env(),
    )


class TestTrainJob:
    def test_frozen(self) -> None:
        job = _train_job()
        with pytest.raises(AttributeError):
            job.run_name = "mutated"  # type: ignore[misc]

    def test_replace_stamps_run_id(self) -> None:
        job = replace(_train_job(), run_id="run-42")
        assert job.run_id == "run-42"
        assert job.experiment_name == "graph_embed_class"

    def test_config_override_defaults_none_and_carries_bytes(self) -> None:
        assert _train_job().config_override is None
        carried = replace(_train_job(), config_override=b"experiment_name = 'x'\n")
        assert carried.config_override == b"experiment_name = 'x'\n"

    def test_config_provenance_defaults_to_empty_strings(self) -> None:
        job = _train_job()
        assert job.config_source == ""
        assert job.config_sha256 == ""

    def test_config_provenance_survives_replace(self) -> None:
        job = replace(
            _train_job(),
            config_source="file:///tmp/config.py",
            config_sha256="a" * 64,
        )
        assert job.config_source == "file:///tmp/config.py"
        assert job.config_sha256 == "a" * 64

    def test_diagnose_nan_defaults_false(self) -> None:
        assert _train_job().diagnose_nan is False


class TestEvalJob:
    def test_frozen(self) -> None:
        job = _eval_job()
        with pytest.raises(AttributeError):
            job.epoch = 2  # type: ignore[misc]

    def test_defaults(self) -> None:
        job = _eval_job()
        assert job.interval_unit == "y"
        assert job.prefix == ""
        assert job.eval_run_id == ""
        assert job.clean_up is False
        assert job.config_override is None
        assert job.config_source == ""
        assert job.config_sha256 == ""
        # Empty means "use the URI the run's config artifact records".
        assert job.artifact_uri == ""


class TestRunResult:
    def test_defaults(self) -> None:
        result = RunResult(run_id="r", status="completed")
        assert result.checkpoints == []
        assert result.metrics == {}
        assert result.modal_function_call_id is None


class TestHelpers:
    def test_experiment_file_roundtrip_and_cleanup(self) -> None:
        with experiment_file(b"x = 1") as path:
            assert path.read_bytes() == b"x = 1"
            parent = path.parent
        assert not parent.exists()

    def test_build_run_context_cpu(self) -> None:
        ctx = build_run_context(gpu=False, compile_mode="max-autotune")
        assert ctx.device.type == "cpu"
        assert ctx.compile_mode == "max-autotune"

    def test_effective_compile_mode(self) -> None:
        assert (
            effective_compile_mode(
                diagnose_nan=True, compile_mode="max-autotune"
            )
            == ""
        )
        assert (
            effective_compile_mode(
                diagnose_nan=False, compile_mode="max-autotune"
            )
            == "max-autotune"
        )

    def test_dry_run_config_appends_subsample_override(self) -> None:
        assert _dry_run_config(b"X = 1\n") == b"X = 1\n\nSUBSAMPLE = 512\n"

    def test_build_run_context_dtype(self) -> None:
        assert build_run_context(gpu=False, dtype="fp32").dtype is torch.float32
        assert build_run_context(gpu=False, dtype="bf16").dtype is torch.bfloat16
        assert build_run_context(gpu=False, dtype="fp16").dtype is torch.float16
        with pytest.raises(ValueError, match="Unknown dtype"):
            build_run_context(gpu=False, dtype="fp8")


class TestEvalFailFast:
    @pytest.fixture(autouse=True)
    def _stub_run_lookup(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Eval resolves the explicit experiment id from the run record."""
        monkeypatch.setattr(
            "neurogen.training.pipeline.eval.MlflowClient.get_run",
            lambda self, run_id: SimpleNamespace(
                info=SimpleNamespace(experiment_id="0")
            ),
        )

    def test_missing_eval_run_id_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "neurogen.training.checkpointing.mlflow_store.MLflowArtifactProcessor."
            "__post_init__",
            lambda self: None,
        )
        job = _eval_job()
        with pytest.raises(ValueError, match="eval_run_id is empty"):
            run_eval_pipeline(job)

    def test_no_experiment_file_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "neurogen.training.checkpointing.mlflow_store.MLflowArtifactProcessor."
            "__post_init__",
            lambda self: None,
        )
        monkeypatch.setattr(
            "neurogen.training.checkpointing.mlflow_store.MLflowArtifactProcessor."
            "artifact_exists",
            lambda self, *, name, run_id, experiment_id: False,
        )
        job = replace(
            _eval_job(),
            eval_run_id="eval-run-1",
            artifact_uri="mlflow://",
        )
        with pytest.raises(ValueError, match="No experiment file found"):
            run_eval_pipeline(job)

    def _record_experiment_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> list[str]:
        """Reach the checkpoint processor and record its experiment name."""
        from neurogen.data.datasets.ipc_cache import EXPERIMENT_ENV_VAR

        # The pipeline stamps the module stem into the process environment;
        # monkeypatch restores the previous value at teardown.
        monkeypatch.setenv(EXPERIMENT_ENV_VAR, "")
        recorded: list[str] = []
        monkeypatch.setattr(
            "neurogen.training.checkpointing.mlflow_store.MLflowArtifactProcessor."
            "__post_init__",
            lambda self: None,
        )

        def fake_exists(
            self: object, *, name: str, run_id: str, experiment_id: str
        ) -> bool:
            recorded.append(self.experiment_name)  # type: ignore[attr-defined]
            return False

        monkeypatch.setattr(
            "neurogen.training.checkpointing.mlflow_store.MLflowArtifactProcessor."
            "artifact_exists",
            fake_exists,
        )
        return recorded

    def test_builtin_experiment_names_the_checkpoint_processor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded = self._record_experiment_name(monkeypatch)
        job = replace(
            _eval_job(),
            eval_run_id="eval-run-1",
            artifact_uri="mlflow://",
            module_name="rhae",
            builtin=True,
        )
        with pytest.raises(ValueError, match="No experiment file found"):
            run_eval_pipeline(job)
        assert recorded == ["rhlm-embedding"]

    def test_project_experiment_falls_back_to_the_run_derived_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A project stem is not a builtin experiment; the lookup must skip it."""
        recorded = self._record_experiment_name(monkeypatch)
        job = replace(
            _eval_job(),
            eval_run_id="eval-run-1",
            artifact_uri="mlflow://",
            module_name="example",
            builtin=False,
        )
        with pytest.raises(ValueError, match="No experiment file found"):
            run_eval_pipeline(job)
        assert recorded == ["eval-abc123"]


def test_model_source_file_resolves_engine() -> None:
    from neurogen.training.engine import Engine

    file = model_source_file(Engine)
    assert file is not None
    assert file.name == "engine.py"
