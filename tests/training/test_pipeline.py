"""Behaviour suite for :mod:`neurogen.training.pipeline`.

Covers the public job specs (``TrainJob``/``EvalJob``/``RunResult``), the
public entry points ``effective_compile_mode``, ``run_eval_pipeline`` and
``run_train_pipeline``, and the module-level seams those entry points build
on. The pipeline's public surface is thin, so the small pure helpers
(``experiment_file``, ``build_run_context``, ``model_source_file``,
``_dry_run_config``, ``_effective_early_stop_config``) are exercised directly:
they carry behaviour (temp-file cleanup, dtype mapping, dry-run override,
auto-parent wiring) with no observable public return value of its own.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace

import pytest
import torch

from neurogen.config.env import Env
from neurogen.runtime.base import RunResult
from neurogen.training.callbacks.early_stop import (
    EarlyStopConfig,
    EarlyStopMode,
    EarlyStopRule,
)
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
from neurogen.training.pipeline.train import _effective_early_stop_config

PARENT_TAG = "mlflow.parentRunId"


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

    @pytest.mark.parametrize(
        ("diagnose_nan", "compile_mode", "expected"),
        [
            pytest.param(True, "max-autotune", "", id="diagnose-nan-forces-eager"),
            pytest.param(False, "max-autotune", "max-autotune", id="keeps-mode"),
        ],
    )
    def test_effective_compile_mode(
        self, diagnose_nan: bool, compile_mode: str, expected: str
    ) -> None:
        assert (
            effective_compile_mode(
                diagnose_nan=diagnose_nan, compile_mode=compile_mode
            )
            == expected
        )

    def test_dry_run_config_appends_subsample_override(self) -> None:
        assert _dry_run_config(b"X = 1\n") == b"X = 1\n\nSUBSAMPLE = 512\n"

    @pytest.mark.parametrize(
        ("dtype", "expected"),
        [
            pytest.param("fp32", torch.float32, id="fp32"),
            pytest.param("bf16", torch.bfloat16, id="bf16"),
            pytest.param("fp16", torch.float16, id="fp16"),
        ],
    )
    def test_build_run_context_dtype(
        self, dtype: str, expected: torch.dtype
    ) -> None:
        assert build_run_context(gpu=False, dtype=dtype).dtype is expected

    def test_build_run_context_rejects_unknown_dtype(self) -> None:
        with pytest.raises(ValueError, match="Unknown dtype"):
            build_run_context(gpu=False, dtype="fp8")

    def test_model_source_file_resolves_engine(self) -> None:
        from neurogen.training.engine import Engine

        file = model_source_file(Engine)
        assert file is not None
        assert file.name == "engine.py"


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

    def test_missing_eval_run_id_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "neurogen.training.checkpointing.mlflow_store.MLflowArtifactProcessor."
            "__post_init__",
            lambda self: None,
        )
        job = _eval_job()
        with pytest.raises(ValueError, match="eval_run_id is empty"):
            run_eval_pipeline(job)

    def test_no_experiment_file_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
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


def _config(
    *,
    parent_ids: tuple[str, ...] = (),
    run_names: tuple[str, ...] = (),
    auto_parent: bool = True,
    mode: EarlyStopMode = EarlyStopMode.all_any_epoch,
) -> EarlyStopConfig:
    return EarlyStopConfig(
        rules=(
            EarlyStopRule(
                metric="val_accuracy",
                threshold=0.05,
                patience=2,
                direction="max",
                mode=mode,
            ),
        ),
        parent_ids=parent_ids,
        run_names=run_names,
        default_mode=mode,
        auto_parent=auto_parent,
    )


class TestAutoParentWiring:
    """The train pipeline appends the run's MLflow parent id to the refs."""

    @pytest.mark.parametrize(
        ("tags", "expected_parent_ids", "expected_scope", "same_config"),
        [
            pytest.param(
                {PARENT_TAG: "parent-1"},
                ("parent-1",),
                "filtered",
                False,
                id="appends-and-scope-filtered",
            ),
            pytest.param(
                {"other": "tag"},
                (),
                "all_runs",
                True,
                id="no-parent-tag",
            ),
        ],
    )
    def test_auto_parent_effective_ids(
        self,
        tags: dict[str, str],
        expected_parent_ids: tuple[str, ...],
        expected_scope: str,
        same_config: bool,
    ) -> None:
        config = _config()

        effective = _effective_early_stop_config(config, tags)

        assert effective.parent_ids == expected_parent_ids
        assert effective.reference_scope == expected_scope
        assert (effective is config) is same_config

    def test_auto_parent_disabled_leaves_the_config_unchanged(self) -> None:
        config = _config(auto_parent=False)

        effective = _effective_early_stop_config(config, {PARENT_TAG: "parent-1"})

        assert effective is config
        assert effective.parent_ids == ()

    def test_auto_parent_does_not_duplicate_an_existing_parent_id(self) -> None:
        config = _config(parent_ids=("parent-1",))

        effective = _effective_early_stop_config(config, {PARENT_TAG: "parent-1"})

        assert effective is config
        assert effective.parent_ids == ("parent-1",)

    def test_auto_parent_appends_after_the_explicit_parent_ids(self) -> None:
        config = _config(parent_ids=("explicit-1", "explicit-2"))

        effective = _effective_early_stop_config(config, {PARENT_TAG: "parent-1"})

        assert effective.parent_ids == ("explicit-1", "explicit-2", "parent-1")
        assert effective.rules == config.rules
        assert effective.run_names == config.run_names
        assert effective.default_mode is config.default_mode
