"""Behaviour suite for :mod:`neurogen.training.pipeline`.

Covers the public job specs (``TrainJob``/``EvalJob``/``RunResult``) and the
public entry points ``effective_compile_mode``, ``run_eval_pipeline`` and
``run_train_pipeline``. The auto-parent wiring and the dry-run config override
are driven through those entry points with fakes at the MLflow, experiment, and
engine boundaries; the small pure helpers (``experiment_file``,
``build_run_context``, ``model_source_file``) are exercised directly because
they carry behaviour (temp-file cleanup, dtype mapping) with no observable
public return value of its own.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import neurogen.training.pipeline.eval as eval_module
import neurogen.training.pipeline.train as train_module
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
    run_train_pipeline,
)
from neurogen.training.pipeline._common import (
    build_run_context,
    experiment_file,
    model_source_file,
)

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


class TestJobSpecs:
    @pytest.mark.parametrize(
        ("job_factory", "field", "value"),
        [
            pytest.param(_train_job, "run_name", "mutated", id="train-job"),
            pytest.param(_eval_job, "epoch", 2, id="eval-job"),
        ],
    )
    def test_frozen(self, job_factory: object, field: str, value: object) -> None:
        job = job_factory()  # type: ignore[operator]
        with pytest.raises(AttributeError):
            setattr(job, field, value)


class TestTrainJob:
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


def _run_train_pipeline_with_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    early_stop: EarlyStopConfig,
    run_tags: dict[str, str],
) -> tuple[SimpleNamespace, dict[str, object]]:
    """Run the public train pipeline with fakes at the MLflow/experiment edges.

    Returns the config the pipeline handed its early stopper plus the run tags
    it wrote. No real MLflow server, experiment module, or engine is involved.
    """
    recorded_stoppers: list[SimpleNamespace] = []
    tags: dict[str, object] = {}

    class _RecordingStopper:
        def __init__(
            self,
            *,
            config: EarlyStopConfig,
            client: object,
            experiment_id: str,
            current_run_id: str,
            current_params: dict[str, str],
        ) -> None:
            self.config = config
            self.experiment_id = experiment_id
            self.current_run_id = current_run_id
            self.current_params = current_params
            recorded_stoppers.append(self)

    class _FakeEngine:
        def __init__(self, **kwargs: object) -> None:
            self.stopped_early = False

        def fit(
            self, *, start_epoch: int, run_id: str, experiment_id: str
        ) -> dict[str, float]:
            return {}

    class _FakeClient:
        def get_run(self, run_id: str) -> SimpleNamespace:
            return SimpleNamespace(
                info=SimpleNamespace(experiment_id="exp-1"),
                data=SimpleNamespace(tags=dict(run_tags), params={}),
            )

        def list_artifacts(self, run_id: str) -> list[object]:
            return []

    experiment = SimpleNamespace(
        seed=None,
        model=torch.nn.Linear(1, 1),
        train_loader=SimpleNamespace(dataset=[], batch_size=1),
        val_loader=SimpleNamespace(dataset=[], batch_size=1),
        checkpoints=SimpleNamespace(save_artifact=lambda **kwargs: None),
    )
    monkeypatch.setattr(
        train_module, "load_experiment_from_path", lambda *a, **k: experiment
    )
    monkeypatch.setattr(train_module, "model_source_file", lambda model: None)
    monkeypatch.setattr(train_module, "check_tracking_access", lambda uri: None)
    monkeypatch.setattr(train_module, "set_run_name", lambda run_id, name: None)
    monkeypatch.setattr(
        train_module, "compose_train_params", lambda exp, runtime: ()
    )
    monkeypatch.setattr(train_module, "collect_scalars", lambda *roots: {})
    monkeypatch.setattr(train_module, "resolve_keys", lambda leaves: {})
    monkeypatch.setattr(train_module, "log_params_guarded", lambda params: None)
    monkeypatch.setattr(
        train_module, "log_resolved_batch_sizes", lambda **kwargs: None
    )
    monkeypatch.setattr(train_module, "Engine", _FakeEngine)
    monkeypatch.setattr(train_module, "EarlyStopper", _RecordingStopper)
    monkeypatch.setattr(train_module, "MlflowClient", _FakeClient)
    monkeypatch.setattr(train_module.mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(
        train_module.mlflow, "start_run", lambda run_id: nullcontext()
    )
    monkeypatch.setattr(
        train_module.mlflow,
        "set_tag",
        lambda key, value: tags.__setitem__(key, value),
    )

    job = TrainJob(
        experiment_name="graph_embed_class",
        experiment_source=b"# experiment module",
        run_name="test-run",
        run_id="run-1",
        env=_env(),
        gpu=False,
        early_stop=early_stop,
    )
    run_train_pipeline(job)
    assert len(recorded_stoppers) == 1
    return recorded_stoppers[0], tags


def _run_eval_pipeline_with_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    temp_dir: Path,
    config_override: bytes,
    dry_run: bool,
) -> tuple[RunResult, list[tuple[str, bytes]]]:
    """Run the public eval pipeline with fakes at the MLflow/experiment edges.

    Returns the result and the ``(config module, source)`` pairs handed to the
    config-override seam, so the dry-run bytes are observable.
    """
    applied: list[tuple[str, bytes]] = []
    experiment = SimpleNamespace(
        model=SimpleNamespace(
            load_state_dict=lambda state: None,
            eval=lambda: None,
        ),
        val_loader=SimpleNamespace(dataset=[1, 2, 3]),
        tracker=SimpleNamespace(
            report=lambda progress_bar, epoch: {},
            clear=lambda: None,
        ),
        strategy=SimpleNamespace(close=lambda: None),
    )

    class _FakeProcessor:
        def __init__(self, **kwargs: object) -> None:
            pass

        def artifact_exists(self, **kwargs: object) -> bool:
            return True

        def download_artifact(
            self, *, name: str, run_id: str, experiment_id: str, dest: Path
        ) -> Path:
            return dest / name

        def load(self, *, ref: object, map_location: object) -> SimpleNamespace:
            return SimpleNamespace(model={})

    class _FakeEngine:
        def __init__(self, **kwargs: object) -> None:
            pass

        def eval_epoch(self, *, epoch: int, loader: object) -> None:
            return None

    class _FakeClient:
        def get_run(self, run_id: str) -> SimpleNamespace:
            return SimpleNamespace(info=SimpleNamespace(experiment_id="exp-1"))

    def fake_config_override(
        module_name: str, source: bytes
    ) -> object:
        applied.append((module_name, source))
        return nullcontext()

    monkeypatch.setattr(eval_module, "MLflowArtifactProcessor", _FakeProcessor)
    monkeypatch.setattr(eval_module, "MlflowClient", _FakeClient)
    monkeypatch.setattr(eval_module, "Engine", _FakeEngine)
    monkeypatch.setattr(
        eval_module, "load_experiment_from_path", lambda *a, **k: experiment
    )
    monkeypatch.setattr(eval_module, "config_override", fake_config_override)
    monkeypatch.setattr(eval_module, "check_tracking_access", lambda uri: None)
    monkeypatch.setattr(eval_module, "set_run_name", lambda run_id, name: None)
    monkeypatch.setattr(eval_module.mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(
        eval_module.mlflow, "start_run", lambda run_id: nullcontext()
    )
    monkeypatch.setattr(eval_module.mlflow, "log_params", lambda params: None)
    monkeypatch.setattr(eval_module.mlflow, "log_metric", lambda *a, **k: None)
    monkeypatch.setattr(eval_module.mlflow, "log_metrics", lambda *a, **k: None)
    monkeypatch.setattr(eval_module.mlflow, "log_artifacts", lambda *a, **k: None)

    job = replace(
        _eval_job(),
        start_date=None,
        interval=None,
        eval_run_id="eval-run-1",
        artifact_uri="mlflow://",
        config_override=config_override,
        config_module="demo.experiments.config",
        dry_run=dry_run,
        gpu=False,
        temp_dir=str(temp_dir),
    )
    return run_eval_pipeline(job), applied


class TestAutoParentWiring:
    """The train pipeline appends the run's MLflow parent id to the refs."""

    @pytest.mark.parametrize(
        (
            "config_kwargs",
            "run_tags",
            "expected_parent_ids",
            "expected_scope",
            "same_config",
        ),
        [
            pytest.param(
                {},
                {PARENT_TAG: "parent-1"},
                ("parent-1",),
                "filtered",
                False,
                id="appends-and-scope-filtered",
            ),
            pytest.param(
                {},
                {"other": "tag"},
                (),
                "all_runs",
                True,
                id="no-parent-tag",
            ),
            pytest.param(
                {"auto_parent": False},
                {PARENT_TAG: "parent-1"},
                (),
                "all_runs",
                True,
                id="auto-parent-disabled",
            ),
            pytest.param(
                {"parent_ids": ("parent-1",)},
                {PARENT_TAG: "parent-1"},
                ("parent-1",),
                "filtered",
                True,
                id="does-not-duplicate",
            ),
        ],
    )
    def test_auto_parent_effective_config(
        self,
        monkeypatch: pytest.MonkeyPatch,
        config_kwargs: dict[str, object],
        run_tags: dict[str, str],
        expected_parent_ids: tuple[str, ...],
        expected_scope: str,
        same_config: bool,
    ) -> None:
        config = _config(**config_kwargs)  # type: ignore[arg-type]

        stopper, tags = _run_train_pipeline_with_fakes(
            monkeypatch, early_stop=config, run_tags=run_tags
        )

        assert stopper.config.parent_ids == expected_parent_ids
        assert stopper.config.reference_scope == expected_scope
        assert (stopper.config is config) is same_config
        # The pipeline wired the stopper to the created run and recorded the
        # scope tag it derived from the effective config.
        assert stopper.current_run_id == "run-1"
        assert stopper.experiment_id == "exp-1"
        assert tags["early_stop.reference_scope"] == expected_scope

    def test_auto_parent_appends_after_the_explicit_parent_ids(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = _config(parent_ids=("explicit-1", "explicit-2"))

        stopper, tags = _run_train_pipeline_with_fakes(
            monkeypatch, early_stop=config, run_tags={PARENT_TAG: "parent-1"}
        )

        assert stopper.config.parent_ids == (
            "explicit-1",
            "explicit-2",
            "parent-1",
        )
        assert stopper.config.rules == config.rules
        assert stopper.config.run_names == config.run_names
        assert stopper.config.default_mode is config.default_mode
        assert tags["early_stop.reference_scope"] == "filtered"


class TestDryRunOverride:
    """``eval --dry-run`` appends a SUBSAMPLE override to the job config."""

    @pytest.mark.parametrize(
        ("dry_run", "expected_source"),
        [
            pytest.param(
                True,
                b"X = 1\n\nSUBSAMPLE = 512\n",
                id="dry-run-appends-subsample",
            ),
            pytest.param(False, b"X = 1\n", id="normal-run-keeps-config"),
        ],
    )
    def test_eval_override_source(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        dry_run: bool,
        expected_source: bytes,
    ) -> None:
        result, applied = _run_eval_pipeline_with_fakes(
            monkeypatch,
            temp_dir=tmp_path,
            config_override=b"X = 1\n",
            dry_run=dry_run,
        )

        assert result.status == "completed"
        assert applied == [("demo.experiments.config", expected_source)]
