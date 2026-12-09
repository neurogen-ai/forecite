"""Runtime factory, local dispatch, and train/eval job payload contracts.

Covers building the requested backend, the local runtime's data-dispatch
surface, experiment-name resolution used by dispatch, and the config
provenance fields that travel on the train/eval job payloads.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from neurogen.config.env import Env
from neurogen.config.loader import (
    read_experiment_name,
    read_experiment_name_from_source,
)
from neurogen.runtime.base import RunResult
from neurogen.runtime.factory import build_runtime
from neurogen.runtime.local import LocalRuntime
from neurogen.runtime.modal_env import assert_no_paths
from neurogen.training.pipeline.eval import EvalJob
from neurogen.training.pipeline.train import TrainJob

_SOURCE = "https://configs.example/run.py"
_DIGEST = "b" * 64


def _env() -> Env:
    return Env(tracking_uri="http://127.0.0.1:5000", artifact_uri="mlflow://")


def _eval_job(**overrides: object) -> EvalJob:
    fields: dict[str, object] = {
        "run_id": "train-run-1",
        "epoch": 0,
        "start_date": datetime(2020, 1, 1),
        "interval": 1,
        "progress": False,
        "env": _env(),
        "config_source": _SOURCE,
        "config_sha256": _DIGEST,
    }
    fields.update(overrides)
    return EvalJob(**fields)  # type: ignore[arg-type]


def _train_job(**overrides: object) -> TrainJob:
    fields: dict[str, object] = {
        "experiment_name": "probe",
        "experiment_source": b"experiment_name = 'probe'\n",
        "run_name": "probe",
        "env": _env(),
        "config_source": _SOURCE,
        "config_sha256": _DIGEST,
    }
    fields.update(overrides)
    return TrainJob(**fields)  # type: ignore[arg-type]


class TestRuntimeFactory:
    def test_none_selects_the_configured_default(self) -> None:
        env = replace(_env(), runtime={"default": "local"})
        assert isinstance(build_runtime(None, env), LocalRuntime)

    def test_local_is_selected_by_name(self) -> None:
        assert isinstance(build_runtime("local", _env()), LocalRuntime)

    def test_unknown_runtime_names_the_supported_choices(self) -> None:
        with pytest.raises(ValueError, match=r"Choose from: local, modal"):
            build_runtime("kubernetes", _env())


class TestLocalRuntimeBackends:
    def test_supports_local(self) -> None:
        assert "local" in LocalRuntime.supported_source_backends

    def test_does_not_support_modal(self) -> None:
        assert "modal" not in LocalRuntime.supported_source_backends

    def test_implements_train_and_eval_dispatch(self) -> None:
        for method in ("run_train", "run_eval"):
            assert callable(getattr(LocalRuntime, method))


class TestExperimentNameResolution:
    def test_reads_a_real_builtin_module(self) -> None:
        assert read_experiment_name("rhae") == "rhlm-embedding"

    def test_retrieval_forecast_builtins_share_the_namespace(self) -> None:
        """Documented on purpose: renaming either moves existing MLflow runs."""
        from neurogen.experiments import rhae, rhlm

        assert rhae.experiment_name == "rhlm-embedding"
        assert rhlm.experiment_name == "rhlm-embedding"

    def test_unknown_module_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown experiment"):
            read_experiment_name("does-not-exist")

    def test_experiment_may_import_the_name_from_its_config(self) -> None:
        """The effective name is resolved from the config bytes when the
        experiment re-exports it instead of assigning it."""
        source = b"from demo.config.rhae import *\n\ndef build(runtime, env):\n    ...\n"
        config = b"experiment_name = 'config-owned'\n"
        assert read_experiment_name_from_source(source, config) == "config-owned"

    def test_alias_and_uppercase_config_convention_resolve(self) -> None:
        imported = b"from demo.config.rhae import EXPERIMENT_NAME as experiment_name\n"
        aliased = b"from demo.config.rhae import *\nexperiment_name = EXPERIMENT_NAME\n"
        config = b"EXPERIMENT_NAME = 'uppercase-config-owned'\n"
        assert (
            read_experiment_name_from_source(imported, config)
            == "uppercase-config-owned"
        )
        assert (
            read_experiment_name_from_source(aliased, config)
            == "uppercase-config-owned"
        )

    def test_experiment_assignment_wins_over_config_source(self) -> None:
        source = b"experiment_name = 'local'\n"
        config = b"experiment_name = 'config'\n"
        assert read_experiment_name_from_source(source, config) == "local"

    def test_missing_declaration_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import neurogen.config.loader as loader

        fake_dir = tmp_path / "experiments"
        fake_dir.mkdir()
        (fake_dir / "bare.py").write_text("x = 'no declaration here'\n")
        monkeypatch.setattr(loader, "_EXPERIMENTS_DIR", fake_dir)
        with pytest.raises(ValueError, match="experiment_name"):
            loader.read_experiment_name("bare")


class TestJobPayloadShape:
    def test_progress_and_suffix_fields(self) -> None:
        train_fields = TrainJob.__dataclass_fields__
        assert "progress" in train_fields and "run_suffix" in train_fields
        assert "module_name" in EvalJob.__dataclass_fields__
        assert "progress" in EvalJob.__dataclass_fields__


class TestPayloadProvenance:
    @pytest.mark.parametrize(
        "job",
        [
            pytest.param(_train_job(), id="train"),
            pytest.param(_eval_job(), id="eval"),
        ],
    )
    def test_provenance_fields_are_plain_strings(
        self, job: TrainJob | EvalJob
    ) -> None:
        assert isinstance(job.config_source, str)
        assert isinstance(job.config_sha256, str)
        assert job.config_source == _SOURCE
        assert job.config_sha256 == _DIGEST

    @pytest.mark.parametrize(
        "job",
        [
            pytest.param(_train_job(), id="train"),
            pytest.param(_eval_job(), id="eval"),
        ],
    )
    def test_provenance_fields_pass_the_modal_wire_guard(
        self, job: TrainJob | EvalJob
    ) -> None:
        assert_no_paths(job)

    @pytest.mark.parametrize(
        "job",
        [
            pytest.param(_train_job(), id="train"),
            pytest.param(_eval_job(), id="eval"),
        ],
    )
    def test_a_path_in_the_provenance_fields_is_rejected(
        self, job: TrainJob | EvalJob
    ) -> None:
        with pytest.raises(ValueError, match="pathlib objects"):
            assert_no_paths(replace(job, config_source=Path("/tmp/config.py")))


def _run_eval_with_fake_pipeline(
    monkeypatch: pytest.MonkeyPatch, job: EvalJob
) -> list[dict]:
    """Run ``LocalRuntime.run_eval`` with the pipeline and run creation stubbed."""
    from neurogen.training.pipeline import eval as eval_pipeline

    created: list[dict] = []

    def fake_create_run(**kwargs: object) -> str:
        created.append(kwargs)
        return "eval-run-1"

    monkeypatch.setattr("neurogen.runtime.run_lifecycle.create_run", fake_create_run)
    monkeypatch.setattr(
        eval_pipeline,
        "run_eval_pipeline",
        lambda job, progress=None: RunResult(
            run_id=job.eval_run_id, status="completed"
        ),
    )
    env = _env()
    result = LocalRuntime(env).run_eval(replace(job, env=env))
    assert result.status == "completed"
    return created


class TestLocalEvalDispatch:
    def test_keeps_the_builtin_eval_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created = _run_eval_with_fake_pipeline(
            monkeypatch, _eval_job(module_name="rhae", builtin=True)
        )
        assert created[0]["experiment_name"] == "rhlm-embedding-EVAL"

    def test_accepts_a_project_experiment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A project experiment's stem is not a builtin; eval must not look it up."""
        created = _run_eval_with_fake_pipeline(
            monkeypatch, _eval_job(module_name="example", builtin=False)
        )
        assert created[0]["experiment_name"] == "eval-train-run-1"

    def test_passes_config_provenance_tags(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created = _run_eval_with_fake_pipeline(
            monkeypatch,
            _eval_job(
                config_source="file:///tmp/config.py",
                config_sha256="d" * 64,
            ),
        )
        assert created[0]["tags"] == {
            "type": "eval",
            "config.source": "file:///tmp/config.py",
            "config.sha256": "d" * 64,
        }
