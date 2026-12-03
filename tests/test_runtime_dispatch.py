"""Tests for 2.0 step 4: runtime dispatch plumbing."""

from dataclasses import replace
from pathlib import Path

import pytest

from neurogen.config.loader import (
    read_experiment_name,
    read_experiment_name_from_source,
)
from neurogen.runtime.local import LocalRuntime
from neurogen.training.pipeline.eval import EvalJob
from neurogen.training.pipeline.train import TrainJob


def test_read_experiment_name_real_module():
    assert read_experiment_name("rhae") == "rhlm-embedding"


def test_retrieval_forecast_builtins_share_the_experiment_namespace():
    """Documented on purpose: renaming either moves existing MLflow runs."""
    from neurogen.experiments import rhae, rhlm

    assert rhae.experiment_name == "rhlm-embedding"
    assert rhlm.experiment_name == "rhlm-embedding"


def test_read_experiment_name_unknown_module():
    with pytest.raises(ValueError, match="Unknown experiment"):
        read_experiment_name("does-not-exist")


def test_read_experiment_name_from_experiment_import():
    """The experiment may import the name from its config instead of assigning
    it; callers resolve the effective name from the config bytes."""
    source = b"from demo.config.rhae import *\n\ndef build(runtime, env):\n    ...\n"
    config = b"experiment_name = 'config-owned'\n"
    assert read_experiment_name_from_source(source, config) == "config-owned"


def test_read_experiment_name_from_config_alias():
    """An aliased import or a local alias can point at a differently named
    config constant, including the uppercase config convention."""
    imported = b"from demo.config.rhae import EXPERIMENT_NAME as experiment_name\n"
    aliased = b"from demo.config.rhae import *\nexperiment_name = EXPERIMENT_NAME\n"
    config = b"EXPERIMENT_NAME = 'uppercase-config-owned'\n"
    assert read_experiment_name_from_source(imported, config) == "uppercase-config-owned"
    assert read_experiment_name_from_source(aliased, config) == "uppercase-config-owned"


def test_experiment_assignment_wins_over_config_source():
    source = b"experiment_name = 'local'\n"
    config = b"experiment_name = 'config'\n"
    assert read_experiment_name_from_source(source, config) == "local"


def test_read_experiment_name_missing_declaration(tmp_path, monkeypatch):
    import neurogen.config.loader as loader

    fake_dir = tmp_path / "experiments"
    fake_dir.mkdir()
    (fake_dir / "bare.py").write_text("x = 'no declaration here'\n")
    monkeypatch.setattr(loader, "_EXPERIMENTS_DIR", fake_dir)
    with pytest.raises(ValueError, match="experiment_name"):
        loader.read_experiment_name("bare")


def test_runtimes_implement_train_eval_dispatch():
    for method in ("run_train", "run_eval"):
        assert callable(getattr(LocalRuntime, method))


def test_job_progress_and_suffix_fields():
    job_fields = TrainJob.__dataclass_fields__
    assert "progress" in job_fields and "run_suffix" in job_fields
    assert "module_name" in EvalJob.__dataclass_fields__
    assert "progress" in EvalJob.__dataclass_fields__


def _run_eval_with_fake_pipeline(
    monkeypatch: pytest.MonkeyPatch, job: EvalJob, tmp_path: Path
) -> list[dict]:
    """Run ``LocalRuntime.run_eval`` with the pipeline and run creation stubbed."""
    from neurogen.config.env import Env
    from neurogen.runtime.base import RunResult
    from neurogen.training.pipeline import eval as eval_pipeline

    created: list[dict] = []

    def fake_create_run(**kwargs: object) -> str:
        created.append(kwargs)
        return "eval-run-1"

    monkeypatch.setattr("neurogen.runtime.run_lifecycle.create_run", fake_create_run)
    monkeypatch.setattr(
        eval_pipeline,
        "run_eval_pipeline",
        lambda job, progress=None: RunResult(run_id=job.eval_run_id, status="completed"),
    )
    env = Env(tracking_uri="http://127.0.0.1:5000", artifact_loc=tmp_path / "artifacts")
    result = LocalRuntime(env).run_eval(replace(job, env=env))
    assert result.status == "completed"
    return created


def _eval_job(**overrides: object) -> EvalJob:
    from datetime import datetime

    from neurogen.config.env import Env

    fields: dict = {
        "run_id": "train-run-1",
        "epoch": 0,
        "start_date": datetime(2020, 1, 1),
        "interval": 1,
        "progress": False,
        "env": Env(tracking_uri="http://127.0.0.1:5000", artifact_loc=Path("/tmp/a")),
    }
    fields.update(overrides)
    return EvalJob(**fields)


def test_local_run_eval_keeps_the_builtin_eval_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    created = _run_eval_with_fake_pipeline(
        monkeypatch, _eval_job(module_name="rhae", builtin=True), tmp_path
    )
    assert created[0]["experiment_name"] == "rhlm-embedding-EVAL"


def test_local_run_eval_accepts_a_project_experiment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A project experiment's stem is not a builtin; eval must not look it up."""
    created = _run_eval_with_fake_pipeline(
        monkeypatch, _eval_job(module_name="example", builtin=False), tmp_path
    )
    assert created[0]["experiment_name"] == "eval-train-run-1"


def test_local_run_eval_passes_config_provenance_tags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    created = _run_eval_with_fake_pipeline(
        monkeypatch,
        _eval_job(
            config_source="file:///tmp/config.py",
            config_sha256="d" * 64,
        ),
        tmp_path,
    )
    assert created[0]["tags"] == {
        "type": "eval",
        "config.source": "file:///tmp/config.py",
        "config.sha256": "d" * 64,
    }
