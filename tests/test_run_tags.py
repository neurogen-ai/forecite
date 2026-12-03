"""Run provenance tags: run type plus dotted config source and digest.

The launching runtime creates the MLflow run, so it is also the place that
stamps provenance. ``create_run`` merges the caller's tags with the MLflow
parent tag; the runtime supplies ``type`` and, when the job carries a config,
``config.source`` and ``config.sha256``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurogen.config.env import Env
from neurogen.runtime.base import RunResult
from neurogen.runtime.local import LocalRuntime
from neurogen.training.pipeline.eval import EvalJob
from neurogen.training.pipeline.train import TrainJob

_SOURCE = "file:///tmp/config.py"
_DIGEST = "c" * 64


def _env(tmp_path: Path | None = None) -> Env:
    return Env(
        tracking_uri="http://127.0.0.1:5000",
        artifact_loc=(tmp_path / "artifacts") if tmp_path else "/tmp/artifacts",
    )


class _CreateRunRecorder:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs: object) -> str:
        self.calls.append(kwargs)
        return "run-created"


def _train_job(**overrides: object) -> TrainJob:
    fields: dict[str, object] = {
        "experiment_name": "probe",
        "experiment_source": b"experiment_name = 'probe'\n",
        "run_name": "probe",
        "progress": False,
        "env": _env(),
        "config_source": _SOURCE,
        "config_sha256": _DIGEST,
    }
    fields.update(overrides)
    return TrainJob(**fields)  # type: ignore[arg-type]


def _eval_job(**overrides: object) -> EvalJob:
    fields: dict[str, object] = {
        "run_id": "train-run-1",
        "epoch": 1,
        "progress": False,
        "env": _env(),
        "config_source": _SOURCE,
        "config_sha256": _DIGEST,
    }
    fields.update(overrides)
    return EvalJob(**fields)  # type: ignore[arg-type]


def test_local_train_tags_the_run_type_and_config_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _CreateRunRecorder()
    monkeypatch.setattr(
        "neurogen.runtime.run_lifecycle.create_run", recorder
    )
    monkeypatch.setattr(
        "neurogen.training.pipeline.train.run_train_pipeline",
        lambda job, progress=None: RunResult(
            run_id=job.run_id, status="completed"
        ),
    )

    LocalRuntime(_env()).run_train(_train_job())

    assert recorder.calls[0]["tags"] == {
        "type": "train",
        "config.source": _SOURCE,
        "config.sha256": _DIGEST,
    }


def test_local_eval_tags_the_run_type_and_config_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _CreateRunRecorder()
    monkeypatch.setattr(
        "neurogen.runtime.run_lifecycle.create_run", recorder
    )
    monkeypatch.setattr(
        "neurogen.training.pipeline.eval.run_eval_pipeline",
        lambda job, progress=None: RunResult(
            run_id=job.eval_run_id, status="completed"
        ),
    )

    LocalRuntime(_env()).run_eval(_eval_job())

    assert recorder.calls[0]["tags"] == {
        "type": "eval",
        "config.source": _SOURCE,
        "config.sha256": _DIGEST,
    }


def test_local_train_omits_config_tags_when_the_job_carries_no_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _CreateRunRecorder()
    monkeypatch.setattr(
        "neurogen.runtime.run_lifecycle.create_run", recorder
    )
    monkeypatch.setattr(
        "neurogen.training.pipeline.train.run_train_pipeline",
        lambda job, progress=None: RunResult(
            run_id=job.run_id, status="completed"
        ),
    )

    LocalRuntime(_env()).run_train(
        replace(_train_job(), config_source="", config_sha256="")
    )

    assert recorder.calls[0]["tags"] == {"type": "train"}


def test_create_run_merges_parent_id_into_the_supplied_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neurogen.runtime.run_lifecycle as lifecycle

    class _FakeClient:
        def __init__(self) -> None:
            self.kwargs: dict[str, object] = {}

        def get_experiment_by_name(self, name: str) -> object:
            return SimpleNamespace(experiment_id="exp-1")

        def create_run(self, **kwargs: object) -> object:
            self.kwargs = kwargs
            return SimpleNamespace(info=SimpleNamespace(run_id="run-1"))

    client = _FakeClient()
    monkeypatch.setattr(lifecycle, "MlflowClient", lambda: client)
    monkeypatch.setattr(lifecycle, "check_tracking_access", lambda uri: None)
    monkeypatch.setattr(lifecycle.mlflow, "set_tracking_uri", lambda uri: None)

    run_id = lifecycle.create_run(
        env=_env(),
        experiment_name="probe",
        run_name="probe",
        parent_id="parent-1",
        tags={"type": "train", "config.source": "module:probe.config"},
    )

    assert run_id == "run-1"
    assert client.kwargs["tags"] == {
        "type": "train",
        "config.source": "module:probe.config",
        "mlflow.parentRunId": "parent-1",
    }


def test_create_run_keeps_no_tags_when_none_are_supplied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neurogen.runtime.run_lifecycle as lifecycle

    class _FakeClient:
        def __init__(self) -> None:
            self.kwargs: dict[str, object] = {}

        def get_experiment_by_name(self, name: str) -> object:
            return SimpleNamespace(experiment_id="exp-1")

        def create_run(self, **kwargs: object) -> object:
            self.kwargs = kwargs
            return SimpleNamespace(info=SimpleNamespace(run_id="run-1"))

    client = _FakeClient()
    monkeypatch.setattr(lifecycle, "MlflowClient", lambda: client)
    monkeypatch.setattr(lifecycle, "check_tracking_access", lambda uri: None)
    monkeypatch.setattr(lifecycle.mlflow, "set_tracking_uri", lambda uri: None)

    lifecycle.create_run(env=_env(), experiment_name="probe", run_name="probe")

    assert client.kwargs["tags"] is None
