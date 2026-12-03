"""Version and builtin-only guards on the Modal job payloads (section 8).

Every remote payload carries the dispatching client's ``neurogen.__version__``
and the container refuses a mismatch. Train and eval additionally refuse a
local project experiment before any Modal call, because the builtin-only image
carries no user project (D7). These tests exercise the guards and the dispatch
stamping without a Modal account.
"""

from __future__ import annotations

import contextlib
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

modal = pytest.importorskip("modal")

import neurogen  # noqa: E402
from neurogen.config.env import Env  # noqa: E402
from neurogen.data.pipeline.describe import DescribeJob  # noqa: E402
from neurogen.data.pipeline.engineer import EngineerJob  # noqa: E402
from neurogen.data.preprocess.pipeline import PreprocessJob  # noqa: E402
from neurogen.data.sources.local import LocalDataSource  # noqa: E402
from neurogen.runtime import modal_runtime as mr  # noqa: E402
from neurogen.runtime.modal_env import (  # noqa: E402
    assert_builtin_experiment,
    assert_container_version,
)
from neurogen.training.pipeline.eval import EvalJob  # noqa: E402
from neurogen.training.pipeline.train import TrainJob  # noqa: E402


def _env(tmp_path: Path, **modal_config: object) -> Env:
    config = {"checkpoint_volume": "cf-checkpoints"}
    config.update(modal_config)
    return Env(
        tracking_uri="http://mlflow:5000",
        artifact_loc=tmp_path / "artifacts",
        runtime={"default": "modal", "modal": config},
        source={"default": "modal", "modal": {"volume": "openalex-staged"}},
    )


def _source(tmp_path: Path, name: str) -> LocalDataSource:
    return LocalDataSource(base_dir=tmp_path, name=name)


# --- the guards themselves -------------------------------------------------


def test_container_version_accepts_the_running_version() -> None:
    assert_container_version(neurogen.__version__)


def test_container_version_rejects_a_stale_deploy() -> None:
    with pytest.raises(RuntimeError, match="Redeploy with `neurogen deploy`"):
        assert_container_version("0.0.1-stale")


def test_container_version_rejects_an_unstamped_payload() -> None:
    with pytest.raises(RuntimeError, match="<unstamped>"):
        assert_container_version("")


def test_builtin_guard_accepts_a_builtin_experiment() -> None:
    assert_builtin_experiment("rhlm", True)


def test_builtin_guard_rejects_a_project_experiment() -> None:
    with pytest.raises(ValueError, match="builtin experiments only in 0.1"):
        assert_builtin_experiment("example", False)


# --- container entry points assert the payload version ---------------------


def test_preprocess_entry_point_rejects_a_version_mismatch(tmp_path: Path) -> None:
    job = PreprocessJob(
        origin=_source(tmp_path, "origin"),
        destination=_source(tmp_path, "destination"),
        neurogen_version="0.0.1-stale",
    )
    with pytest.raises(RuntimeError, match="Redeploy"):
        mr.run_preprocess_remote.local(job)


def test_describe_entry_point_rejects_a_version_mismatch(tmp_path: Path) -> None:
    job = DescribeJob(source=_source(tmp_path, "src"), neurogen_version="0.0.1-stale")
    with pytest.raises(RuntimeError, match="Redeploy"):
        mr.run_describe_remote.local(job)


def test_engineer_entry_point_rejects_a_version_mismatch(tmp_path: Path) -> None:
    job = EngineerJob(
        origin=_source(tmp_path, "origin"),
        output=_source(tmp_path, "out"),
        neurogen_version="0.0.1-stale",
    )
    with pytest.raises(RuntimeError, match="Redeploy"):
        mr.run_engineer_remote.local(job)


def test_training_entry_point_rejects_a_version_mismatch(tmp_path: Path) -> None:
    job = TrainJob(
        experiment_name="rhlm",
        experiment_source=b"",
        builtin=True,
        env=_env(tmp_path),
        neurogen_version="0.0.1-stale",
    )
    with pytest.raises(RuntimeError, match="Redeploy"):
        mr.ModalTrainingGPU().train.local(job)


# --- client dispatch stamps the version and enforces builtin-only ----------


class _FunctionRecorder:
    """Records ``modal.Function.from_name`` lookups and ``.remote(job)`` calls."""

    def __init__(self) -> None:
        self.lookups: list[tuple[str, str]] = []
        self.jobs: list[object] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorder = self

        class _Function:
            @staticmethod
            def from_name(app_name: str, name: str) -> _Remote:
                recorder.lookups.append((app_name, name))
                return _Remote(recorder.jobs)

        monkeypatch.setattr(mr.modal, "Function", _Function)
        monkeypatch.setattr(mr.modal, "enable_output", contextlib.nullcontext)


class _Remote:
    def __init__(self, jobs: list[object]) -> None:
        self._jobs = jobs

    def remote(self, job: object) -> str:
        self._jobs.append(job)
        return "remote-result"


def test_run_preprocess_stamps_the_client_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _FunctionRecorder()
    recorder.install(monkeypatch)
    job = PreprocessJob(
        origin=_source(tmp_path, "origin"),
        destination=_source(tmp_path, "destination"),
    )

    result = mr.ModalRuntime(env=_env(tmp_path), project="p").run_preprocess(job)

    assert result == "remote-result"
    assert recorder.lookups == [(mr.MODAL_APP_NAME, "run_preprocess_remote")]
    assert recorder.jobs[0].neurogen_version == neurogen.__version__


def test_run_describe_stamps_the_client_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _FunctionRecorder()
    recorder.install(monkeypatch)
    job = DescribeJob(source=_source(tmp_path, "src"))

    mr.ModalRuntime(env=_env(tmp_path), project="p").run_describe(job)

    assert recorder.lookups == [(mr.MODAL_APP_NAME, "run_describe_remote")]
    assert recorder.jobs[0].neurogen_version == neurogen.__version__


def test_run_engineer_stamps_the_client_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _FunctionRecorder()
    recorder.install(monkeypatch)
    job = EngineerJob(
        origin=_source(tmp_path, "origin"), output=_source(tmp_path, "out")
    )

    mr.ModalRuntime(env=_env(tmp_path), project="p").run_engineer(job)

    assert recorder.lookups == [(mr.MODAL_APP_NAME, "run_engineer_remote")]
    assert recorder.jobs[0].neurogen_version == neurogen.__version__


def _train_job(tmp_path: Path, *, builtin: bool) -> TrainJob:
    return TrainJob(
        experiment_name="rhlm" if builtin else "example",
        experiment_source=b"",
        builtin=builtin,
        run_name="demo",
        env=_env(tmp_path),
    )


def test_run_train_rejects_a_project_experiment_before_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("must not reach Modal")

    monkeypatch.setattr(mr.modal, "enable_output", _fail)
    runtime = mr.ModalRuntime(env=_env(tmp_path), project="p")

    with pytest.raises(ValueError, match="builtin experiments only in 0.1"):
        runtime.run_train(_train_job(tmp_path, builtin=False))


def test_run_eval_rejects_a_project_experiment_before_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("must not reach Modal")

    monkeypatch.setattr(mr.modal, "enable_output", _fail)
    runtime = mr.ModalRuntime(env=_env(tmp_path), project="p")
    job = EvalJob(
        run_id="run-1",
        epoch=1,
        start_date=datetime(2024, 1, 1),
        interval=1,
        module_name="example",
        builtin=False,
        env=_env(tmp_path),
    )

    with pytest.raises(ValueError, match="builtin experiments only in 0.1"):
        runtime.run_eval(job)


def test_run_train_spawns_a_builtin_job_with_the_client_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawned: list[object] = []
    created: list[dict[str, object]] = []

    class _Call:
        object_id = "fc-1"

    class _Method:
        def spawn(self, job: object) -> _Call:
            spawned.append(job)
            return _Call()

    class _Instance:
        def __init__(self) -> None:
            self.train = _Method()
            self.eval = _Method()

    class _Cls:
        @staticmethod
        def from_name(app_name: str, name: str) -> type[_Instance]:
            assert (app_name, name) == (mr.MODAL_APP_NAME, "ModalTrainingGPU")
            return _Instance

    monkeypatch.setattr(mr.modal, "Cls", _Cls)
    monkeypatch.setattr(mr.modal, "enable_output", contextlib.nullcontext)
    def fake_create_run(**kwargs: object) -> str:
        created.append(kwargs)
        return "run-123"

    monkeypatch.setattr(
        "neurogen.runtime.run_lifecycle.create_run", fake_create_run
    )

    job = replace(
        _train_job(tmp_path, builtin=True),
        config_source="module:rhlm",
        config_sha256="e" * 64,
    )
    result = mr.ModalRuntime(env=_env(tmp_path), project="p").run_train(job)

    assert result.run_id == "run-123"
    assert result.modal_function_call_id == "fc-1"
    assert created[0]["tags"] == {
        "type": "train",
        "config.source": "module:rhlm",
        "config.sha256": "e" * 64,
    }
    assert spawned[0].neurogen_version == neurogen.__version__
    assert spawned[0].run_id == "run-123"
    assert spawned[0].config_source == "module:rhlm"
    assert isinstance(spawned[0].config_source, str)
    assert isinstance(spawned[0].config_sha256, str)
