"""Version, app-name, and project-identity guards on Modal job payloads.

Every remote payload carries the dispatching client's ``neurogen.__version__``
and the container refuses a mismatch. Project jobs additionally carry the
project wheel identity; train raises on a mismatch and eval warns and
continues. These tests exercise the guards and dispatch stamping without a
Modal account.
"""

from __future__ import annotations

import contextlib
import logging
import zipfile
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
from neurogen.project import load_project  # noqa: E402
from neurogen.runtime import modal_runtime as mr  # noqa: E402
from neurogen.runtime.modal_env import (  # noqa: E402
    ProjectIdentity,
    assert_container_version,
    assert_project_identity,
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


def _wheel(path: Path, name: str, version: str = "0.1.0") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{name}-{version}.dist-info/METADATA", metadata)
        archive.writestr(f"{name}/__init__.py", "")
    return path


def _project_with_wheel(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    root.mkdir()
    (root / "neurogen.toml").write_text(
        '[project]\npackage = "demo"\nexperiments = "demo.experiments"\n',
        encoding="utf-8",
    )
    (root / "pyproject.toml").write_text(
        "[build-system]\n"
        'requires = ["setuptools"]\n'
        'build-backend = "setuptools.build_meta"\n'
        "[project]\n"
        'name = "demo"\n'
        'version = "0.1.0"\n',
        encoding="utf-8",
    )
    _wheel(root / "dist" / "demo-0.1.0-py3-none-any.whl", "demo")
    return root


def _use_project(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    project = load_project(root)
    monkeypatch.setattr(mr, "resolve_project", lambda: project)


# --- the guards themselves -------------------------------------------------


def test_container_version_accepts_the_running_version() -> None:
    assert_container_version(neurogen.__version__)


def test_container_version_rejects_a_stale_deploy() -> None:
    with pytest.raises(RuntimeError, match="Redeploy with `neurogen deploy`"):
        assert_container_version("0.0.1-stale")


def test_container_version_rejects_an_unstamped_payload() -> None:
    with pytest.raises(RuntimeError, match="<unstamped>"):
        assert_container_version("")


def test_project_identity_accepts_a_builtin_job() -> None:
    assert_project_identity("", "", "")


def test_project_identity_rejects_a_digest_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(mr.MODAL_PROJECT_SHA256_ENV_VAR, "a" * 64)
    monkeypatch.setattr(mr, "installed_project_version", lambda name: "0.1.0")
    with pytest.raises(RuntimeError, match="Redeploy with `neurogen deploy`"):
        assert_project_identity("demo", "0.1.0", "b" * 64)


def test_project_identity_eval_warns_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(mr.MODAL_PROJECT_SHA256_ENV_VAR, "a" * 64)
    monkeypatch.setattr(mr, "installed_project_version", lambda name: "0.1.0")
    assert_project_identity("demo", "0.1.0", "b" * 64, strict=False)
    assert "Project identity mismatch" in caplog.text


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


# --- client dispatch stamps the version and uses one app name --------------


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


def test_data_dispatch_uses_the_resolved_app_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _FunctionRecorder()
    recorder.install(monkeypatch)
    runtime = mr.ModalRuntime(env=_env(tmp_path), project="p", app_name="demo-app")
    job = PreprocessJob(
        origin=_source(tmp_path, "origin"),
        destination=_source(tmp_path, "destination"),
    )

    result = runtime.run_preprocess(job)

    assert result == "remote-result"
    assert recorder.lookups == [("demo-app", "run_preprocess_remote")]
    assert recorder.jobs[0].neurogen_version == neurogen.__version__


def test_every_dispatch_site_uses_the_same_app_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _FunctionRecorder()
    recorder.install(monkeypatch)
    runtime = mr.ModalRuntime(env=_env(tmp_path), project="p", app_name="demo-app")

    runtime.run_describe(DescribeJob(source=_source(tmp_path, "src")))
    runtime.run_engineer(
        EngineerJob(
            origin=_source(tmp_path, "origin"), output=_source(tmp_path, "out")
        )
    )

    assert [lookup[0] for lookup in recorder.lookups] == ["demo-app", "demo-app"]
    assert [lookup[1] for lookup in recorder.lookups] == [
        "run_describe_remote",
        "run_engineer_remote",
    ]


def _train_job(tmp_path: Path, *, builtin: bool) -> TrainJob:
    return TrainJob(
        experiment_name="rhlm" if builtin else "example",
        experiment_source=b"",
        builtin=builtin,
        run_name="demo",
        env=_env(tmp_path),
    )


def test_run_train_rejects_a_project_without_a_dist_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("must not reach Modal")

    monkeypatch.setattr(mr.modal, "enable_output", _fail)
    (tmp_path / "missing").mkdir()
    (tmp_path / "missing" / "neurogen.toml").write_text(
        '[project]\npackage = "demo"\n', encoding="utf-8"
    )
    (tmp_path / "missing" / "pyproject.toml").write_text(
        "[build-system]\n"
        'build-backend = "setuptools.build_meta"\n'
        "[project]\n"
        'name = "demo"\n'
        'version = "0.1.0"\n',
        encoding="utf-8",
    )
    _use_project(monkeypatch, tmp_path / "missing")
    runtime = mr.ModalRuntime(env=_env(tmp_path), project="p")

    with pytest.raises(RuntimeError, match="run `neurogen deploy`"):
        runtime.run_train(_train_job(tmp_path, builtin=False))


def test_run_train_spawns_a_project_job_with_identity_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project_with_wheel(tmp_path)
    _use_project(monkeypatch, root)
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
            assert (app_name, name) == ("demo", "ModalTrainingGPU")
            return _Instance()

    monkeypatch.setattr(mr.modal, "Cls", _Cls)
    monkeypatch.setattr(mr.modal, "enable_output", contextlib.nullcontext)

    def fake_create_run(**kwargs: object) -> str:
        created.append(kwargs)
        return "run-123"

    monkeypatch.setattr(
        "neurogen.runtime.run_lifecycle.create_run", fake_create_run
    )

    job = replace(
        _train_job(tmp_path, builtin=False),
        config_source="module:demo",
        config_sha256="e" * 64,
    )
    result = mr.ModalRuntime(env=_env(tmp_path), project="p").run_train(job)

    assert result.run_id == "run-123"
    assert created[0]["tags"] == {
        "type": "train",
        "config.source": "module:demo",
        "config.sha256": "e" * 64,
        "project.name": "demo",
        "project.version": "0.1.0",
        "project.sha256": mr.wheel_sha256(root / "dist" / "demo-0.1.0-py3-none-any.whl"),
    }
    assert spawned[0].neurogen_version == neurogen.__version__


def test_container_train_checks_project_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        mr, "assert_project_identity", lambda *args, **kwargs: calls.append(kwargs)
    )
    job = _train_job(tmp_path, builtin=False)

    # The pipeline import is local to the method, so patch the module function.
    import neurogen.training.pipeline.train as train_mod

    monkeypatch.setattr(train_mod, "run_train_pipeline", lambda job: "ran")
    mr.ModalTrainingGPU().train.local(replace(job, neurogen_version=neurogen.__version__))
    assert calls and calls[0].get("strict") is not False


def test_run_eval_accepts_a_project_experiment_and_warns_without_a_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / "neurogen.toml").write_text(
        '[project]\npackage = "demo"\n', encoding="utf-8"
    )
    (root / "pyproject.toml").write_text(
        "[build-system]\n"
        'build-backend = "setuptools.build_meta"\n'
        "[project]\n"
        'name = "demo"\n'
        'version = "0.1.0"\n',
        encoding="utf-8",
    )
    _use_project(monkeypatch, root)
    monkeypatch.setattr(mr, "_training_run_project_identity", lambda *a, **k: None)
    created: list[dict[str, object]] = []

    class _Call:
        object_id = "fc-eval"

    class _Method:
        def spawn(self, job: object) -> _Call:
            return _Call()

    class _Instance:
        @property
        def eval(self) -> _Method:
            return _Method()

    class _Cls:
        @staticmethod
        def from_name(app_name: str, name: str) -> type[_Instance]:
            return _Instance()

    monkeypatch.setattr(mr.modal, "Cls", _Cls)
    monkeypatch.setattr(mr.modal, "enable_output", contextlib.nullcontext)
    monkeypatch.setattr(
        "neurogen.runtime.run_lifecycle.create_run",
        lambda **kwargs: created.append(kwargs) or "eval-1",
    )
    job = EvalJob(
        run_id="run-1",
        epoch=1,
        start_date=datetime(2024, 1, 1),
        interval=1,
        module_name="demo.experiments.example",
        builtin=False,
        env=_env(tmp_path),
    )

    with caplog.at_level(logging.WARNING, logger=mr.logger.name):
        result = mr.ModalRuntime(env=_env(tmp_path), project="p").run_eval(job)

    assert result.run_id == "eval-1"
    assert "Run `neurogen deploy`" in caplog.text
    assert created[0]["tags"]["type"] == "eval"


def test_run_eval_records_expected_project_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / "neurogen.toml").write_text(
        '[project]\npackage = "demo"\n', encoding="utf-8"
    )
    (root / "pyproject.toml").write_text(
        "[build-system]\n"
        'build-backend = "setuptools.build_meta"\n'
        "[project]\n"
        'name = "demo"\n'
        'version = "0.1.0"\n',
        encoding="utf-8",
    )
    _use_project(monkeypatch, root)
    expected = mr.ProjectIdentity(
        name="demo", version="0.2.0", sha256="b" * 64
    )
    monkeypatch.setattr(
        mr, "_training_run_project_identity", lambda *a, **k: expected
    )
    created: list[dict[str, object]] = []

    class _Call:
        object_id = "fc-eval"

    class _Method:
        def spawn(self, job: object) -> _Call:
            return _Call()

    class _Instance:
        @property
        def eval(self) -> _Method:
            return _Method()

    class _Cls:
        @staticmethod
        def from_name(app_name: str, name: str) -> type[_Instance]:
            return _Instance()

    monkeypatch.setattr(mr.modal, "Cls", _Cls)
    monkeypatch.setattr(mr.modal, "enable_output", contextlib.nullcontext)
    monkeypatch.setattr(
        "neurogen.runtime.run_lifecycle.create_run",
        lambda **kwargs: created.append(kwargs) or "eval-1",
    )
    job = EvalJob(
        run_id="run-1",
        epoch=1,
        start_date=datetime(2024, 1, 1),
        interval=1,
        module_name="demo.experiments.example",
        builtin=False,
        env=_env(tmp_path),
        project_name="demo",
        project_version="0.1.0",
        project_sha256="a" * 64,
    )

    mr.ModalRuntime(env=_env(tmp_path), project="p").run_eval(job)

    tags = created[0]["tags"]
    assert tags["project.version"] == "0.1.0"
    assert tags["project.expected_name"] == "demo"
    assert tags["project.expected_version"] == "0.2.0"
    assert tags["project.expected_sha256"] == "b" * 64


def test_training_run_project_identity_warns_when_tags_absent(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import mlflow.tracking

    class _Run:
        class data:  # noqa: N801 - mirror the MLflow object shape
            tags: dict[str, str] = {}

    class _Client:
        def __init__(self, **kwargs: object) -> None:
            pass

        def get_run(self, run_id: str) -> _Run:
            return _Run()

    monkeypatch.setattr(mlflow.tracking, "MlflowClient", _Client)
    with caplog.at_level(logging.WARNING, logger=mr.logger.name):
        assert mr._training_run_project_identity("http://mlflow", "run-1") is None
    assert "carries no project tags" in caplog.text


def test_container_eval_checks_project_identity_without_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        mr,
        "assert_project_identity",
        lambda *args, **kwargs: calls.append({"args": args, **kwargs}),
    )
    import neurogen.training.pipeline.eval as eval_mod

    monkeypatch.setattr(eval_mod, "run_eval_pipeline", lambda job: "ran")
    job = EvalJob(
        run_id="run-1",
        epoch=1,
        start_date=datetime(2024, 1, 1),
        interval=1,
        module_name="demo.experiments.example",
        builtin=False,
        env=_env(tmp_path),
        neurogen_version=neurogen.__version__,
    )

    mr.ModalTrainingGPU().eval.local(job)

    assert calls and calls[0]["strict"] is False
