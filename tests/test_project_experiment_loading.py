"""Project experiment artifact loading and job identity fields (0.10.0).

A project experiment still travels as bytes (train's temporary file or eval's
downloaded artifact). The 0.10.0 change is module identity: the artifact
executes under the real dotted project module name with ``__package__`` set, so
relative imports resolve against the installed project package. Builtin and
path-based experiments keep the artifact name used before 0.10.0.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from neurogen.config import loader
from neurogen.config.env import Env
from neurogen.config.experiment import Experiment
from neurogen.config.loader import load_experiment, load_experiment_from_path

RUNTIME: Any = object()
ENV: Any = object()

_BUILD_EXPERIMENT = '''\
from neurogen.config.experiment import Experiment


def _experiment(name):
    return Experiment(
        experiment_name=name,
        model=None,
        strategy=None,
        tracker=None,
        train_loader=None,
        val_loader=None,
        checkpoints=None,
        epochs=1,
        eval_interval=1,
        checkpoint_interval=1,
    )
'''


def _write_project(root: Path) -> Path:
    """Write an importable project package and return the experiment source."""
    experiments = root / "demo" / "experiments"
    experiments.mkdir(parents=True)
    (root / "demo" / "__init__.py").write_text("", encoding="utf-8")
    (experiments / "__init__.py").write_text("", encoding="utf-8")
    (experiments / "helpers.py").write_text('LABEL = "from-helper"\n', encoding="utf-8")
    source = experiments / "foo.py"
    source.write_text(
        "from .helpers import LABEL\n"
        "\n"
        f"{_BUILD_EXPERIMENT}"
        "\n"
        'experiment_name = "foo"\n'
        "\n"
        "\n"
        "def build(runtime, env):\n"
        "    return _experiment(LABEL)\n",
        encoding="utf-8",
    )
    return source


def _clean_project_modules() -> None:
    for name in list(sys.modules):
        if name == "demo" or name.startswith("demo."):
            sys.modules.pop(name, None)


def test_project_artifact_loads_under_its_real_module_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative imports resolve while the bytes still come from the artifact."""
    project_root = tmp_path / "project"
    source = _write_project(project_root)
    artifact = tmp_path / "artifact" / "foo.py"
    artifact.parent.mkdir()
    artifact.write_bytes(source.read_bytes())
    monkeypatch.syspath_prepend(str(project_root))
    _clean_project_modules()
    try:
        experiment = load_experiment_from_path(
            artifact,
            RUNTIME,
            env=ENV,
            module_name="demo.experiments.foo",
        )

        module = sys.modules["demo.experiments.foo"]
        assert module.__name__ == "demo.experiments.foo"
        assert module.__package__ == "demo.experiments"
        assert Path(module.__file__).resolve() == artifact.resolve()
        assert experiment.experiment_name == "from-helper"
    finally:
        _clean_project_modules()


def test_project_artifact_can_use_a_relative_module_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = tmp_path / "project"
    _write_project(project_root)
    artifact = tmp_path / "foo.py"
    artifact.write_text(
        "from . import helpers\n"
        "\n"
        f"{_BUILD_EXPERIMENT}"
        "\n"
        'experiment_name = "foo"\n'
        "\n"
        "\n"
        "def build(runtime, env):\n"
        "    return _experiment(helpers.LABEL)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(project_root))
    _clean_project_modules()
    try:
        experiment = load_experiment_from_path(
            artifact,
            RUNTIME,
            env=ENV,
            module_name="demo.experiments.foo",
        )
        assert experiment.experiment_name == "from-helper"
    finally:
        _clean_project_modules()


def test_path_artifact_keeps_the_artifact_module_identity(tmp_path: Path) -> None:
    module = tmp_path / "plain.py"
    module.write_text(
        f"{_BUILD_EXPERIMENT}\n"
        'experiment_name = "plain"\n'
        "\n"
        "\n"
        "def build(runtime, env):\n"
        "    return _experiment(experiment_name)\n",
        encoding="utf-8",
    )
    key = "neurogen.experiments._artifact.plain"
    sys.modules.pop(key, None)
    try:
        experiment = load_experiment_from_path(module, RUNTIME, env=ENV)
        loaded = sys.modules[key]
        assert experiment.experiment_name == "plain"
        assert loaded.__name__ == key
        assert loaded.__package__ == "neurogen.experiments._artifact"
    finally:
        sys.modules.pop(key, None)


def test_builtin_experiment_loader_identity_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "zzprobe.py").write_text(
        f"{_BUILD_EXPERIMENT}\n"
        'experiment_name = "zzprobe"\n'
        "\n"
        "\n"
        "def build(runtime, env):\n"
        "    return _experiment(experiment_name)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(loader, "_EXPERIMENTS_DIR", tmp_path)
    key = "neurogen.experiments.zzprobe"
    sys.modules.pop(key, None)
    try:
        experiment = load_experiment("zzprobe", RUNTIME, env=ENV)
        loaded = sys.modules[key]
        assert experiment.experiment_name == "zzprobe"
        assert loaded.__name__ == key
        assert loaded.__package__ == "neurogen.experiments"
    finally:
        sys.modules.pop(key, None)


def test_jobs_default_to_no_project_identity() -> None:
    from neurogen.training.pipeline.eval import EvalJob
    from neurogen.training.pipeline.train import TrainJob

    env = Env(tracking_uri="http://mlflow:5000", artifact_loc=Path("/tmp/artifacts"))
    train = TrainJob(
        experiment_name="rhlm", experiment_source=b"", env=env
    )
    evaluate = EvalJob(run_id="run-1", epoch=1, env=env)

    for job in (train, evaluate):
        assert job.experiment_module == ""
        assert job.project_name == ""
        assert job.project_version == ""
        assert job.project_sha256 == ""


def test_cli_apps_pass_the_real_experiment_module() -> None:
    """Both apps stamp ``ref.module`` so project artifacts keep identity."""
    repo = Path(__file__).resolve().parents[1]
    train_source = (repo / "src" / "neurogen" / "apps" / "train.py").read_text(
        encoding="utf-8"
    )
    eval_source = (repo / "src" / "neurogen" / "apps" / "eval.py").read_text(
        encoding="utf-8"
    )
    assert "experiment_module=ref.module" in train_source
    assert "experiment_module=ref.module" in eval_source
