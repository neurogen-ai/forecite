"""End-to-end project-system checks through the CLI (plan sections 7.1-7.6).

The heavy smoke test runs ``neurogen init`` and ``neurogen train`` in a
subprocess outside the checkout, so it exercises the real console entry point,
direct local imports with no editable install, and one local training step.
The in-process tests pin that the project config supplies env defaults while
builtin resources still resolve from the package, and that the train/eval/tune
call sites share one ``config_override`` identity.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

import neurogen.cli as main

REPO_ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _subprocess_env() -> dict[str, str]:
    return dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"))


def _run(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "neurogen", *args],
        cwd=cwd,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=900,
    )


# --- smoke: init + one local training step, no editable install ------------


def test_generated_project_runs_one_local_training_step(tmp_path: Path) -> None:
    init = _run("init", "demo", cwd=tmp_path)
    assert init.returncode == 0, init.stdout + init.stderr
    project = tmp_path / "demo"

    # No editable install: the package is not importable from outside the
    # project, only through the CLI's sys.path prepend. Run the probe from a
    # directory that is neither the project nor its parent (so the implicit
    # ``''`` cwd entry cannot find it either).
    elsewhere = tmp_path.parent / f"{tmp_path.name}-probe"
    elsewhere.mkdir()
    probe = subprocess.run(
        [sys.executable, "-c", "import demo"],
        cwd=elsewhere,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert probe.returncode != 0, "demo must not be installed"

    train = _run(
        "train",
        "-e",
        "builtin_example",
        "--name",
        "smoke",
        "--no-gpu",
        "--compile",
        "",
        cwd=project,
    )
    assert train.returncode == 0, train.stdout + train.stderr
    assert "completed" in train.stdout
    # A real MLflow run was recorded in the project's SQLite tracking store.
    assert (project / "mlflow.db").exists(), "no MLflow run was written"


def test_builtin_runs_with_no_project(tmp_path: Path) -> None:
    """``neurogen:name`` resolves from the installed package, no marker needed."""
    result = _run("-e", "neurogen:rhlm", "train", "--help", cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr


def test_bare_name_without_a_project_points_at_init(tmp_path: Path) -> None:
    result = _run("-e", "builtin_example", "train", "--help", cwd=tmp_path)
    assert result.returncode != 0
    assert "neurogen init" in (result.stdout + result.stderr)


# --- project config vs builtin resources -----------------------------------


def test_project_config_toml_supplies_env_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from neurogen.config.env import load_env
    from neurogen.project import set_project_override

    (tmp_path / "neurogen.toml").write_text(
        '[project]\npackage = "demo"\n', encoding="utf-8"
    )
    (tmp_path / "config.toml").write_text(
        "[env]\n"
        'tracking_uri = "sqlite:///./custom-mlflow.db"\n'
        'artifact_uri = "s3://project-bucket/custom-artifacts"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    set_project_override(None)
    env = load_env()
    assert env.tracking_uri == "sqlite:///./custom-mlflow.db"
    assert env.artifact_uri == "s3://project-bucket/custom-artifacts"


def test_builtin_config_resolves_from_the_package(tmp_path: Path) -> None:
    from neurogen.config.loader import read_config_bytes, resolve_experiment

    ref = resolve_experiment("neurogen:rhae")
    assert ref.config_path is not None
    package_configs = (
        REPO_ROOT / "src" / "neurogen" / "config" / "experiment_configs"
    )
    assert ref.config_path.parent == package_configs
    assert read_config_bytes(ref) == (package_configs / "rhae.py").read_bytes()


# --- one config_override identity across train/eval/tune -------------------


class _CapturingRuntime:
    def __init__(self) -> None:
        self.job: object | None = None

    def run_train(self, job: object) -> object:
        from neurogen.runtime.base import RunResult

        self.job = job
        return RunResult(run_id="captured", status="completed")

    def run_eval(self, job: object) -> object:
        from neurogen.runtime.base import RunResult

        self.job = job
        return RunResult(run_id="captured", status="completed")


def test_train_cli_carries_the_builtin_config_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _CapturingRuntime()
    monkeypatch.setattr(
        "neurogen.runtime.factory.build_runtime", lambda name, env: runtime
    )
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


def test_eval_cli_carries_the_builtin_config_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _CapturingRuntime()
    monkeypatch.setattr(
        "neurogen.runtime.factory.build_runtime", lambda name, env: runtime
    )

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


def test_eval_cli_accepts_a_config_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _CapturingRuntime()
    monkeypatch.setattr(
        "neurogen.runtime.factory.build_runtime", lambda name, env: runtime
    )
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


def test_eval_rejects_the_removed_config_file_flag() -> None:
    result = runner.invoke(
        main.app, ["-e", "neurogen:rhae", "eval", "--config-file", "/tmp/config.py"]
    )
    assert result.exit_code != 0
    assert "--config-file" in result.output


def test_invalid_project_option_is_a_cli_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(main.app, ["--project", ".", "init", "demo"])
    assert result.exit_code != 0
    assert "not a neurogen project" in result.output


def test_config_rejected_for_inline_config_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A project experiment with inline config has no module to pin, so
    ``--config`` fails loudly rather than being ignored."""
    (tmp_path / "neurogen.toml").write_text(
        '[project]\npackage = "demo"\n', encoding="utf-8"
    )
    experiments = tmp_path / "demo" / "experiments"
    experiments.mkdir(parents=True)
    (tmp_path / "demo" / "__init__.py").write_text("", encoding="utf-8")
    (experiments / "__init__.py").write_text("", encoding="utf-8")
    (experiments / "inline.py").write_text(
        'experiment_name = "inline"\n\n\ndef build(runtime, env):\n    raise NotImplementedError\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "neurogen.runtime.factory.build_runtime",
        lambda name, env: _CapturingRuntime(),
    )
    cfg = tmp_path / "override.py"
    cfg.write_text("X = 1\n", encoding="utf-8")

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
    assert result.exit_code != 0
    assert "inline config" in result.output
    for name in list(sys.modules):
        if name == "demo" or name.startswith("demo."):
            sys.modules.pop(name, None)


def test_tune_child_re_resolves_the_same_config_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from neurogen.config.loader import resolve_experiment
    from neurogen.project import find_project

    for name in list(sys.modules):
        if name == "tune_demo" or name.startswith("tune_demo."):
            sys.modules.pop(name, None)

    (tmp_path / "neurogen.toml").write_text(
        '[project]\npackage = "tune_demo"\n', encoding="utf-8"
    )
    package = tmp_path / "tune_demo"
    for subdir in ("config", "experiments"):
        directory = package / subdir
        directory.mkdir(parents=True)
        (directory / "__init__.py").write_text("", encoding="utf-8")
    base = package / "config" / "rhae.py"
    base.write_text(
        "experiment_name = 'probe'\nseed = 1\n_N = 2\n", encoding="utf-8"
    )
    (package / "experiments" / "rhae.py").write_text(
        "from tune_demo.config.rhae import *\n"
        "experiment_name: str = 'probe'\n",
        encoding="utf-8",
    )
    (package / "config" / "tune.py").write_text(
        "SWEEPS = {'rhae': {'_N': [1, 2]}}\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        "neurogen.runtime.run_lifecycle.create_run", lambda **kwargs: "parent"
    )

    launched: list[list[str]] = []

    def fake_run(cmd: list[str], cwd: str, env: object = None) -> object:
        launched.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("subprocess.run", fake_run)

    result = runner.invoke(
        main.app, ["--project", str(tmp_path), "-e", "rhae", "tune"]
    )
    assert result.exit_code == 0, result.output
    assert launched, "tune launched no child train process"
    for cmd in launched:
        spec_arg = cmd[cmd.index("-e") + 1]
        assert resolve_experiment(
            spec_arg, project=find_project(tmp_path)
        ).config_module == "tune_demo.config.rhae"
