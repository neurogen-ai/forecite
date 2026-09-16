"""Loader contract tests (plan v2.5.0, branch loader-dedup).

Pins the shared validate-and-build block behind ``load_experiment`` and
``load_experiment_from_path``: both paths keep their signatures, their
existence-check exception types, and their exact error messages, and both
validate experiment_name, build, and the Experiment return value.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from config import loader
from config.experiment import Experiment
from config.loader import load_experiment, load_experiment_from_path

# The stub build ignores its arguments; Any keeps the stub modules honest
# without dragging real RunContext/Env wiring into the loader tests.
RUNTIME: Any = object()
ENV: Any = object()


def _make_stub_module_text(
    *,
    experiment_name: object = "stub",
    build_returns: object = None,
) -> str:
    """Return a stub experiment module; ``build`` returns a real Experiment
    when ``build_returns`` is a string, otherwise the raw value."""
    if isinstance(build_returns, str):
        returns = (
            "Experiment(\n"
            f"    experiment_name={build_returns!r}, model=None, strategy=None,\n"
            "    tracker=None, train_loader=None, val_loader=None,\n"
            "    checkpoints=None, epochs=1, eval_interval=1,\n"
            "    checkpoint_interval=1,\n"
            ")"
        )
        header = "from config.experiment import Experiment\n\n"
    else:
        returns = repr(build_returns)
        header = ""
    return (
        f"{header}experiment_name = {experiment_name!r}\n\n\n"
        f"def build(runtime, env):\n    return {returns}\n"
    )


class TestLoadExperimentFromPath:
    def test_happy_path_builds_and_returns_experiment(self, tmp_path: Path):
        module = tmp_path / "stub.py"
        module.write_text(_make_stub_module_text(build_returns="stub"))

        experiment = load_experiment_from_path(module, RUNTIME, env=ENV)

        assert isinstance(experiment, Experiment)
        assert experiment.experiment_name == "stub"

    def test_missing_file_raises_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError, match="Experiment file not found"):
            load_experiment_from_path(tmp_path / "nope.py", RUNTIME, env=ENV)

    def test_non_string_experiment_name_message(self, tmp_path: Path):
        module = tmp_path / "bad_name.py"
        module.write_text(_make_stub_module_text(experiment_name=42))
        with pytest.raises(
            ValueError,
            match=r"^Experiment file must declare a string 'experiment_name'$",
        ):
            load_experiment_from_path(module, RUNTIME, env=ENV)

    def test_non_callable_build_message(self, tmp_path: Path):
        module = tmp_path / "bad_build.py"
        module.write_text("experiment_name = 'stub'\nbuild = 'not callable'\n")
        with pytest.raises(
            ValueError,
            match=r"^Experiment file must define a callable 'build\(runtime, env\)'$",
        ):
            load_experiment_from_path(module, RUNTIME, env=ENV)

    def test_non_experiment_return_message(self, tmp_path: Path):
        module = tmp_path / "bad_return.py"
        module.write_text(_make_stub_module_text(build_returns=123))
        with pytest.raises(
            ValueError,
            match=r"^Experiment file build\(\) must return an Experiment instance$",
        ):
            load_experiment_from_path(module, RUNTIME, env=ENV)


class TestLoadExperiment:
    def test_happy_path_builds_and_returns_experiment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        (tmp_path / "stub.py").write_text(_make_stub_module_text(build_returns="stub"))
        monkeypatch.setattr(loader, "_EXPERIMENTS_DIR", tmp_path)

        experiment = load_experiment("stub", RUNTIME, env=ENV)

        assert isinstance(experiment, Experiment)
        assert experiment.experiment_name == "stub"

    def test_unknown_experiment_message(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(loader, "_EXPERIMENTS_DIR", tmp_path)
        with pytest.raises(ValueError, match=r"^Unknown experiment 'nope'\."):
            load_experiment("nope", RUNTIME, env=ENV)

    def test_non_string_experiment_name_message(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        (tmp_path / "stub.py").write_text(_make_stub_module_text(experiment_name=42))
        monkeypatch.setattr(loader, "_EXPERIMENTS_DIR", tmp_path)
        with pytest.raises(
            ValueError,
            match=r"^Experiment 'stub' must declare a string 'experiment_name'$",
        ):
            load_experiment("stub", RUNTIME, env=ENV)

    def test_non_callable_build_message(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        (tmp_path / "stub.py").write_text(
            "experiment_name = 'stub'\nbuild = 'not callable'\n"
        )
        monkeypatch.setattr(loader, "_EXPERIMENTS_DIR", tmp_path)
        with pytest.raises(
            ValueError,
            match=r"^Experiment 'stub' must define a callable 'build\(runtime, env\)'$",
        ):
            load_experiment("stub", RUNTIME, env=ENV)

    def test_non_experiment_return_message(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        (tmp_path / "stub.py").write_text(_make_stub_module_text(build_returns=123))
        monkeypatch.setattr(loader, "_EXPERIMENTS_DIR", tmp_path)
        with pytest.raises(
            ValueError,
            match=r"^Experiment 'stub'\.build\(\) must return an Experiment instance$",
        ):
            load_experiment("stub", RUNTIME, env=ENV)
