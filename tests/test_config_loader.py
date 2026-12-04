"""Loader contract tests (plan v2.5.0, branch loader-dedup).

Pins the shared validate-and-build block behind ``load_experiment`` and
``load_experiment_from_path``: both paths keep their signatures, their
existence-check exception types, and their exact error messages, and both
validate experiment_name, build, and the Experiment return value.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from neurogen.config import loader
from neurogen.config.experiment import Experiment
from neurogen.config.loader import load_experiment, load_experiment_from_path

# The stub build ignores its arguments; Any keeps the stub modules honest
# without dragging real RunContext/Env wiring into the loader tests.
RUNTIME: Any = object()
ENV: Any = object()


def _make_stub_module_text(
    *,
    experiment_name: object = "stub",
    build_returns: object = None,
    module_seed: object = None,
    experiment_seed: object = None,
) -> str:
    """Return a stub experiment module; ``build`` returns a real Experiment
    when ``build_returns`` is a string, otherwise the raw value.

    ``module_seed`` writes a module-level ``seed`` declaration (None omits
    the line, which the loader treats as ``None``). ``experiment_seed`` sets
    the ``seed`` field on the constructed Experiment (None omits it)."""
    if isinstance(build_returns, str):
        seed_line = "" if experiment_seed is None else f" seed={experiment_seed!r},"
        returns = (
            "Experiment(\n"
            f"    experiment_name={build_returns!r},{seed_line} model=None,\n"
            "    strategy=None, tracker=None, train_loader=None, val_loader=None,\n"
            "    checkpoints=None, epochs=1, eval_interval=1,\n"
            "    checkpoint_interval=1,\n"
            ")"
        )
        header = "from neurogen.config.experiment import Experiment\n\n"
    else:
        returns = repr(build_returns)
        header = ""
    seed_decl = "" if module_seed is None else f"\nseed = {module_seed!r}\n"
    return (
        f"{header}experiment_name = {experiment_name!r}\n{seed_decl}\n\n"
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

    def test_module_name_sets_the_artifact_module_identity(self, tmp_path: Path):
        """A carried project artifact executes under its real dotted name."""
        module = tmp_path / "stub.py"
        module.write_text(_make_stub_module_text(build_returns="stub"))
        key = "demo.experiments.stub"
        sys.modules.pop(key, None)
        try:
            load_experiment_from_path(
                module, RUNTIME, env=ENV, module_name=key
            )
            loaded = sys.modules[key]
            assert loaded.__name__ == key
            assert loaded.__package__ == "demo.experiments"
            assert Path(loaded.__file__).resolve() == module.resolve()
        finally:
            sys.modules.pop(key, None)

    def test_no_module_name_keeps_the_artifact_identity(self, tmp_path: Path):
        module = tmp_path / "stub.py"
        module.write_text(_make_stub_module_text(build_returns="stub"))
        key = "neurogen.experiments._artifact.stub"
        sys.modules.pop(key, None)
        try:
            load_experiment_from_path(module, RUNTIME, env=ENV)
            loaded = sys.modules[key]
            assert loaded.__package__ == "neurogen.experiments._artifact"
        finally:
            sys.modules.pop(key, None)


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


class TestModuleSeed:
    """The module seed contract: declaration, validation, and equality."""

    def test_declared_seed_copies_through_when_build_wires_it(self, tmp_path: Path):
        module = tmp_path / "stub.py"
        module.write_text(
            _make_stub_module_text(
                build_returns="stub", module_seed=7, experiment_seed=7
            )
        )

        experiment = load_experiment_from_path(module, RUNTIME, env=ENV)

        assert experiment.seed == 7

    def test_non_int_seed_message(self, tmp_path: Path):
        module = tmp_path / "bad_seed.py"
        module.write_text(
            _make_stub_module_text(
                build_returns="stub", module_seed="not an int", experiment_seed=None
            )
        )
        with pytest.raises(
            ValueError, match=r"^Experiment file must declare an int or None 'seed'$"
        ):
            load_experiment_from_path(module, RUNTIME, env=ENV)

    def test_mismatch_between_declared_and_built_seed_message(self, tmp_path: Path):
        module = tmp_path / "forgetful.py"
        module.write_text(
            _make_stub_module_text(
                build_returns="stub", module_seed=7, experiment_seed=None
            )
        )
        with pytest.raises(
            ValueError,
            match=(
                r"^Experiment file declared seed 7 but build\(\) returned seed None;"
                r" a module declaring a seed must copy it onto the Experiment$"
            ),
        ):
            load_experiment_from_path(module, RUNTIME, env=ENV)

    def test_no_declared_seed_stays_none(self, tmp_path: Path):
        module = tmp_path / "stub.py"
        module.write_text(_make_stub_module_text(build_returns="stub"))

        experiment = load_experiment_from_path(module, RUNTIME, env=ENV)

        assert experiment.seed is None

    def test_name_path_mismatch_message(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        (tmp_path / "stub.py").write_text(
            _make_stub_module_text(
                build_returns="stub", module_seed=7, experiment_seed=None
            )
        )
        monkeypatch.setattr(loader, "_EXPERIMENTS_DIR", tmp_path)
        with pytest.raises(
            ValueError, match=r"^Experiment 'stub' declared seed 7 but"
        ):
            load_experiment("stub", RUNTIME, env=ENV)

    def test_declared_seed_seeds_torch_and_numpy_before_build(self, tmp_path: Path):
        """build() sees the torch and numpy globals already seeded."""
        capture = tmp_path / "seen.json"
        module = tmp_path / "stub.py"
        module.write_text(
            _make_stub_module_text(
                build_returns="stub", module_seed=42, experiment_seed=42
            )
            + "def _capture():\n"
            "    import json\n"
            "    import numpy\n"
            "    import torch\n"
            "    seen_torch = torch.initial_seed()\n"
            "    numpy_first = int.from_bytes(numpy.random.bytes(8), 'little')\n"
            "    numpy_reset = numpy.random.RandomState(42).bytes(8)\n"
            "    numpy_match = numpy_first == int.from_bytes(numpy_reset, 'little')\n"
            f"    with open({str(capture)!r}, 'w') as fh:\n"
            "        json.dump([seen_torch, numpy_match], fh)\n"
        )
        # Wrap build so the capture runs inside the loader's build() call.
        module.write_text(
            module.read_text()
            + "\n_orig_build = build\n\n\n"
            "def build(runtime, env):\n"
            "    _capture()\n"
            "    return _orig_build(runtime, env)\n"
        )

        load_experiment_from_path(module, RUNTIME, env=ENV)

        import json

        seen_torch, numpy_match = json.loads(capture.read_text())
        assert seen_torch == 42
        assert numpy_match is True


class TestReadExperimentConfig:
    """The trigger reads instance-config bytes to ship in the job payload.

    The Modal image bakes only the public default configs, so
    ``apps/train.py`` and ``apps/eval.py`` read the chosen
    ``src/neurogen/config/experiment_configs/`` bytes client-side and carry
    them to the container.
    """

    def test_path_is_the_config_package_sibling(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(loader, "_EXPERIMENT_CONFIGS_DIR", tmp_path)
        assert loader.experiment_config_path("stub") == tmp_path / "stub.py"

    def test_reads_bytes_for_known_stem(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        payload = b"experiment_name = 'stub'\n_X = 1\n"
        (tmp_path / "stub.py").write_bytes(payload)
        monkeypatch.setattr(loader, "_EXPERIMENT_CONFIGS_DIR", tmp_path)
        assert loader.read_experiment_config("stub") == payload

    def test_missing_stem_raises_value_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(loader, "_EXPERIMENT_CONFIGS_DIR", tmp_path)
        with pytest.raises(
            ValueError, match=r"No instance config for experiment 'nope'"
        ):
            loader.read_experiment_config("nope")
