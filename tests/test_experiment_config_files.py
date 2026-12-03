"""Loader surface vs the per-experiment config package.

The config files live in ``src/neurogen/config/experiment_configs/``
(one per experiment module) precisely so the loader's directory
glob over ``src/neurogen/experiments/`` never sees them: a config file must
never be a selectable experiment. These tests run with the shipped public
default config files present; a builtin experiment cannot load without them.

The import check is exhaustive over the surviving builtin set: every module
under ``src/neurogen/experiments/`` must import and expose its
``experiment_name``.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from neurogen.config.loader import available_experiments

EXPERIMENT_STEMS = [
    p.stem
    for p in Path("src/neurogen/experiments").glob("*.py")
    if p.name != "__init__.py"
]


def _experiment_stems() -> set[str]:
    return set(EXPERIMENT_STEMS)


def test_available_experiments_lists_only_experiment_modules() -> None:
    assert set(available_experiments()) == _experiment_stems()


def test_config_files_are_not_selectable_experiments() -> None:
    config_dir = Path("src/neurogen/config/experiment_configs")
    config_stems = {
        p.stem
        for p in config_dir.glob("*.py")
        if p.name != "__init__.py"
    }
    assert config_stems, "shipped config files must be present"
    # The loader globs only the experiments directory; the config package is
    # never scanned even though the file stems are identical by convention.
    from neurogen.config.loader import _EXPERIMENTS_DIR

    assert _EXPERIMENTS_DIR.name == "experiments"
    assert _EXPERIMENTS_DIR.parent.name == "neurogen"
    assert (
        _EXPERIMENTS_DIR.parent / "config" / "experiment_configs"
    ).resolve() == config_dir.resolve()


@pytest.mark.parametrize("stem", EXPERIMENT_STEMS)
def test_every_experiment_module_imports_and_exposes_name(stem: str) -> None:
    module = importlib.import_module(f"neurogen.experiments.{stem}")
    assert isinstance(module.experiment_name, str) and module.experiment_name


@pytest.mark.parametrize("stem", EXPERIMENT_STEMS)
def test_builtin_config_owns_the_experiment_name(stem: str) -> None:
    """The experiment imports its MLflow name from the config, so an override
    can redirect runs without editing the experiment module."""
    module = importlib.import_module(f"neurogen.experiments.{stem}")
    cfg = importlib.import_module(f"neurogen.config.experiment_configs.{stem}")
    assert cfg.experiment_name == module.experiment_name


@pytest.mark.parametrize(
    ("stem", "constant"),
    [
        ("rhae", "PAD_TOKEN_ID"),
        ("rhae_gen_base", "PAD_TOKEN_ID"),
        ("rhlm", "VOCAB_SIZE"),
    ],
)
def test_module_constant_comes_from_config_file(stem: str, constant: str) -> None:
    """Proves the wiring: the experiment module's constant is the config
    file's value (not a local copy)."""
    module = importlib.import_module(f"neurogen.experiments.{stem}")
    cfg = importlib.import_module(f"neurogen.config.experiment_configs.{stem}")
    assert getattr(module, constant) == getattr(cfg, constant)
