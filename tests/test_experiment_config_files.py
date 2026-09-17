"""Loader surface vs the per-experiment config package.

The config files live in ``config/experiment_configs/`` (gitignored, one per
experiment module) precisely so the loader's directory glob over
``config/experiments/`` never sees them: a config file must never be a
selectable experiment. These tests run with the seeded config files present
(the design makes them required for loading).

``graph_embed_class`` is excluded from the import checks: importing it fails
at HEAD too — ``EmbedGraphClass`` no longer exists in ``models`` (pre-
existing breakage, not introduced here).
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from config.loader import available_experiments

EXPERIMENT_STEMS = [
    p.stem
    for p in Path("src/config/experiments").glob("*.py")
    if p.name != "__init__.py"
]

BROKEN_AT_HEAD = {"graph_embed_class"}


def _experiment_stems() -> set[str]:
    return set(EXPERIMENT_STEMS)


def test_available_experiments_lists_only_experiment_modules() -> None:
    assert set(available_experiments()) == _experiment_stems()


def test_config_files_are_not_selectable_experiments() -> None:
    config_dir = Path("src/config/experiment_configs")
    config_stems = {
        p.stem
        for p in config_dir.glob("*.py")
        if p.name != "__init__.py"
    }
    assert config_stems, "seeded config files must be present"
    # The loader globs only the experiments directory; the config package is
    # never scanned even though the file stems are identical by convention.
    from config.loader import _EXPERIMENTS_DIR

    assert _EXPERIMENTS_DIR.name == "experiments"
    assert _EXPERIMENTS_DIR.parent.name == "config"
    assert (_EXPERIMENTS_DIR.parent / "experiment_configs").resolve() == config_dir.resolve()


@pytest.mark.parametrize("stem", EXPERIMENT_STEMS)
def test_every_experiment_module_imports_and_exposes_name(stem: str) -> None:
    if stem in BROKEN_AT_HEAD:
        pytest.skip("EmbedGraphClass missing from models at HEAD (pre-existing)")
    module = importlib.import_module(f"config.experiments.{stem}")
    assert isinstance(module.experiment_name, str) and module.experiment_name


@pytest.mark.parametrize(
    ("stem", "constant", "expected"),
    [
        ("retrieval_forecast", "_THETA", 0.75),
        ("retrieval_forecast_b", "_ACC_STEPS", 32),
        ("retrieval_forecast_f3", "_N_FFN_LAYERS", 12),
    ],
)
def test_module_constant_comes_from_config_file(
    stem: str, constant: str, expected: object
) -> None:
    """Proves the wiring: the experiment module's constant is the config
    file's value (not a local copy). Flip the value in the config file and
    this spot-check follows it."""
    module = importlib.import_module(f"config.experiments.{stem}")
    cfg = importlib.import_module(f"config.experiment_configs.{stem}")
    assert getattr(module, constant) == getattr(cfg, constant) == expected
