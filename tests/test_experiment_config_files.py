"""Loader surface vs the per-experiment config package.

The config files live in ``config/experiment_configs/`` (gitignored, one per
experiment module) precisely so the loader's directory glob over
``config/experiments/`` never sees them: a config file must never be a
selectable experiment. These tests run with the seeded config files present
(the design makes them required for loading).
"""

from __future__ import annotations

from pathlib import Path

from config.loader import available_experiments


def _experiment_stems() -> set[str]:
    experiments_dir = Path("src/config/experiments")
    return {
        p.stem
        for p in experiments_dir.glob("*.py")
        if p.name != "__init__.py"
    }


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
    assert config_stems.isdisjoint(set(available_experiments()))
