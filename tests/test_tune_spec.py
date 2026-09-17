"""The sweep-spec library: strict validation, grid, naming, splice."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from config.tune_spec import (
    SweepSpec,
    combination_name,
    grid,
    load_sweep,
    validate_sweep,
)

BASE = '''\
experiment_name: str = "X"

seed: int | None = None

_N_QUERIES = 64  # N: query embeddings per paper
_TOP_K = 2

import math

_EXAMPLES_FILTER_EXPR = (
    math.inf
)

FAMILY_SPEC = FamilySpec(
    experiment_name=experiment_name,
    seed=seed,
)
'''


@pytest.fixture()
def base_config(tmp_path: Path) -> Path:
    path = tmp_path / "retrieval_forecast.py"
    path.write_text(BASE, encoding="utf-8")
    return path


def _spec(**variables: list[object]) -> SweepSpec:
    return SweepSpec("retrieval_forecast", variables)


def test_validate_accepts_scalar_targets(base_config: Path) -> None:
    validate_sweep(_spec(_N_QUERIES=[32, 64], seed=[None, 0]), base_config=base_config)


def test_validate_rejects_unknown_variable(base_config: Path) -> None:
    with pytest.raises(ValueError, match="not a module-level assignment"):
        validate_sweep(_spec(_NOPE=[1]), base_config=base_config)


def test_validate_rejects_constructed_call_target(base_config: Path) -> None:
    with pytest.raises(ValueError, match="not a scalar literal"):
        validate_sweep(_spec(FAMILY_SPEC=[1]), base_config=base_config)


def test_validate_rejects_non_literal_assignment(base_config: Path) -> None:
    with pytest.raises(ValueError, match="not a scalar literal"):
        validate_sweep(_spec(_EXAMPLES_FILTER_EXPR=[1]), base_config=base_config)


def test_load_sweep_reads_the_owner_spec(tmp_path: Path) -> None:
    spec_file = tmp_path / "tune.py"
    spec_file.write_text(
        'SWEEPS = {"retrieval_forecast": {"_N_QUERIES": [32, 64], "_TOP_K": [1, 2]}}\n',
        encoding="utf-8",
    )
    spec = load_sweep("retrieval_forecast", spec_path=spec_file)
    assert spec.experiment == "retrieval_forecast"
    assert spec.variables == {"_N_QUERIES": [32, 64], "_TOP_K": [1, 2]}


def test_load_sweep_rejects_unknown_experiment(tmp_path: Path) -> None:
    spec_file = tmp_path / "tune.py"
    spec_file.write_text("SWEEPS = {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no sweep declared"):
        load_sweep("retrieval_forecast", spec_path=spec_file)


def test_grid_is_cartesian_in_declaration_order() -> None:
    spec = _spec(_N_QUERIES=[32, 64], _TOP_K=[1, 2])
    assert grid(spec) == [
        {"_N_QUERIES": 32, "_TOP_K": 1},
        {"_N_QUERIES": 32, "_TOP_K": 2},
        {"_N_QUERIES": 64, "_TOP_K": 1},
        {"_N_QUERIES": 64, "_TOP_K": 2},
    ]


def test_grid_of_empty_spec_is_one_empty_combination() -> None:
    assert grid(_spec()) == [{}]


def test_combination_name_style() -> None:
    assert combination_name({"lr": 1e-3, "bs": 32}) == "lr=0.001-bs=32"


def test_combination_name_quotes_strings() -> None:
    assert combination_name({"mode": "fast"}) == "mode='fast'"
