"""The sweep-spec library: strict validation, grid, naming, splice."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from neurogen.config.tune_spec import (
    SweepSpec,
    combination_name,
    grid,
    load_sweep,
    project_tune_path,
    render_config,
    resolve_sweep_path,
    validate_sweep,
)
from neurogen.project import Project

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


def _stages_spec(*stages: dict[str, list[object]]) -> SweepSpec:
    return SweepSpec("retrieval_forecast", stages=stages)


def test_load_sweep_reads_staged_form(tmp_path: Path) -> None:
    spec_file = tmp_path / "tune.py"
    spec_file.write_text(
        'SWEEPS = {"retrieval_forecast": ["_N_QUERIES"]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not a dict of name -> list of values"):
        load_sweep("retrieval_forecast", spec_path=spec_file)

    spec_file.write_text(
        'SWEEPS = {"retrieval_forecast": [{"_N_QUERIES": [32]}]}\n',
        encoding="utf-8",
    )
    spec = load_sweep("retrieval_forecast", spec_path=spec_file)
    assert spec.variables == {}
    assert spec.stages == ({"_N_QUERIES": [32]},)


def test_grid_staged_form_concatenates_per_dict_products() -> None:
    spec = _stages_spec(
        {"_N_QUERIES": [32], "_LR": [1e-3, 1e-4]},
        {"_N_QUERIES": [64], "_LR": [1e-4], "seed": [0, 7]},
    )
    assert grid(spec) == [
        {"_N_QUERIES": 32, "_LR": 0.001},
        {"_N_QUERIES": 32, "_LR": 0.0001},
        {"_N_QUERIES": 64, "_LR": 0.0001, "seed": 0},
        {"_N_QUERIES": 64, "_LR": 0.0001, "seed": 7},
    ]


def test_validate_staged_form_checks_every_stage_name(base_config: Path) -> None:
    validate_sweep(
        _stages_spec({"_N_QUERIES": [32]}, {"_TOP_K": [1]}), base_config=base_config
    )
    with pytest.raises(ValueError, match="not a module-level assignment"):
        validate_sweep(_stages_spec({"_NOPE": [1]}), base_config=base_config)


def test_staged_form_round_trips_through_render(base_config: Path) -> None:
    spec = _stages_spec({"_N_QUERIES": [32]}, {"_N_QUERIES": [64], "seed": [7]})
    validate_sweep(spec, base_config=base_config)
    for overrides in grid(spec):
        temp = render_config("retrieval_forecast", overrides, base_config=base_config)
        assert ast.parse(temp.decode("utf-8"))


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


def test_render_config_splices_only_swept_segments(base_config: Path) -> None:
    temp = render_config(
        "retrieval_forecast",
        {"_N_QUERIES": 32, "seed": 7},
        base_config=base_config,
    )
    temp_lines = temp.decode("utf-8").splitlines()
    base_lines = base_config.read_text(encoding="utf-8").splitlines()
    assert len(temp_lines) == len(base_lines)
    changed = [i for i, (a, b) in enumerate(zip(base_lines, temp_lines)) if a != b]
    # Only the swept assignment lines differ (the AD4 identity clause).
    assert len(changed) == 2
    for i in changed:
        assert "_N_QUERIES" in base_lines[i] or base_lines[i].startswith("seed")
        assert temp_lines[i] in (
            "_N_QUERIES = 32  # N: query embeddings per paper",
            "seed: int | None = 7",
        )


def test_render_config_round_trips_through_validation(base_config: Path) -> None:
    spec = _spec(_N_QUERIES=[32], _TOP_K=[4])
    validate_sweep(spec, base_config=base_config)
    for overrides in grid(spec):
        temp = render_config("retrieval_forecast", overrides, base_config=base_config)
        assert ast.parse(temp.decode("utf-8"))  # temp config still parses


def _project(tmp_path: Path) -> Project:
    marker = tmp_path / "neurogen.toml"
    marker.write_text('[project]\npackage = "demo"\n', encoding="utf-8")
    return Project(
        root=tmp_path,
        package="demo",
        experiments="demo.experiments",
        marker=marker,
    )


def test_project_tune_path_is_under_the_package_config(tmp_path: Path) -> None:
    project = _project(tmp_path)
    assert project_tune_path(project) == tmp_path / "demo" / "config" / "tune.py"


def test_resolve_sweep_path_uses_the_project(tmp_path: Path) -> None:
    project = _project(tmp_path)
    assert resolve_sweep_path("rhae", project=project) == (
        tmp_path / "demo" / "config" / "tune.py"
    )


def test_resolve_sweep_path_requires_a_project(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No neurogen project found"):
        resolve_sweep_path("rhae")


def test_load_sweep_reads_the_project_spec(tmp_path: Path) -> None:
    project = _project(tmp_path)
    spec_path = project_tune_path(project)
    spec_path.parent.mkdir(parents=True)
    spec_path.write_text(
        'SWEEPS = {"rhae": {"_N_QUERIES": [32, 64]}}\n', encoding="utf-8"
    )
    spec = load_sweep("rhae", project=project)
    assert spec.variables == {"_N_QUERIES": [32, 64]}


def test_load_sweep_reports_a_missing_project_spec(tmp_path: Path) -> None:
    project = _project(tmp_path)
    with pytest.raises(ValueError, match="No tune sweep spec"):
        load_sweep("rhae", project=project)


def test_validate_accepts_source_bytes(base_config: Path) -> None:
    source = base_config.read_bytes()
    validate_sweep(_spec(_N_QUERIES=[32], seed=[None, 0]), base_config=source)
    with pytest.raises(ValueError, match="<config source>"):
        validate_sweep(_spec(_NOPE=[1]), base_config=source)


def test_render_accepts_source_bytes(base_config: Path) -> None:
    source = base_config.read_bytes()
    temp = render_config(
        "retrieval_forecast", {"_N_QUERIES": 32}, base_config=source
    )
    assert b"_N_QUERIES = 32" in temp
    assert b'experiment_name: str = "X"' in temp
