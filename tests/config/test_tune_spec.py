"""The sweep-spec library: load, validate, grid, naming, and splice.

A sweep spec is project-owned (``<project>/<package>/config/tune.py``) and
declares per experiment either a single dict-of-lists or a list of staged
dicts-of-lists. Validation is strict (AD4): a swept name must be a module-level
scalar-literal assignment in the experiment's base config, so an unknown name
or a constructed value fails at load time. ``render_config`` splices only the
swept assignment segments and inherits every other line unchanged.
"""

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


def single_grid_spec(**variables: list[object]) -> SweepSpec:
    return SweepSpec("retrieval_forecast", variables)


def staged_spec(*stages: dict[str, list[object]]) -> SweepSpec:
    return SweepSpec("retrieval_forecast", stages=stages)


def make_project(tmp_path: Path) -> Project:
    marker = tmp_path / "neurogen.toml"
    marker.write_text('[project]\npackage = "demo"\n', encoding="utf-8")
    return Project(
        root=tmp_path,
        package="demo",
        experiments="demo.experiments",
        marker=marker,
    )


def write_spec(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


# --- loading ---------------------------------------------------------------


class TestLoadSweep:
    def test_reads_the_owner_spec(self, tmp_path: Path) -> None:
        spec_file = write_spec(
            tmp_path / "tune.py",
            'SWEEPS = {"retrieval_forecast": '
            '{"_N_QUERIES": [32, 64], "_TOP_K": [1, 2]}}\n',
        )
        spec = load_sweep("retrieval_forecast", spec_path=spec_file)
        assert spec.experiment == "retrieval_forecast"
        assert spec.variables == {"_N_QUERIES": [32, 64], "_TOP_K": [1, 2]}

    def test_reads_staged_form(self, tmp_path: Path) -> None:
        spec_file = write_spec(
            tmp_path / "tune.py",
            'SWEEPS = {"retrieval_forecast": [{"_N_QUERIES": [32]}]}\n',
        )
        spec = load_sweep("retrieval_forecast", spec_path=spec_file)
        assert spec.variables == {}
        assert spec.stages == ({"_N_QUERIES": [32]},)

    def test_rejects_a_stage_that_is_not_a_dict_of_lists(self, tmp_path: Path) -> None:
        spec_file = write_spec(
            tmp_path / "tune.py",
            'SWEEPS = {"retrieval_forecast": ["_N_QUERIES"]}\n',
        )
        with pytest.raises(ValueError, match="not a dict of name -> list of values"):
            load_sweep("retrieval_forecast", spec_path=spec_file)

    def test_rejects_unknown_experiment(self, tmp_path: Path) -> None:
        spec_file = write_spec(tmp_path / "tune.py", "SWEEPS = {}\n")
        with pytest.raises(ValueError, match="no sweep declared"):
            load_sweep("retrieval_forecast", spec_path=spec_file)

    def test_reads_the_project_spec(self, tmp_path: Path) -> None:
        project = make_project(tmp_path)
        write_spec(
            project_tune_path(project), 'SWEEPS = {"rhae": {"_N_QUERIES": [32, 64]}}\n'
        )
        spec = load_sweep("rhae", project=project)
        assert spec.variables == {"_N_QUERIES": [32, 64]}

    def test_reports_a_missing_project_spec(self, tmp_path: Path) -> None:
        project = make_project(tmp_path)
        with pytest.raises(ValueError, match="No tune sweep spec"):
            load_sweep("rhae", project=project)


# --- validation ------------------------------------------------------------


class TestValidateSweep:
    @pytest.mark.parametrize(
        ("variables", "expected_fragments"),
        [
            pytest.param(
                {"_N_QUERIES": [32, 64]},
                ["_N_QUERIES = 32", "_N_QUERIES = 64"],
                id="single",
            ),
            pytest.param(
                {"_N_QUERIES": [32], "seed": [None, 0]},
                ["_N_QUERIES = 32", "seed: int | None = None", "seed: int | None = 0"],
                id="optional-none",
            ),
            pytest.param(
                {"_TOP_K": [1, 2], "seed": [0]},
                ["_TOP_K = 1", "_TOP_K = 2", "seed: int | None = 0"],
                id="two-names",
            ),
        ],
    )
    def test_accepts_scalar_targets(
        self,
        base_config: Path,
        variables: dict[str, list[object]],
        expected_fragments: list[str],
    ) -> None:
        """An accepted name is also rendable: every swept value appears in a
        config that still parses."""
        spec = single_grid_spec(**variables)
        validate_sweep(spec, base_config=base_config)
        rendered = [
            render_config(
                "retrieval_forecast", overrides, base_config=base_config
            ).decode("utf-8")
            for overrides in grid(spec)
        ]
        assert rendered
        for text in rendered:
            assert ast.parse(text)
        for fragment in expected_fragments:
            assert any(fragment in text for text in rendered), fragment

    @pytest.mark.parametrize(
        ("variables", "message"),
        [
            pytest.param(
                {"_NOPE": [1]}, "not a module-level assignment", id="unknown"
            ),
            pytest.param({"FAMILY_SPEC": [1]}, "not a scalar literal", id="call"),
            pytest.param(
                {"_EXAMPLES_FILTER_EXPR": [1]}, "not a scalar literal", id="computed"
            ),
        ],
    )
    def test_rejects_a_name_that_cannot_be_swept(
        self,
        base_config: Path,
        variables: dict[str, list[object]],
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            validate_sweep(single_grid_spec(**variables), base_config=base_config)

    def test_checks_every_stage_name(self, base_config: Path) -> None:
        validate_sweep(
            staged_spec({"_N_QUERIES": [32]}, {"_TOP_K": [1]}), base_config=base_config
        )
        with pytest.raises(ValueError, match="not a module-level assignment"):
            validate_sweep(staged_spec({"_NOPE": [1]}), base_config=base_config)

    def test_accepts_source_bytes_and_labels_them(self, base_config: Path) -> None:
        source = base_config.read_bytes()
        validate_sweep(
            single_grid_spec(_N_QUERIES=[32], seed=[None, 0]), base_config=source
        )
        with pytest.raises(ValueError, match="<config source>"):
            validate_sweep(single_grid_spec(_NOPE=[1]), base_config=source)


# --- grid ------------------------------------------------------------------


class TestGrid:
    def test_is_cartesian_in_declaration_order(self) -> None:
        spec = single_grid_spec(_N_QUERIES=[32, 64], _TOP_K=[1, 2])
        assert grid(spec) == [
            {"_N_QUERIES": 32, "_TOP_K": 1},
            {"_N_QUERIES": 32, "_TOP_K": 2},
            {"_N_QUERIES": 64, "_TOP_K": 1},
            {"_N_QUERIES": 64, "_TOP_K": 2},
        ]

    def test_of_empty_spec_is_one_empty_combination(self) -> None:
        assert grid(single_grid_spec()) == [{}]

    def test_staged_form_concatenates_per_dict_products(self) -> None:
        spec = staged_spec(
            {"_N_QUERIES": [32], "_LR": [1e-3, 1e-4]},
            {"_N_QUERIES": [64], "_LR": [1e-4], "seed": [0, 7]},
        )
        assert grid(spec) == [
            {"_N_QUERIES": 32, "_LR": 0.001},
            {"_N_QUERIES": 32, "_LR": 0.0001},
            {"_N_QUERIES": 64, "_LR": 0.0001, "seed": 0},
            {"_N_QUERIES": 64, "_LR": 0.0001, "seed": 7},
        ]


# --- naming ----------------------------------------------------------------


class TestCombinationName:
    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            pytest.param(
                {"lr": 1e-3, "bs": 32}, "lr=0.001-bs=32", id="numbers"
            ),
            pytest.param({"mode": "fast"}, "mode='fast'", id="string-quoted"),
            pytest.param({}, "", id="empty"),
        ],
    )
    def test_name(
        self, overrides: dict[str, object], expected: str
    ) -> None:
        assert combination_name(overrides) == expected


# --- splice ----------------------------------------------------------------


class TestRenderConfig:
    def test_splices_only_swept_segments(self, base_config: Path) -> None:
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

    @pytest.mark.parametrize(
        "spec",
        [
            pytest.param(
                single_grid_spec(_N_QUERIES=[32], _TOP_K=[4]), id="single"
            ),
            pytest.param(
                staged_spec({"_N_QUERIES": [32]}, {"_N_QUERIES": [64], "seed": [7]}),
                id="staged",
            ),
        ],
    )
    def test_round_trips_through_validation(
        self, base_config: Path, spec: SweepSpec
    ) -> None:
        """Every validated combination renders a config that still parses and
        carries the swept values it was given."""
        validate_sweep(spec, base_config=base_config)
        combos = grid(spec)
        assert combos
        for overrides in combos:
            text = render_config(
                "retrieval_forecast", overrides, base_config=base_config
            ).decode("utf-8")
            assert ast.parse(text)
            for name in overrides:
                assert name in text

    def test_accepts_source_bytes(self, base_config: Path) -> None:
        source = base_config.read_bytes()
        temp = render_config(
            "retrieval_forecast", {"_N_QUERIES": 32}, base_config=source
        )
        assert b"_N_QUERIES = 32" in temp
        assert b'experiment_name: str = "X"' in temp

    def test_rejects_an_unknown_name(self, base_config: Path) -> None:
        with pytest.raises(ValueError, match="not a module-level assignment"):
            render_config("retrieval_forecast", {"_NOPE": 1}, base_config=base_config)

    def test_rejects_a_multi_line_assignment(self, tmp_path: Path) -> None:
        path = write_spec(tmp_path / "multi.py", "_X = 1 + \\\n    2\n")
        with pytest.raises(ValueError, match="cannot splice multi-line assignment"):
            render_config("retrieval_forecast", {"_X": 3}, base_config=path)


# --- spec path resolution --------------------------------------------------


class TestSweepPath:
    def test_project_tune_path_is_under_the_package_config(
        self, tmp_path: Path
    ) -> None:
        project = make_project(tmp_path)
        assert project_tune_path(project) == tmp_path / "demo" / "config" / "tune.py"

    def test_resolve_sweep_path_uses_the_project(self, tmp_path: Path) -> None:
        project = make_project(tmp_path)
        assert resolve_sweep_path("rhae", project=project) == (
            tmp_path / "demo" / "config" / "tune.py"
        )

    def test_resolve_sweep_path_explicit_spec_path_wins(self, tmp_path: Path) -> None:
        project = make_project(tmp_path)
        explicit = tmp_path / "elsewhere" / "tune.py"
        assert (
            resolve_sweep_path("rhae", project=project, spec_path=explicit) == explicit
        )

    def test_resolve_sweep_path_requires_a_project(self) -> None:
        with pytest.raises(ValueError, match="No neurogen project found"):
            resolve_sweep_path("rhae")
