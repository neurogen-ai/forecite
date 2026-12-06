"""Project discovery and config-root resolution (plan section 7.2/7.3).

A project is declared by a ``neurogen.toml`` marker or a ``[tool.neurogen]``
table in ``pyproject.toml``. Discovery walks up from the working directory;
``--project`` overrides it. These tests cover the resolver directly, without a
CLI invocation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from neurogen import project as project_mod
from neurogen.project import (
    MARKER_NAME,
    PROJECT_ENV_VAR,
    Project,
    ensure_importable,
    find_project,
    load_project,
    project_config_path,
    resolve_project,
    set_project_override,
)

MARKER = '[project]\npackage = "demo"\nexperiments = "demo.experiments"\n'
PYPROJECT = (
    "[project]\n"
    'name = "demo"\n'
    "\n"
    "[tool.neurogen]\n"
    'package = "demo"\n'
    'experiments = "demo.experiments"\n'
)


def _write_marker(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    marker = root / MARKER_NAME
    marker.write_text(MARKER, encoding="utf-8")
    return marker


def test_neurogen_toml_marker_resolves_package_and_experiments(
    tmp_path: Path,
) -> None:
    _write_marker(tmp_path)
    project = find_project(tmp_path)
    assert project is not None
    assert project.root == tmp_path.resolve()
    assert project.package == "demo"
    assert project.experiments == "demo.experiments"
    assert project.marker.name == MARKER_NAME


def test_tool_neurogen_table_in_pyproject_is_a_marker(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    project = find_project(tmp_path)
    assert project is not None
    assert project.root == tmp_path.resolve()
    assert project.package == "demo"


def test_plain_pyproject_is_not_a_marker(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = \"x\"\n", encoding="utf-8"
    )
    assert find_project(tmp_path) is None


def test_experiments_defaults_to_package_experiments(tmp_path: Path) -> None:
    (tmp_path / MARKER_NAME).write_text(
        '[project]\npackage = "demo"\n', encoding="utf-8"
    )
    project = find_project(tmp_path)
    assert project is not None
    assert project.experiments == "demo.experiments"


def test_marker_without_package_is_ignored(tmp_path: Path) -> None:
    (tmp_path / MARKER_NAME).write_text("[project]\n", encoding="utf-8")
    assert find_project(tmp_path) is None


def test_discovery_walks_up_to_an_ancestor(tmp_path: Path) -> None:
    _write_marker(tmp_path)
    nested = tmp_path / "a" / "b" / "c"
    nested.mkdir(parents=True)
    project = find_project(nested)
    assert project is not None
    assert project.root == tmp_path.resolve()


def test_no_marker_anywhere_returns_none(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    # tmp_path has no ancestor marker; tmp_path itself is empty.
    assert find_project(nested) is None


def test_load_project_rejects_a_non_project_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a neurogen project"):
        load_project(tmp_path)


def test_explicit_project_overrides_discovery(tmp_path: Path) -> None:
    outer = tmp_path / "outer"
    inner = tmp_path / "inner"
    _write_marker(outer)
    _write_marker(inner)
    project = resolve_project(inner, start=outer)
    assert project is not None
    assert project.root == inner.resolve()


def test_pinned_override_wins_over_discovery(tmp_path: Path) -> None:
    pinned_root = tmp_path / "pinned"
    _write_marker(pinned_root)
    pinned = load_project(pinned_root)
    set_project_override(pinned)
    try:
        assert resolve_project(start=tmp_path) == pinned
    finally:
        set_project_override(None)


def test_explicit_project_beats_the_pinned_override(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_marker(first)
    _write_marker(second)
    set_project_override(load_project(first))
    try:
        assert resolve_project(second) == load_project(second)
    finally:
        set_project_override(None)


def test_environment_variable_pins_a_project_when_cwd_has_no_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "project"
    _write_marker(root)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv(PROJECT_ENV_VAR, str(root))

    project = resolve_project(start=elsewhere)

    assert project == load_project(root)


def test_cwd_project_wins_over_the_environment_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    here = tmp_path / "here"
    pinned = tmp_path / "pinned"
    _write_marker(here)
    _write_marker(pinned)
    monkeypatch.setenv(PROJECT_ENV_VAR, str(pinned))

    assert resolve_project(start=here) == load_project(here)


def test_explicit_project_wins_over_the_environment_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pinned = tmp_path / "pinned"
    explicit = tmp_path / "explicit"
    _write_marker(pinned)
    _write_marker(explicit)
    monkeypatch.setenv(PROJECT_ENV_VAR, str(pinned))

    assert resolve_project(explicit) == load_project(explicit)


def test_invalid_environment_project_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(PROJECT_ENV_VAR, str(tmp_path))

    with pytest.raises(ValueError, match="not a neurogen project"):
        resolve_project()


def test_invalid_explicit_project_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a neurogen project"):
        resolve_project(tmp_path)


def test_config_path_prefers_root_config_toml(tmp_path: Path) -> None:
    _write_marker(tmp_path)
    (tmp_path / "config.toml").write_text("[env]\n", encoding="utf-8")
    legacy = tmp_path / "config"
    legacy.mkdir()
    (legacy / "config.toml").write_text("[env]\n", encoding="utf-8")
    project = load_project(tmp_path)
    assert project_config_path(project) == tmp_path / "config.toml"


def test_config_path_accepts_legacy_config_dir(tmp_path: Path) -> None:
    _write_marker(tmp_path)
    legacy = tmp_path / "config"
    legacy.mkdir()
    (legacy / "config.toml").write_text("[env]\n", encoding="utf-8")
    project = load_project(tmp_path)
    assert project_config_path(project) == legacy / "config.toml"


def test_config_path_is_none_without_a_project() -> None:
    assert project_config_path(None) is None


def test_ensure_importable_prepends_the_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_marker(tmp_path)
    project: Project = load_project(tmp_path)
    root = str(project.root)
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert root not in sys.path
    ensure_importable(project)
    assert sys.path[0] == root
    # Idempotent: a second call does not duplicate the entry.
    ensure_importable(project)
    assert sys.path.count(root) == 1


def test_marker_name_is_neurogen_toml() -> None:
    assert project_mod.MARKER_NAME == "neurogen.toml"
