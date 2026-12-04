"""Resolved projects carry packaging metadata leniently for deploy."""

from __future__ import annotations

from pathlib import Path

from neurogen.project import load_project


def _marker(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "neurogen.toml").write_text(
        '[project]\npackage = "demo"\nexperiments = "demo.experiments"\n',
        encoding="utf-8",
    )


def test_packaging_metadata_is_populated_from_pyproject(tmp_path: Path) -> None:
    _marker(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        "[build-system]\n"
        'requires = ["setuptools>=77"]\n'
        'build-backend = "setuptools.build_meta"\n'
        "\n"
        "[project]\n"
        'name = "demo-dist"\n'
        'version = "1.2.3"\n'
        'dependencies = ["polars==1", "torch"]\n'
        "\n"
        "[tool.neurogen]\n"
        'custom = "value"\n',
        encoding="utf-8",
    )

    project = load_project(tmp_path)

    assert project.name == "demo-dist"
    assert project.distribution_name == "demo-dist"
    assert project.version == "1.2.3"
    assert project.project_version == "1.2.3"
    assert project.dependencies == ("polars==1", "torch")
    assert project.project_dependencies == ("polars==1", "torch")
    assert project.build_system_requires == ("setuptools>=77",)
    assert project.build_backend == "setuptools.build_meta"
    assert project.tool_neurogen == {"custom": "value"}


def test_marker_only_project_keeps_lenient_defaults(tmp_path: Path) -> None:
    _marker(tmp_path)
    project = load_project(tmp_path)
    assert project.name == ""
    assert project.distribution_name == "demo"
    assert project.version == ""
    assert project.dependencies == ()


def test_malformed_pyproject_does_not_break_discovery(tmp_path: Path) -> None:
    _marker(tmp_path)
    (tmp_path / "pyproject.toml").write_text("not = [toml", encoding="utf-8")
    project = load_project(tmp_path)
    assert project.package == "demo"
    assert project.name == ""
