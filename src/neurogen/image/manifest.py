"""Strict project packaging metadata for the project-wheel deploy.

``pyproject.toml`` is the authoritative project manifest for 0.10.0. Deploy
needs a static distribution name, version, dependency list, and build backend;
anything dynamic is rejected before the Modal CLI is invoked. The lazier
discovery parser in :mod:`neurogen.project` keeps the CLI usable for projects
that are not being deployed.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from neurogen.project import Project


@dataclass(frozen=True)
class ProjectManifest:
    """The packaging fields the project-wheel deploy needs."""

    name: str
    version: str
    dependencies: tuple[str, ...]
    build_backend: str
    build_requires: tuple[str, ...] = ()


def _root(project: Project | str | Path) -> Path:
    if isinstance(project, Project):
        return project.root
    return Path(project).expanduser().resolve()


def _string_list(value: object, *, key: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(
        not isinstance(item, str) for item in value
    ):
        raise ValueError(f"{key} must be a list of strings")
    return tuple(value)


def read_project_manifest(project: Project | str | Path) -> ProjectManifest:
    """Read and validate the project's static packaging metadata.

    Raises :class:`ValueError` for a missing ``pyproject.toml``, missing
    ``[project].name`` or version, a dynamic version or dependency list, or a
    missing build backend. The resolved project's ``package`` is not required
    here; the wheel-content check uses it separately.
    """
    root = _root(project)
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        # Keep the diagnostic phrase before the project path: Rich wraps long
        # CLI errors at the terminal width, and a path-prefixed message can
        # split "no pyproject.toml" across lines in deploy output.
        raise ValueError(
            f"no pyproject.toml in project {root}; a deploy or image export "
            "needs a buildable Python package with a [project] table."
        )
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"Cannot read {pyproject}: {exc}") from exc

    table = data.get("project")
    if not isinstance(table, dict):
        raise ValueError(f"{pyproject} has no [project] table")

    dynamic = _string_list(table.get("dynamic"), key="[project].dynamic")
    if "version" in dynamic:
        raise ValueError(
            f"dynamic version in {pyproject}: deploy and image export need a "
            "static [project].version so the wheel version can be checked."
        )
    if "dependencies" in dynamic:
        raise ValueError(
            f"dynamic dependencies in {pyproject}: deploy reads the base "
            "[project].dependencies list and does not run a resolver."
        )

    name = table.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"{pyproject} has no static [project].name")

    version = table.get("version")
    if not isinstance(version, str) or not version:
        raise ValueError(
            f"{pyproject} has no static [project].version (dynamic or missing "
            "versions are unsupported)"
        )

    dependencies = _string_list(
        table.get("dependencies"), key="[project].dependencies"
    )

    build = data.get("build-system")
    if not isinstance(build, dict):
        raise ValueError(
            f"{pyproject} has no [build-system] table; deploy needs a build "
            "backend to build the project wheel"
        )
    backend = build.get("build-backend")
    if not isinstance(backend, str) or not backend:
        raise ValueError(
            f"{pyproject} has no [build-system].build-backend; deploy needs a "
            "build backend to build the project wheel"
        )
    requires = _string_list(
        build.get("requires"), key="[build-system].requires"
    )

    return ProjectManifest(
        name=name,
        version=version,
        dependencies=dependencies,
        build_backend=backend,
        build_requires=requires,
    )


__all__ = ["ProjectManifest", "read_project_manifest"]
