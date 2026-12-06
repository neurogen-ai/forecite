"""Project discovery for the neurogen CLI.

A *project* is a directory that declares itself with a ``neurogen.toml``
marker or a ``[tool.neurogen]`` table in its ``pyproject.toml``. The marker
names the importable package and the module its experiments live in, so the
CLI can import user code directly without an editable install
(plans/releases/archive/0.1.md sections 7.2 and 7.4).

Import-light on purpose: only the standard library, so ``import
neurogen.cli`` keeps its weight guarantees
(docs/design/lazy-import-boundary.md).
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Marker filename written by ``neurogen init``.
MARKER_NAME = "neurogen.toml"
#: Environment variable that pins a project for runtimes without a checkout.
PROJECT_ENV_VAR = "NEUROGEN_PROJECT"
#: ``pyproject.toml`` table read as an alternative marker.
_TOOL_SECTION = ("tool", "neurogen")


@dataclass(frozen=True)
class Project:
    """A resolved neurogen project.

    ``root`` is the directory that holds the marker; ``package`` is the
    importable package name; ``experiments`` is the dotted module experiments
    live in. ``root`` is what the CLI prepends to ``sys.path``.
    """

    root: Path
    package: str
    experiments: str
    marker: Path
    # Packaging metadata from ``<root>/pyproject.toml``. Populated leniently by
    # discovery: a marker-only project keeps the empty defaults and strict
    # validation happens in ``neurogen.image.manifest``.
    name: str = ""
    version: str = ""
    dependencies: tuple[str, ...] = ()
    build_system_requires: tuple[str, ...] = ()
    build_backend: str = ""
    tool_neurogen: dict[str, Any] = field(default_factory=dict, hash=False)

    @property
    def distribution_name(self) -> str:
        """The project distribution name: ``[project].name`` or the package."""
        return self.name or self.package

    @property
    def project_version(self) -> str:
        """The static project version, or ``""`` when not declared."""
        return self.version

    @property
    def project_dependencies(self) -> tuple[str, ...]:
        """The base ``[project].dependencies`` requirements."""
        return self.dependencies


def _marker_table(data: dict, marker: Path) -> dict | None:
    """Return the project table from a parsed marker document."""
    if marker.name == MARKER_NAME:
        table = data.get("project")
    else:
        table = data
        for key in _TOOL_SECTION:
            if not isinstance(table, dict):
                return None
            table = table.get(key)
    return table if isinstance(table, dict) else None


def _string_tuple(value: object) -> tuple[str, ...]:
    """Return the string entries of a TOML list, ignoring anything else."""
    if not isinstance(value, list):
        return ()
    return tuple(item for item in value if isinstance(item, str))


def _packaging_metadata(root: Path) -> dict[str, Any]:
    """Read packaging fields from ``<root>/pyproject.toml`` leniently.

    Discovery must still work for a marker-only project or a malformed
    ``pyproject.toml``; the deploy path validates the same file strictly in
    :mod:`neurogen.image.manifest`.
    """
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return {}
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    project = data.get("project")
    project = project if isinstance(project, dict) else {}
    build = data.get("build-system")
    build = build if isinstance(build, dict) else {}
    tool = data.get("tool")
    tool = tool if isinstance(tool, dict) else {}
    neurogen = tool.get("neurogen")
    name = project.get("name")
    version = project.get("version")
    backend = build.get("build-backend")
    return {
        "name": name if isinstance(name, str) else "",
        "version": version if isinstance(version, str) else "",
        "dependencies": _string_tuple(project.get("dependencies")),
        "build_system_requires": _string_tuple(build.get("requires")),
        "build_backend": backend if isinstance(backend, str) else "",
        "tool_neurogen": dict(neurogen) if isinstance(neurogen, dict) else {},
    }


def _parse_marker(marker: Path) -> Project | None:
    """Parse ``marker`` into a :class:`Project`, or ``None`` when invalid."""
    try:
        data = tomllib.loads(marker.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    table = _marker_table(data, marker)
    if table is None:
        return None
    package = table.get("package")
    if not isinstance(package, str) or not package:
        return None
    experiments = table.get("experiments", f"{package}.experiments")
    if not isinstance(experiments, str) or not experiments:
        return None
    return Project(
        root=marker.parent,
        package=package,
        experiments=experiments,
        marker=marker,
        **_packaging_metadata(marker.parent),
    )


def _project_in(directory: Path) -> Project | None:
    """Return the project declared directly in ``directory``, if any."""
    marker = directory / MARKER_NAME
    if marker.is_file():
        project = _parse_marker(marker)
        if project is not None:
            return project
    pyproject = directory / "pyproject.toml"
    if pyproject.is_file():
        return _parse_marker(pyproject)
    return None


def find_project(start: Path | None = None) -> Project | None:
    """Walk up from ``start`` (default: cwd) for the nearest project marker.

    Returns ``None`` when no ancestor declares a project. A ``pyproject.toml``
    without a ``[tool.neurogen]`` table is not a marker.
    """
    base = (start or Path.cwd())
    base = base.resolve()
    if base.is_file():
        base = base.parent
    for directory in [base, *base.parents]:
        project = _project_in(directory)
        if project is not None:
            return project
    return None


def load_project(path: str | Path) -> Project:
    """Load the project at ``path`` (a root directory or a marker file).

    Raises :class:`ValueError` when ``path`` is not a neurogen project, naming
    the marker it looked for.
    """
    candidate = Path(path).expanduser()
    if candidate.is_file():
        project = _parse_marker(candidate)
        if project is None:
            raise ValueError(
                f"{candidate} is not a neurogen project marker; expected a "
                f"[project] table with a 'package' key"
            )
        return project
    project = _project_in(candidate)
    if project is None:
        raise ValueError(
            f"{candidate} is not a neurogen project (no {MARKER_NAME} or "
            "[tool.neurogen] table); run `neurogen init` there"
        )
    return project


#: Process-wide project chosen by the root CLI ``--project`` option. The root
#: callback sets it once; every subcommand and helper resolves the same
#: project through :func:`resolve_project` without threading the value.
_override: Project | None = None


def set_project_override(project: Project | None) -> None:
    """Pin the process's project (the root CLI ``--project`` value)."""
    global _override
    _override = project


def resolve_project(
    explicit: str | Path | None = None,
    start: Path | None = None,
) -> Project | None:
    """Resolve the project for a run.

    ``explicit`` (the root CLI ``--project`` option) wins outright and raises
    when it does not name a project. A project pinned by
    :func:`set_project_override` wins next. Otherwise the nearest ancestor
    marker of ``start`` (default: cwd) is used. ``NEUROGEN_PROJECT`` is the
    last fallback when cwd discovers no project, so it cannot hijack another
    project directory. The result is ``None`` when nothing declares a project
    — builtin experiments need no project.
    """
    if explicit is not None:
        return load_project(explicit)
    if _override is not None:
        return _override
    project = find_project(start)
    if project is not None:
        return project
    pinned = os.environ.get(PROJECT_ENV_VAR)
    if pinned:
        return load_project(pinned)
    return None


def project_config_path(project: Project | None) -> Path | None:
    """Return the project's user config file, or ``None``.

    ``config.toml`` at the project root is the documented location; the
    historical ``config/config.toml`` layout is accepted as a fallback so a
    repository that predates the project layout keeps working.
    """
    if project is None:
        return None
    for candidate in (
        project.root / "config.toml",
        project.root / "config" / "config.toml",
    ):
        if candidate.is_file():
            return candidate
    return None


def ensure_importable(project: Project) -> None:
    """Prepend the project root to ``sys.path`` so its package imports.

    The parent of the project package is the project root, matching the
    generated layout where ``<root>/<package>/`` holds the code
    (section 7.4). Idempotent.
    """
    import sys

    root = str(project.root)
    if root not in sys.path:
        sys.path.insert(0, root)
