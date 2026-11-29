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

import tomllib
from dataclasses import dataclass
from pathlib import Path

#: Marker filename written by ``neurogen init``.
MARKER_NAME = "neurogen.toml"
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
        root=marker.parent, package=package, experiments=experiments, marker=marker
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
    marker of ``start`` (default: cwd) is used, or ``None`` when there is none
    — builtin experiments need no project.
    """
    if explicit is not None:
        return load_project(explicit)
    if _override is not None:
        return _override
    return find_project(start)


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
