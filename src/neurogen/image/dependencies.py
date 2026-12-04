"""Local project-dependency discovery for the project-wheel deploy.

Only the base ``[project].dependencies`` list is in scope. A dependency is
local when it is a PEP 508 direct reference (``name @ file:///path`` or a
path reference) or has a ``[tool.uv.sources]`` ``path`` entry. Local
dependencies are built into wheels recursively; editable and git dependencies
are rejected by name.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

from neurogen.image.manifest import ProjectManifest, read_project_manifest
from neurogen.project import Project

_DIRECT_REFERENCE = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)"
    r"(?:\[[^\]]*\])?\s*@\s*(?P<reference>.+?)\s*$"
)
_REQUIREMENT_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_EXCLUDED = {"neurogen", "torch"}


@dataclass(frozen=True)
class LocalDependency:
    """A local project dependency and its built wheel once staged."""

    name: str
    root: Path
    wheel: Path | None = None


@dataclass(frozen=True)
class _LocalSpec:
    name: str
    root: Path


def normalize_distribution(name: str) -> str:
    """Return a PEP 503-normalised distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_name(requirement: str) -> str:
    """Return the distribution name from a requirement string."""
    match = _REQUIREMENT_NAME.match(requirement)
    return match.group(1) if match else ""


def _as_root(project_or_root: Project | str | Path) -> Path:
    if isinstance(project_or_root, Project):
        return project_or_root.root
    return Path(project_or_root).expanduser().resolve()


def _toml(root: Path) -> dict:
    pyproject = root / "pyproject.toml"
    try:
        return tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Cannot read local dependency manifest {pyproject}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Cannot parse {pyproject}: {exc}") from exc


def _direct_reference(requirement: str, base: Path) -> _LocalSpec | None:
    match = _DIRECT_REFERENCE.match(requirement)
    if match is None:
        return None
    name = match.group("name")
    reference = match.group("reference").split(";", 1)[0].strip()
    if reference.startswith(("git+", "git:")):
        raise ValueError(
            f"Local dependency {name!r} is a git dependency ({reference}); "
            "git dependencies are not supported in 0.10.0. Use a local path."
        )
    if reference.startswith("file:"):
        parsed = urlparse(reference)
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            raise ValueError(
                f"Local dependency {name!r} names unsupported file URL "
                f"{reference!r}"
            )
        path = Path(unquote(parsed.path))
    elif "://" in reference:
        raise ValueError(
            f"Local dependency {name!r} uses unsupported direct reference "
            f"{reference!r}; only local file/path references are supported"
        )
    else:
        path = Path(reference)
    if not path.is_absolute():
        path = base / path
    return _LocalSpec(name=name, root=path.expanduser().resolve())


def _tool_source_specs(root: Path, dependencies: tuple[str, ...]) -> list[_LocalSpec]:
    data = _toml(root)
    tool = data.get("tool")
    tool = tool if isinstance(tool, dict) else {}
    uv = tool.get("uv")
    uv = uv if isinstance(uv, dict) else {}
    sources = uv.get("sources")
    if not isinstance(sources, dict):
        return []
    declared = {normalize_distribution(requirement_name(req)) for req in dependencies}
    specs: list[_LocalSpec] = []
    for name, raw in sources.items():
        entries = raw if isinstance(raw, list) else [raw]
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if entry.get("editable"):
                raise ValueError(
                    f"Local dependency {name!r} is editable; editable "
                    "dependencies are not supported in 0.10.0."
                )
            if "git" in entry:
                raise ValueError(
                    f"Local dependency {name!r} is a git dependency; git "
                    "dependencies are not supported in 0.10.0."
                )
            path = entry.get("path")
            if not isinstance(path, str) or not path:
                continue
            # A source entry for a dependency that is not declared is not
            # installed; ignore it rather than inventing a requirement.
            if declared and normalize_distribution(name) not in declared:
                continue
            candidate = Path(path).expanduser()
            if not candidate.is_absolute():
                candidate = root / candidate
            specs.append(_LocalSpec(name=name, root=candidate.resolve()))
    return specs


def _local_specs(root: Path, manifest: ProjectManifest) -> list[_LocalSpec]:
    specs: list[_LocalSpec] = []
    for requirement in manifest.dependencies:
        spec = _direct_reference(requirement, root)
        if spec is not None:
            specs.append(spec)
    specs.extend(_tool_source_specs(root, manifest.dependencies))
    return specs


def _manifest_for(spec: _LocalSpec) -> ProjectManifest:
    if not spec.root.is_dir():
        raise ValueError(
            f"Local dependency {spec.name!r} points at {spec.root}, which is "
            "not a directory"
        )
    return read_project_manifest(spec.root)


def discover_dependency_closure(
    project_or_root: Project | str | Path,
) -> tuple[list[LocalDependency], tuple[str, ...]]:
    """Discover local dependencies recursively and collect external deps.

    Returns ``(local_dependencies, external_requirements)``. Local wheels are
    ordered dependencies-first so nested local projects install before their
    dependants. External requirements de-duplicate first-seen order.
    """
    root = _as_root(project_or_root)
    manifest = read_project_manifest(root)
    origin_specs = _local_specs(root, manifest)

    names_by_root: dict[str, Path] = {}
    roots_by_name: dict[str, Path] = {}
    ordered: list[LocalDependency] = []
    all_manifests: list[ProjectManifest] = [manifest]

    def visit(spec: _LocalSpec, stack: tuple[Path, ...]) -> None:
        local_root = spec.root.resolve()
        if local_root in stack:
            chain = " -> ".join(str(path) for path in (*stack, local_root))
            raise ValueError(f"Local dependency cycle detected: {chain}")
        child = _manifest_for(spec)
        key = normalize_distribution(child.name or spec.name)
        declared_key = normalize_distribution(spec.name)
        existing = roots_by_name.get(key) or roots_by_name.get(declared_key)
        if existing is not None:
            if existing != local_root:
                raise ValueError(
                    f"Duplicate local dependency distribution name "
                    f"{child.name or spec.name!r} from {existing} and "
                    f"{local_root}"
                )
            return
        roots_by_name[key] = local_root
        roots_by_name[declared_key] = local_root
        names_by_root[str(local_root)] = local_root
        all_manifests.append(child)
        for nested in _local_specs(local_root, child):
            visit(nested, (*stack, local_root))
        ordered.append(
            LocalDependency(name=child.name or spec.name, root=local_root)
        )

    for spec in origin_specs:
        visit(spec, (root.resolve(),))

    local_names = set(roots_by_name)
    external: list[str] = []
    seen: set[str] = set()
    for child in all_manifests:
        for requirement in child.dependencies:
            name = normalize_distribution(requirement_name(requirement))
            if not name or name in local_names or name in _EXCLUDED:
                continue
            if name in seen:
                continue
            seen.add(name)
            external.append(requirement)
    return ordered, tuple(external)


def discover_local_dependencies(
    project_or_root: Project | str | Path,
) -> list[LocalDependency]:
    """Return the recursive local dependency list for a project."""
    return discover_dependency_closure(project_or_root)[0]


def build_project_wheels(project: Project | str | Path, *, out_dir: Path | None = None):
    """Build the project and its local dependencies into ``dist/``.

    Thin wrapper kept on this module for the dependency-discovery API; the
    implementation lives in :mod:`neurogen.image.build`.
    """
    from neurogen.image.build import build_project_wheels as _build

    return _build(project, out_dir=out_dir)


__all__ = [
    "LocalDependency",
    "build_project_wheels",
    "discover_dependency_closure",
    "discover_local_dependencies",
    "normalize_distribution",
    "requirement_name",
]
