"""Build and stage the project wheel and its local dependency wheels."""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from neurogen.image.dependencies import (
    discover_dependency_closure,
    normalize_distribution,
)
from neurogen.image.manifest import ProjectManifest, read_project_manifest
from neurogen.image.wheels import (
    build_wheel,
    read_wheel_metadata,
    wheel_contains_package,
)
from neurogen.project import Project


@dataclass(frozen=True)
class ProjectWheels:
    """The canonical wheels and external requirements for one deployment."""

    project: Path
    local: tuple[Path, ...] = ()
    external: tuple[str, ...] = ()

    @property
    def project_wheel(self) -> Path:
        return self.project

    @property
    def dependency_wheels(self) -> tuple[Path, ...]:
        return self.local

    @property
    def local_wheels(self) -> tuple[Path, ...]:
        return self.local

    @property
    def external_dependencies(self) -> tuple[str, ...]:
        return self.external

    @property
    def external_deps(self) -> tuple[str, ...]:
        return self.external


def _project(project: Project | str | Path) -> Project:
    if isinstance(project, Project):
        return project
    return Project(
        root=Path(project).expanduser().resolve(),
        package="",
        experiments="",
        marker=Path(project).expanduser().resolve() / "neurogen.toml",
    )


def _out_dir(project: Project, out_dir: Path | None) -> Path:
    return Path(out_dir) if out_dir is not None else project.root / "dist"


def _validate_project_wheel(
    wheel: Path, manifest: ProjectManifest, package: str
) -> None:
    metadata = read_wheel_metadata(wheel)
    if normalize_distribution(metadata.name) != normalize_distribution(manifest.name):
        raise ValueError(
            f"Wheel {wheel} provides distribution {metadata.name!r}, not the "
            f"project distribution {manifest.name!r}"
        )
    if metadata.version != manifest.version:
        raise ValueError(
            f"Wheel {wheel} is version {metadata.version!r} but the project "
            f"pyproject.toml declares {manifest.version!r}"
        )
    if package and not wheel_contains_package(wheel, package):
        raise ValueError(
            f"Wheel {wheel} does not contain the package {package!r} named in "
            "the project marker"
        )


def clean_project_wheels(
    project: Project | str | Path, *, out_dir: Path | None = None
) -> None:
    """Remove existing wheels for the project distribution only.

    Unrelated wheels in ``dist/`` are left alone. Malformed wheels are ignored
    rather than deleting code we cannot identify.
    """
    resolved = _project(project)
    manifest = read_project_manifest(resolved)
    directory = _out_dir(resolved, out_dir)
    if not directory.is_dir():
        return
    wanted = normalize_distribution(manifest.name)
    for wheel in directory.glob("*.whl"):
        try:
            metadata = read_wheel_metadata(wheel)
        except ValueError:
            continue
        if normalize_distribution(metadata.name) == wanted:
            wheel.unlink()


def _move_into(target: Path, wheel: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if wheel.resolve() == target.resolve():
        return target
    try:
        wheel.replace(target)
    except OSError:
        shutil.copy2(wheel, target)
    return target


def build_local_dependency_wheels(
    project: Project | str | Path, *, out_dir: Path | None = None
) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    """Build only the project's local dependency wheels into ``dist/``.

    ``--project-wheel`` supplies an already-built project wheel, but its local
    dependencies still need wheels for the image. This shares the same
    recursion, cleanup, and canonical path rules as the combined builder.
    """
    resolved = _project(project)
    read_project_manifest(resolved)  # validate the root manifest first
    directory = _out_dir(resolved, out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    local_deps, external = discover_dependency_closure(resolved)
    local_wheels: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="neurogen-local-wheels-") as tmp:
        tmp_dir = Path(tmp)
        for index, dependency in enumerate(local_deps):
            dep_build = tmp_dir / f"local-{index}"
            dep_build.mkdir()
            dep_wheel = build_wheel(dependency.root, dep_build)
            metadata = read_wheel_metadata(dep_wheel)
            wanted = normalize_distribution(metadata.name)
            for existing in directory.glob("*.whl"):
                try:
                    existing_meta = read_wheel_metadata(existing)
                except ValueError:
                    continue
                if normalize_distribution(existing_meta.name) == wanted:
                    existing.unlink()
            local_wheels.append(_move_into(directory / dep_wheel.name, dep_wheel))
    return tuple(local_wheels), external


def build_project_wheels(
    project: Project | str | Path, *, out_dir: Path | None = None
) -> ProjectWheels:
    """Build the project wheel and every local dependency wheel.

    The project and local dependencies are built in temporary directories and
    moved into the canonical ``<project>/dist`` only after validation, so a
    failed build never leaves a half-written wheel in the deploy input.
    """
    resolved = _project(project)
    manifest = read_project_manifest(resolved)
    directory = _out_dir(resolved, out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    local_deps, external = discover_dependency_closure(resolved)

    with tempfile.TemporaryDirectory(prefix="neurogen-project-wheel-") as tmp:
        tmp_dir = Path(tmp)
        project_build = tmp_dir / "project"
        project_build.mkdir()
        built = build_wheel(resolved.root, project_build)
        _validate_project_wheel(built, manifest, resolved.package)
        clean_project_wheels(resolved, out_dir=directory)
        project_wheel = _move_into(directory / built.name, built)

        local_wheels: list[Path] = []
        for index, dependency in enumerate(local_deps):
            dep_build = tmp_dir / f"local-{index}"
            dep_build.mkdir()
            dep_wheel = build_wheel(dependency.root, dep_build)
            metadata = read_wheel_metadata(dep_wheel)
            # Replace only this local distribution's previous wheel.
            wanted = normalize_distribution(metadata.name)
            for existing in directory.glob("*.whl"):
                try:
                    existing_meta = read_wheel_metadata(existing)
                except ValueError:
                    continue
                if normalize_distribution(existing_meta.name) == wanted:
                    existing.unlink()
            local_wheels.append(_move_into(directory / dep_wheel.name, dep_wheel))

    return ProjectWheels(
        project=project_wheel,
        local=tuple(local_wheels),
        external=external,
    )


def stage_project_wheel(
    project: Project | str | Path,
    wheel: Path,
    *,
    out_dir: Path | None = None,
) -> Path:
    """Copy an explicit ``--project-wheel`` into the canonical ``dist/``."""
    resolved = _project(project)
    manifest = read_project_manifest(resolved)
    source = Path(wheel).expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"Project wheel not found: {source}")
    _validate_project_wheel(source, manifest, resolved.package)
    directory = _out_dir(resolved, out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    canonical = (directory / source.name).resolve()
    wanted = normalize_distribution(manifest.name)
    for existing in directory.glob("*.whl"):
        if existing.resolve() == canonical:
            continue
        try:
            metadata = read_wheel_metadata(existing)
        except ValueError:
            continue
        if normalize_distribution(metadata.name) == wanted:
            existing.unlink()
    if source != canonical:
        shutil.copy2(source, canonical)
    return canonical


def find_project_wheel(
    project: Project | str | Path, *, out_dir: Path | None = None
) -> Path | None:
    """Return the newest canonical wheel for the project distribution."""
    resolved = _project(project)
    manifest = read_project_manifest(resolved)
    directory = _out_dir(resolved, out_dir)
    if not directory.is_dir():
        return None
    wanted = normalize_distribution(manifest.name)
    matches: list[Path] = []
    for wheel in directory.glob("*.whl"):
        try:
            metadata = read_wheel_metadata(wheel)
        except ValueError:
            continue
        if normalize_distribution(metadata.name) == wanted:
            matches.append(wheel)
    if not matches:
        return None
    return max(matches, key=lambda path: path.stat().st_mtime_ns)


__all__ = [
    "ProjectWheels",
    "build_local_dependency_wheels",
    "build_project_wheels",
    "clean_project_wheels",
    "find_project_wheel",
    "stage_project_wheel",
]
