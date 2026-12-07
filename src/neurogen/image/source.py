"""Stage a writable, deterministic snapshot of a project for an image context.

``neurogen image export`` copies a project snapshot into the exported image
so the container runs the same project files the host runs, without an
editable install or a project wheel. The snapshot is a plain directory tree:
directories normalised to ``0755``, files to ``0644`` or ``0755`` when they
carry an executable bit, every mtime pinned, and the payload exclusion of
build output, caches, logs, and secrets applied while copying.

The digest covers the sorted relative POSIX path, the normalised mode, and
the file bytes with NUL delimiters, so two snapshots of the same inputs into
different destinations produce the same digest. Directories are not hashed;
empty directories are still copied, so they do not affect the digest.

Import-light: the standard library only at module scope, so
:mod:`neurogen.image.plan` can import :class:`ProjectSnapshot` without
pulling the training stack or a provider SDK.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neurogen.project import Project

#: Patterns excluded at any depth unless the caller passes more.
DEFAULT_EXCLUDES: tuple[str, ...] = (
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "build",
    "dist",
    "*.egg-info",
    "logs",
    "mlruns",
    "mlartifacts",
    ".temp",
    ".cache",
    "_neurogen_app.py",
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.db",
    "*.sqlite",
    "*.sqlite3",
)

#: Timestamp written to every staged file and directory (1980-01-01 UTC).
_FIXED_MTIME = 315532800
_DIR_MODE = 0o755
_FILE_MODE = 0o644
_EXECUTABLE_MODE = 0o755


@dataclass(frozen=True)
class ProjectSnapshot:
    """A staged project tree and the digest that identifies it.

    ``root`` is the staged snapshot root, ``digest`` its content digest,
    ``files`` the number of copied files, ``bytes`` their total size, and
    ``excluded`` the sorted exclusion patterns that were applied.
    """

    root: Path
    digest: str
    files: int
    bytes: int
    excluded: tuple[str, ...]


def _resolve_project(project: Project | str | Path) -> Path:
    """Return the root directory of ``project`` (Project, root, or marker)."""
    from neurogen.project import Project, load_project

    if isinstance(project, Project):
        return project.root
    return load_project(project).root


def _combined_excludes(excludes: tuple[str, ...]) -> tuple[str, ...]:
    """Return the sorted unique default plus user exclusion patterns."""
    return tuple(sorted(set(DEFAULT_EXCLUDES) | set(excludes)))


def _matches(relative: str, name: str, patterns: tuple[str, ...]) -> bool:
    """Return whether ``relative`` or its component ``name`` is excluded."""
    return any(
        fnmatch.fnmatchcase(relative, pattern)
        or fnmatch.fnmatchcase(name, pattern)
        for pattern in patterns
    )


def _inside(path: Path, root: Path) -> bool:
    """Return whether ``path`` is ``root`` or below it."""
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _check_roots(root: Path, exclude_roots: tuple[Path, ...]) -> tuple[Path, ...]:
    """Resolve ``exclude_roots`` and reject the project root itself."""
    resolved = tuple(Path(entry).expanduser().resolve() for entry in exclude_roots)
    for entry in resolved:
        if entry == root:
            raise ValueError(
                f"exclude root {entry} is the project root; exclude patterns "
                "select individual paths instead"
            )
    return resolved


def _prepare_destination(root: Path, destination: Path) -> Path:
    """Create an empty ``destination`` that does not overlap the project tree."""
    destination = Path(destination).expanduser().resolve()
    if _inside(destination, root) or destination in root.parents:
        raise ValueError(
            f"snapshot destination {destination} overlaps the project root "
            f"{root}; stage the snapshot outside the project tree"
        )
    if destination.exists():
        if not destination.is_dir():
            raise ValueError(f"snapshot destination {destination} is not a directory")
        if any(destination.iterdir()):
            raise ValueError(
                f"snapshot destination {destination} is not empty; pass a fresh "
                "directory"
            )
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def _file_mode(mode: int) -> int:
    """Return the normalised mode: ``0755`` when any executable bit is set."""
    return _EXECUTABLE_MODE if mode & 0o111 else _FILE_MODE


def _reject_special(path: Path, mode: int) -> None:
    """Raise for a non-regular, non-directory file system entry."""
    if stat.S_ISFIFO(mode):
        kind = "FIFO"
    elif stat.S_ISSOCK(mode):
        kind = "socket"
    elif stat.S_ISCHR(mode):
        kind = "character device"
    elif stat.S_ISBLK(mode):
        kind = "block device"
    else:
        kind = "special file"
    raise ValueError(
        f"project snapshot only copies regular files and directories; {path} "
        f"is a {kind}"
    )


class _Stager:
    """Copy one project tree and collect the files the digest covers."""

    def __init__(
        self,
        root: Path,
        destination: Path,
        patterns: tuple[str, ...],
        exclude_roots: tuple[Path, ...],
    ) -> None:
        self.root = root
        self.destination = destination
        self.patterns = patterns
        self.exclude_roots = exclude_roots
        self.files: list[tuple[str, int, bytes]] = []

    def _excluded(self, path: Path, relative: str, name: str) -> bool:
        if _matches(relative, name, self.patterns):
            return True
        resolved = path.resolve()
        return any(_inside(resolved, entry) for entry in self.exclude_roots)

    def _copy_file(self, source: Path, relative: str, mode: int) -> None:
        data = source.read_bytes()
        target = self.destination / relative
        target.write_bytes(data)
        target.chmod(mode)
        os.utime(target, (_FIXED_MTIME, _FIXED_MTIME))
        self.files.append((relative, mode, data))

    def _copy_symlink(
        self, source: Path, relative: str, ancestors: frozenset[Path]
    ) -> None:
        """Copy a symlink's in-project target content to the symlink path."""
        target = source.resolve()
        if not _inside(target, self.root):
            raise ValueError(
                f"project snapshot symlink {source} resolves outside the "
                f"project root {self.root}; remove it or copy the target in"
            )
        try:
            target_mode = target.lstat().st_mode
        except FileNotFoundError as exc:
            raise ValueError(
                f"project snapshot symlink {source} is broken; it does not "
                "resolve to an existing file or directory"
            ) from exc
        if stat.S_ISREG(target_mode):
            self._copy_file(target, relative, _file_mode(target_mode))
        elif stat.S_ISDIR(target_mode):
            self._copy_directory(target, relative, ancestors)
        else:
            _reject_special(source, target_mode)

    def _copy_directory(
        self, source: Path, relative: str, ancestors: frozenset[Path]
    ) -> None:
        resolved = source.resolve()
        if resolved in ancestors:
            raise ValueError(
                f"project snapshot symlink cycle at {source}; it resolves to an "
                "ancestor directory"
            )
        ancestors = ancestors | {resolved}
        target = self.destination / relative if relative else self.destination
        target.mkdir(parents=True, exist_ok=True)
        with os.scandir(source) as entries:
            for entry in sorted(entries, key=lambda item: item.name):
                name = entry.name
                child = f"{relative}/{name}" if relative else name
                if self._excluded(Path(entry.path), child, name):
                    continue
                info = entry.stat(follow_symlinks=False)
                if entry.is_symlink():
                    self._copy_symlink(Path(entry.path), child, ancestors)
                elif stat.S_ISDIR(info.st_mode):
                    self._copy_directory(Path(entry.path), child, ancestors)
                elif stat.S_ISREG(info.st_mode):
                    self._copy_file(
                        Path(entry.path), child, _file_mode(info.st_mode)
                    )
                else:
                    _reject_special(Path(entry.path), info.st_mode)
        target.chmod(_DIR_MODE)
        os.utime(target, (_FIXED_MTIME, _FIXED_MTIME))

    def digest(self) -> str:
        hasher = hashlib.sha256()
        for relative, mode, data in sorted(self.files):
            hasher.update(relative.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(f"{mode:04o}".encode("ascii"))
            hasher.update(b"\0")
            hasher.update(str(len(data)).encode("ascii"))
            hasher.update(b"\0")
            hasher.update(data)
            hasher.update(b"\0")
        return hasher.hexdigest()


def snapshot_project(
    project: Project | str | Path,
    destination: Path,
    *,
    excludes: tuple[str, ...] = (),
    exclude_roots: tuple[Path, ...] = (),
) -> ProjectSnapshot:
    """Copy ``project`` into ``destination`` and return its snapshot.

    ``project`` is a :class:`neurogen.project.Project`, a project root
    directory, or a marker file. The tree is copied with the default and user
    exclusion patterns applied at any depth, plus every path inside
    ``exclude_roots``; an ``exclude_root`` equal to the project root is
    rejected. Excluded directories are not descended into, symlinks that stay
    inside the project are copied as their target content, and symlinks that
    escape it are rejected. Empty directories are copied even though only
    files enter the digest.
    """
    root = Path(_resolve_project(project)).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"project root {root} is not a directory")
    destination = _prepare_destination(root, Path(destination))
    patterns = _combined_excludes(tuple(excludes))
    roots = _check_roots(root, exclude_roots)

    stager = _Stager(root, destination, patterns, roots)
    stager._copy_directory(root, "", frozenset())
    return ProjectSnapshot(
        root=destination,
        digest=stager.digest(),
        files=len(stager.files),
        bytes=sum(len(data) for _, _, data in stager.files),
        excluded=patterns,
    )


__all__ = [
    "DEFAULT_EXCLUDES",
    "ProjectSnapshot",
    "snapshot_project",
]
