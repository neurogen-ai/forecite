"""Wheel inspection and building helpers shared by deploy and runtime.

Import-light: the standard library only at module scope. ``python -m build``
runs in a subprocess inside :func:`build_wheel`, so importing
``neurogen.image`` never imports the training stack or the Modal SDK.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tomllib
import zipfile
from dataclasses import dataclass
from email.parser import Parser
from pathlib import Path


@dataclass(frozen=True)
class WheelMetadata:
    """The parts of a wheel's core metadata the deploy needs."""

    name: str
    version: str
    packages: tuple[str, ...]
    filename: str

    @property
    def top_level(self) -> tuple[str, ...]:
        """Alias for the wheel's top-level packages."""
        return self.packages

    @property
    def distribution(self) -> str:
        """Alias for the core-metadata distribution name."""
        return self.name


def _metadata_names(archive: zipfile.ZipFile) -> list[str]:
    return [
        name
        for name in archive.namelist()
        if name.endswith(".dist-info/METADATA")
    ]


def _infer_packages(names: list[str], dist_info: str) -> tuple[str, ...]:
    """Infer top-level packages from wheel entry paths.

    ``top_level.txt`` is authoritative when present; otherwise RECORD (or, for
    a minimal wheel without RECORD, every archive member) supplies the first
    path segment. Metadata and ``.data`` directories are build bookkeeping, not
    importable packages.
    """
    prefix = f"{dist_info}/"
    packages: set[str] = set()
    for name in names:
        if name.startswith(prefix):
            continue
        if ".dist-info/" in name or ".data/" in name:
            continue
        first = name.split("/", 1)[0]
        if not first or first in ("data",):
            continue
        packages.add(first.removesuffix(".py"))
    return tuple(sorted(packages))


def read_wheel_metadata(wheel: Path) -> WheelMetadata:
    """Read a wheel's core metadata, top-level packages, and filename.

    A wheel must carry exactly one ``*.dist-info/METADATA``. Malformed archives
    fail with :class:`ValueError` naming the wheel rather than leaking a
    ``BadZipFile`` or ``KeyError`` to the CLI.
    """
    wheel = Path(wheel)
    try:
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
            metadata_names = _metadata_names(archive)
            if len(metadata_names) != 1:
                raise ValueError(
                    f"{wheel} is not a well-formed wheel: expected one "
                    f"*.dist-info/METADATA, found {len(metadata_names)}"
                )
            metadata_name = metadata_names[0]
            dist_info = metadata_name.rsplit("/", 1)[0]
            text = archive.read(metadata_name).decode("utf-8")
            metadata = Parser().parsestr(text)
            name = metadata.get("Name")
            version = metadata.get("Version")
            if not name or not version:
                raise ValueError(
                    f"{wheel} is not a well-formed wheel: core metadata is "
                    "missing Name or Version"
                )
            top_level = f"{dist_info}/top_level.txt"
            if top_level in names:
                declared = archive.read(top_level).decode("utf-8").split()
                packages = tuple(
                    sorted({line.strip() for line in declared if line.strip()})
                )
            else:
                record = f"{dist_info}/RECORD"
                if record in names:
                    entries = [
                        line.split(",", 1)[0]
                        for line in archive.read(record).decode("utf-8").splitlines()
                        if line.strip()
                    ]
                else:
                    entries = names
                packages = _infer_packages(entries, dist_info)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{wheel} is not a well-formed wheel: {exc}") from exc

    return WheelMetadata(
        name=name,
        version=version,
        packages=packages,
        filename=wheel.name,
    )


def wheel_version(wheel: Path) -> str:
    """Return the version recorded in a wheel's core metadata."""
    return read_wheel_metadata(wheel).version


def wheel_sha256(wheel: Path) -> str:
    """Return the SHA-256 digest of a wheel file."""
    digest = hashlib.sha256()
    with Path(wheel).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wheel_contains_package(wheel: Path, package: str) -> bool:
    """Return whether ``wheel`` ships the importable ``package``."""
    wanted = package.replace("-", "_")
    try:
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{wheel} is not a well-formed wheel: {exc}") from exc
    for name in names:
        if name == f"{wanted}/__init__.py" or name.startswith(f"{wanted}/"):
            return True
        if name == f"{wanted}.py":
            return True
    return False


def _project_name(pyproject: Path) -> str:
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return ""
    project = data.get("project")
    if not isinstance(project, dict):
        return ""
    name = project.get("name")
    return name if isinstance(name, str) else ""


def distribution_source_root(distribution: str = "neurogen") -> Path | None:
    """Return the source checkout of an installed distribution, or ``None``.

    Derived from the installed package's location, never the working
    directory, so the command works from anywhere. A pip-installed
    distribution with no adjacent ``pyproject.toml`` returns ``None``.
    """
    import neurogen

    package_dir = Path(neurogen.__file__).resolve().parent
    for candidate in (package_dir.parent, package_dir.parent.parent):
        pyproject = candidate / "pyproject.toml"
        if pyproject.is_file() and _project_name(pyproject) == distribution:
            return candidate
    return None


def _wheel_mtime(wheel: Path) -> float:
    try:
        return wheel.stat().st_mtime_ns
    except OSError:
        return 0


def build_wheel(source_root: Path, out_dir: Path) -> Path:
    """Build ``source_root``'s wheel into ``out_dir`` and return it.

    ``out_dir`` may already hold unrelated wheels: the returned wheel is the
    one this invocation produced. The build frontend is the external
    ``build`` package, so a missing frontend reports the install hint.
    """
    source_root = Path(source_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    before = {
        path.name: (_wheel_mtime(path), path.stat().st_size)
        for path in out_dir.glob("*.whl")
        if path.is_file()
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--outdir",
            str(out_dir),
        ],
        cwd=source_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        message = (
            f"Could not build a wheel from {source_root}. Install the build "
            "frontend (`pip install build`, or `uv sync --group release`)."
        )
        raise ValueError(f"{message}\n{detail}" if detail else message)

    wheels = [path for path in out_dir.glob("*.whl") if path.is_file()]
    produced = [
        path
        for path in wheels
        if before.get(path.name) != (_wheel_mtime(path), path.stat().st_size)
    ]
    if len(produced) == 1:
        return produced[0]
    if not produced:
        if len(wheels) == 1:
            return wheels[0]
        raise ValueError(
            f"expected one wheel in {out_dir} after building {source_root}, "
            f"found {len(wheels)}"
        )
    produced.sort(key=_wheel_mtime, reverse=True)
    if _wheel_mtime(produced[0]) > _wheel_mtime(produced[1]):
        return produced[0]
    raise ValueError(
        f"ambiguous build output in {out_dir}: {[p.name for p in produced]}; "
        "build into an empty directory"
    )


__all__ = [
    "WheelMetadata",
    "build_wheel",
    "distribution_source_root",
    "read_wheel_metadata",
    "wheel_contains_package",
    "wheel_sha256",
    "wheel_version",
]
