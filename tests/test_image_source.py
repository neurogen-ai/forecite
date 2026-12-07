"""Tests for the project source snapshot (0.13.0)."""

from __future__ import annotations

import importlib
import os
import socket
import stat
import sys
from pathlib import Path

import pytest

from neurogen.image.source import (
    DEFAULT_EXCLUDES,
    ProjectSnapshot,
    snapshot_project,
)
from neurogen.project import Project, ensure_importable, resolve_project


def _write_project(root: Path, package: str = "demo") -> Project:
    root.mkdir(parents=True, exist_ok=True)
    (root / "neurogen.toml").write_text(
        f'[project]\npackage = "{package}"\n'
        f'experiments = "{package}.experiments"\n',
        encoding="utf-8",
    )
    (root / "pyproject.toml").write_text(
        "[build-system]\n"
        'requires = ["setuptools>=77"]\n'
        'build-backend = "setuptools.build_meta"\n'
        "\n[project]\n"
        'name = "demo"\n'
        'version = "0.1.0"\n',
        encoding="utf-8",
    )
    (root / "config.toml").write_text("[runtime]\n", encoding="utf-8")
    config = root / "config"
    config.mkdir()
    (config / "instance.toml").write_text("[train]\n", encoding="utf-8")
    package_dir = root / package
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    return Project(
        root=root,
        package=package,
        experiments=f"{package}.experiments",
        marker=root / "neurogen.toml",
    )


def _files(root: Path) -> list[str]:
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    )


# --- payload ---------------------------------------------------------------


def test_snapshot_copies_the_project_payload(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")

    snapshot = snapshot_project(project, tmp_path / "snapshot")

    assert isinstance(snapshot, ProjectSnapshot)
    assert snapshot.root == (tmp_path / "snapshot").resolve()
    assert _files(snapshot.root) == [
        "config.toml",
        "config/instance.toml",
        "demo/__init__.py",
        "neurogen.toml",
        "pyproject.toml",
    ]
    assert snapshot.files == 5
    assert snapshot.bytes == sum(
        path.stat().st_size
        for path in (tmp_path / "demo").rglob("*")
        if path.is_file()
    )
    assert len(snapshot.digest) == 64


def test_snapshot_accepts_a_project_root_and_a_marker(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")

    from_root = snapshot_project(project.root, tmp_path / "from-root")
    from_marker = snapshot_project(project.marker, tmp_path / "from-marker")

    assert from_root.digest == from_marker.digest
    assert from_root.files == from_marker.files


def test_snapshot_copies_empty_directories(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")
    (project.root / "empty").mkdir()

    snapshot = snapshot_project(project, tmp_path / "snapshot")

    assert (snapshot.root / "empty").is_dir()
    assert snapshot.files == 5


# --- exclusions ------------------------------------------------------------


def test_default_excludes_drop_caches_and_secrets(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")
    root = project.root
    (root / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (root / ".env.local").write_text("SECRET=2\n", encoding="utf-8")
    (root / "demo" / "__pycache__").mkdir()
    (root / "demo" / "__pycache__" / "module.pyc").write_bytes(b"")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (root / "logs").mkdir()
    (root / "logs" / "run.log").write_text("line\n", encoding="utf-8")
    (root / "nested" / "dist").mkdir(parents=True)
    (root / "nested" / "dist" / "wheel.whl").write_bytes(b"")
    (root / "key.pem").write_text("key\n", encoding="utf-8")

    snapshot = snapshot_project(project, tmp_path / "snapshot")

    assert _files(snapshot.root) == [
        "config.toml",
        "config/instance.toml",
        "demo/__init__.py",
        "neurogen.toml",
        "pyproject.toml",
    ]
    assert snapshot.excluded == tuple(sorted(DEFAULT_EXCLUDES))


def test_user_excludes_add_patterns(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")
    (project.root / "data").mkdir()
    (project.root / "data" / "big.csv").write_text("a\n", encoding="utf-8")
    (project.root / "notes.txt").write_text("notes\n", encoding="utf-8")

    snapshot = snapshot_project(
        project,
        tmp_path / "snapshot",
        excludes=("data", "*.txt", ".env.*"),
    )

    assert _files(snapshot.root) == [
        "config.toml",
        "config/instance.toml",
        "demo/__init__.py",
        "neurogen.toml",
        "pyproject.toml",
    ]
    assert "data" in snapshot.excluded
    assert "*.txt" in snapshot.excluded
    assert snapshot.excluded == tuple(sorted(snapshot.excluded))


# --- determinism, modes, and mtimes ---------------------------------------


def test_digest_matches_the_pinned_golden_value(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")
    script = project.root / "run.sh"
    script.write_bytes(b"#!/bin/sh\n")
    script.chmod(0o755)

    snapshot = snapshot_project(project, tmp_path / "snapshot")

    assert snapshot.digest == (
        "4e9326d5d303231a48a42def8ee5246614934f2af4690ab4d09e0da25ac2dd2f"
    )


def test_digest_is_deterministic_across_destinations(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")

    first = snapshot_project(project, tmp_path / "one")
    second = snapshot_project(project, tmp_path / "two")

    assert first.digest == second.digest
    assert first.files == second.files
    assert first.bytes == second.bytes


def test_large_file_digest_is_deterministic(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")
    payload = bytes(range(256)) * 32768  # 8 MiB, well past one hash chunk.
    (project.root / "demo" / "payload.bin").write_bytes(payload)

    first = snapshot_project(project, tmp_path / "one")
    second = snapshot_project(project, tmp_path / "two")

    source_bytes = sum(
        path.stat().st_size
        for path in project.root.rglob("*")
        if path.is_file()
    )
    assert first.digest == second.digest
    assert first.bytes == second.bytes == source_bytes
    assert first.files == second.files == 6
    assert (first.root / "demo" / "payload.bin").read_bytes() == payload


def test_digest_changes_with_content(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")
    before = snapshot_project(project, tmp_path / "before")
    (project.root / "demo" / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    after = snapshot_project(project, tmp_path / "after")

    assert before.digest != after.digest


def test_executable_bit_is_preserved_and_modes_normalised(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")
    script = project.root / "run.sh"
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    script.chmod(0o755)
    data = project.root / "data.txt"
    data.write_text("data\n", encoding="utf-8")
    data.chmod(0o600)

    snapshot = snapshot_project(project, tmp_path / "snapshot")

    assert stat.S_IMODE((snapshot.root / "run.sh").stat().st_mode) == 0o755
    assert stat.S_IMODE((snapshot.root / "data.txt").stat().st_mode) == 0o644
    assert stat.S_IMODE((snapshot.root / "demo").stat().st_mode) == 0o755
    assert all(
        (snapshot.root / name).stat().st_mtime == 315532800
        for name in ("run.sh", "data.txt", "demo", "config")
    )


# --- symlinks and special files -------------------------------------------


def test_symlink_inside_the_project_is_copied(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")
    (project.root / "linked.py").symlink_to(project.root / "demo" / "__init__.py")

    snapshot = snapshot_project(project, tmp_path / "snapshot")

    linked = snapshot.root / "linked.py"
    assert linked.is_file() and not linked.is_symlink()
    assert linked.read_bytes() == (project.root / "demo" / "__init__.py").read_bytes()


def test_symlink_outside_the_project_is_rejected(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")
    (project.root / "escape.txt").symlink_to(outside)

    with pytest.raises(ValueError, match="resolves outside the project root"):
        snapshot_project(project, tmp_path / "snapshot")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires os.mkfifo")
def test_fifo_is_rejected(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")
    os.mkfifo(project.root / "pipe")

    with pytest.raises(ValueError, match="is a FIFO"):
        snapshot_project(project, tmp_path / "snapshot")


def test_socket_is_rejected(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(project.root / "sock"))
        with pytest.raises(ValueError, match="is a socket"):
            snapshot_project(project, tmp_path / "snapshot")
    finally:
        server.close()


def test_destination_inside_the_project_is_rejected(tmp_path: Path) -> None:
    project = _write_project(tmp_path / "demo")

    with pytest.raises(ValueError, match="overlaps the project root"):
        snapshot_project(project, project.root / "snapshot")


# --- CLI discovery from the snapshot --------------------------------------


def test_snapshot_supports_cli_discovery_and_a_bare_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = "snapshot_demo"
    root = tmp_path / "project"
    root.mkdir()
    (root / "neurogen.toml").write_text(
        f'[project]\npackage = "{package}"\n'
        f'experiments = "{package}.experiments"\n',
        encoding="utf-8",
    )
    package_dir = root / package
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    experiments = package_dir / "experiments"
    experiments.mkdir()
    (experiments / "__init__.py").write_text("", encoding="utf-8")
    (experiments / "example.py").write_text(
        'experiment_name = "snapshot-example"\n', encoding="utf-8"
    )

    snapshot = snapshot_project(root, tmp_path / "snapshot")
    monkeypatch.chdir(snapshot.root)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in list(sys.modules):
        if name == package or name.startswith(f"{package}."):
            sys.modules.pop(name, None)
    try:
        project = resolve_project()
        assert project is not None
        assert project.root == snapshot.root
        assert project.package == package

        ensure_importable(project)
        imported = importlib.import_module(package)
        assert Path(imported.__file__).resolve() == (
            snapshot.root / package / "__init__.py"
        )

        from neurogen.config.loader import resolve_experiment

        ref = resolve_experiment("example", project=project)
        assert ref.module == f"{package}.experiments.example"
        assert ref.source == snapshot.root / package / "experiments" / "example.py"
    finally:
        for name in list(sys.modules):
            if name == package or name.startswith(f"{package}."):
                sys.modules.pop(name, None)
