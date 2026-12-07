"""Shared Typer flags for selecting a source in data-pipeline apps."""

from __future__ import annotations

from pathlib import Path

import typer


def source_backend_arg(default: str | None = None):
    return typer.Option(
        default,
        "--source-backend",
        help="Data source backend (defaults to [source].default)",
    )


def source_opt_arg():
    return typer.Option(
        [],
        "--source-opt",
        help="Backend-specific option as backend.key=value (can be repeated)",
    )


def source_base_dir_arg():
    return typer.Option(
        None,
        "--source-base-dir",
        help="Shortcut for --source-backend local --source-opt local.base_dir=...",
    )


def source_volume_arg():
    return typer.Option(
        None,
        "--source-volume",
        help="Shortcut for --source-backend modal --source-opt modal.volume=...",
    )
