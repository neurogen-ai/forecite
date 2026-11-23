"""Shared IPC disk cache for columnar datasets.

Follows the historical PolarsDataset pattern: one Arrow IPC file per column
group, written with ``LazyFrame.sink_ipc`` (streaming, so an out-of-memory
frame never has to be materialised) and read back one file at a time with
``pl.read_ipc(..., memory_map=True)``.

Cache layout::

    <cache_root>/hot/<name>/<column>.ipc
    <cache_root>/hot/<name>/manifest.json

``cache_root()`` is ``$FORECITE_CACHE_DIR`` when set, else ``./.temp`` (the
historical location). ``manifest.json`` records the inputs that shape the
cached frame (time window, filter, column lists, subsample, source file
stamps) so a stale cache is detected and rebuilt rather than silently served.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl

DEFAULT_CACHE_ROOT = Path("./.temp")
CACHE_SUBDIR = "hot"
MANIFEST_NAME = "manifest.json"


def cache_root() -> Path:
    """Root directory holding all hot IPC caches."""
    return Path(os.environ.get("FORECITE_CACHE_DIR") or DEFAULT_CACHE_ROOT)


def hot_path(name: str) -> Path:
    """Cache directory for a single dataset ``name``."""
    return cache_root() / CACHE_SUBDIR / name


def source_stamp(files: Sequence[Path]) -> list[list[Any]]:
    """Ordered ``(path, size, mtime_ns)`` stamp for a set of source files.

    Used in the manifest so re-preprocessing the source under the same dataset
    name invalidates the cache.
    """
    stamp: list[list[Any]] = []
    for file in sorted(files):
        try:
            stat = file.stat()
            stamp.append([str(file), stat.st_size, stat.st_mtime_ns])
        except OSError:
            stamp.append([str(file), None, None])
    return stamp


def _dump(manifest: Mapping[str, Any]) -> str:
    return json.dumps(manifest, default=str, sort_keys=True)


def _manifest_matches(path: Path, manifest: Mapping[str, Any]) -> bool:
    manifest_path = path / MANIFEST_NAME
    if not manifest_path.exists():
        return False
    try:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return existing == json.loads(_dump(manifest))


def _build(
    path: Path,
    parts: Mapping[str, pl.LazyFrame],
    manifest: Mapping[str, Any],
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for stem, lf in parts.items():
        lf.sink_ipc(path / f"{stem}.ipc")
    (path / MANIFEST_NAME).write_text(_dump(manifest), encoding="utf-8")


def load_or_build(
    *,
    name: str,
    columns: Sequence[str],
    build: Callable[[], Mapping[str, pl.LazyFrame]],
    manifest: Mapping[str, Any],
    auto_remove: bool,
) -> dict[str, pl.DataFrame]:
    """Return a memory-mapped DataFrame per requested column group.

    Reuses ``<cache_root>/hot/<name>`` when every expected ``<column>.ipc``
    file and a matching ``manifest.json`` exist and ``auto_remove`` is False.
    Otherwise (re)builds every part with ``sink_ipc``. ``build`` is only
    invoked when a rebuild is required, so no source work is done on a hit.
    """
    path = hot_path(name)
    if path.exists() and auto_remove:
        shutil.rmtree(path)
    complete = path.exists() and all(
        (path / f"{column}.ipc").exists() for column in columns
    )
    if complete and not _manifest_matches(path, manifest):
        complete = False
    if not complete:
        if path.exists():
            shutil.rmtree(path)
        parts = build()
        missing = set(columns) - set(parts)
        if missing:
            raise ValueError(
                f"{name}: ipc cache build missing column(s) {sorted(missing)}"
            )
        _build(path, parts, manifest)
    return {
        column: pl.read_ipc(path / f"{column}.ipc", memory_map=True)
        for column in columns
    }
