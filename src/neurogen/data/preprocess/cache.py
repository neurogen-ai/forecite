"""Temporary on-disk cache for staged preprocessing runs.

The pipeline may materialise a partitioned parquet directory between the
dataset-scope and partition-scope ops so each partition pass scans its own
compact file instead of re-evaluating the whole dataset pipeline. Cache
directories live under ``<FORECITE_CACHE_DIR or ./.temp>/preprocess/<uuid>``
and are normal temporary run state, not a durable dataset cache.
"""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

__all__ = [
    "DEFAULT_CACHE_ROOT",
    "cache_partition_files",
    "create_run_cache_dir",
    "directory_size",
    "human_bytes",
    "parquet_row_count",
    "preprocess_cache_root",
    "remove_run_cache_dir",
]

#: Cache root used when ``FORECITE_CACHE_DIR`` is unset.
DEFAULT_CACHE_ROOT = "./.temp"


def preprocess_cache_root() -> Path:
    """Root directory holding preprocessing run caches."""
    return Path(os.environ.get("FORECITE_CACHE_DIR") or DEFAULT_CACHE_ROOT) / (
        "preprocess"
    )


def create_run_cache_dir() -> Path:
    """Create and return a unique cache directory for one pipeline run."""
    path = preprocess_cache_root() / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=False)
    return path


def human_bytes(size: int) -> str:
    """Compact human-readable size for log lines."""
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GiB"


def cache_partition_files(
    cache_dir: Path, key_col: str, partition: int
) -> list[Path]:
    """Return the parquet file(s) written for one cache partition."""
    partition_dir = cache_dir / f"{key_col}={partition}"
    return sorted(partition_dir.glob("*.parquet"))


def parquet_row_count(path: Path) -> int:
    """Row count of a parquet file without materialising its columns."""
    import polars as pl

    return int(
        pl.scan_parquet(path)
        .select(pl.len())
        .collect(engine="streaming")
        .item()
    )


def directory_size(path: Path) -> int:
    """Total size in bytes of all files below ``path``."""
    total = 0
    for file in path.rglob("*"):
        if not file.is_file():
            continue
        try:
            total += file.stat().st_size
        except OSError:
            continue
    return total


def remove_run_cache_dir(path: Path) -> int:
    """Delete ``path`` and return the number of bytes freed."""
    freed = directory_size(path)
    shutil.rmtree(path, ignore_errors=True)
    return freed
