"""Local staging manifest for remote dataset sources.

An S3 dataset location downloads every parquet object under its prefix into a
local staging directory and records the object identity in ``manifest.json``.
The manifest is the dataset cache's identity source: a re-download of unchanged
bytes keeps the same size and ETag, so the IPC cache hits instead of rebuilding.

The manifest is written atomically. A stage downloads to temporary files and
only renames them into place after every object has been validated, so a failed
stage leaves the previous complete files and manifest untouched.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

MANIFEST_NAME = "manifest.json"
REMOTE_SUBDIR = "remote"


@dataclass(frozen=True)
class StagedObject:
    """One object recorded in a staging manifest.

    ``complete`` is false for a manifest entry written by an interrupted or
    partial stage; such an entry is re-downloaded instead of trusted. The
    timestamps describe that object's own download.
    """

    bucket: str
    key: str
    size: int
    etag: str
    staged_path: Path
    last_modified: str | None = None
    complete: bool = True
    started_at: str | None = None
    completed_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket": self.bucket,
            "key": self.key,
            "size": self.size,
            "etag": self.etag,
            "last_modified": self.last_modified,
            "staged_path": str(self.staged_path),
            "complete": self.complete,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StagedObject":
        return cls(
            bucket=str(data["bucket"]),
            key=str(data["key"]),
            size=int(data["size"]),
            etag=str(data.get("etag") or ""),
            staged_path=Path(str(data["staged_path"])),
            last_modified=(
                None
                if data.get("last_modified") is None
                else str(data["last_modified"])
            ),
            complete=bool(data.get("complete", False)),
            started_at=(
                None if data.get("started_at") is None else str(data["started_at"])
            ),
            completed_at=(
                None
                if data.get("completed_at") is None
                else str(data["completed_at"])
            ),
        )


@dataclass(frozen=True)
class StagingManifest:
    """The staging state for one ``s3://bucket/prefix`` location."""

    bucket: str
    prefix: str
    started_at: str
    objects: tuple[StagedObject, ...] = field(default_factory=tuple)
    completed_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket": self.bucket,
            "prefix": self.prefix,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "objects": [entry.to_dict() for entry in self.objects],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StagingManifest":
        objects = data.get("objects") or []
        return cls(
            bucket=str(data["bucket"]),
            prefix=str(data.get("prefix") or ""),
            started_at=str(data.get("started_at") or ""),
            completed_at=(
                None
                if data.get("completed_at") is None
                else str(data["completed_at"])
            ),
            objects=tuple(
                StagedObject.from_dict(entry)
                for entry in objects
                if isinstance(entry, Mapping)
            ),
        )

    @classmethod
    def read(cls, path: Path) -> "StagingManifest | None":
        """Read a manifest, or ``None`` when it is missing or unreadable."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, Mapping):
            return None
        try:
            return cls.from_dict(data)
        except (KeyError, TypeError, ValueError):
            return None

    def write(self, path: Path) -> None:
        """Write the manifest atomically via a temporary file and rename."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent, prefix=f"{path.name}-", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.to_dict(), handle, indent=2, sort_keys=True)
                handle.write("\n")
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def identities(self) -> dict[Path, StagedObject]:
        """Complete manifest entries keyed by their staged local path."""
        return {
            entry.staged_path: entry
            for entry in self.objects
            if entry.complete
        }


def staging_root(
    *, bucket: str, prefix: str, staging_dir: str | Path | None = None
) -> Path:
    """Directory holding one remote location's staged files.

    ``staging_dir`` is the configured root (``[source.s3].staging_dir``); when
    omitted the project cache root's ``remote`` subtree is used, mirroring the
    ``hot`` subtree convention for dataset IPC caches.
    """
    if staging_dir is None:
        from neurogen.data.datasets.ipc_cache import cache_root

        base = cache_root() / REMOTE_SUBDIR
    else:
        base = Path(staging_dir)
    parts = [part for part in prefix.split("/") if part]
    return base.joinpath(bucket, *parts)


def parse_byte_size(value: int | str) -> int:
    """Parse ``"10 GiB"``-style disk budgets into bytes.

    Integers (and integer strings) are already bytes. The unit suffix is
    case-insensitive and may be separated by whitespace; binary units are used
    because the value budgets local disk.
    """
    if isinstance(value, bool):
        raise ValueError("byte size must be an integer or a string, not bool")
    if isinstance(value, int):
        if value < 0:
            raise ValueError("byte size must be >= 0")
        return value
    text = value.strip()
    if not text:
        raise ValueError("byte size must not be empty")
    units = {
        "b": 1,
        "kb": 1024,
        "kib": 1024,
        "mb": 1024**2,
        "mib": 1024**2,
        "gb": 1024**3,
        "gib": 1024**3,
        "tb": 1024**4,
        "tib": 1024**4,
    }
    parts = text.split()
    if len(parts) == 1:
        number_part, unit_part = text, "b"
        for name in sorted(units, key=len, reverse=True):
            if text.lower().endswith(name):
                number_part = text[: -len(name)].strip()
                unit_part = name
                break
    elif len(parts) == 2:
        number_part, unit_part = parts
    else:
        raise ValueError(f"could not parse byte size {value!r}")
    unit = unit_part.lower()
    if unit not in units:
        raise ValueError(f"unknown byte size unit {unit_part!r} in {value!r}")
    try:
        number = float(number_part)
    except ValueError as exc:
        raise ValueError(f"could not parse byte size {value!r}") from exc
    if number < 0:
        raise ValueError("byte size must be >= 0")
    return int(number * units[unit])


def human_bytes(size: int) -> str:
    """Compact human-readable size for staging log and error messages."""
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GiB"


def object_identities(
    objects: Sequence[StagedObject],
) -> dict[Path, StagedObject]:
    """Mapping form used by callers that already hold a list of entries."""
    return {entry.staged_path: entry for entry in objects if entry.complete}
