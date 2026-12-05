"""Shared IPC disk cache for columnar datasets.

Follows the historical PolarsDataset pattern: one Arrow IPC file per column
group, written with ``LazyFrame.sink_ipc`` (streaming, so an out-of-memory
frame never has to be materialised) and read back one file at a time with
``pl.read_ipc(..., memory_map=True)``.

Cache layout::

    <cache_root>/hot/<name>/<column>.ipc
    <cache_root>/hot/<name>/manifest.json
    <cache_root>/hot/<name>/last_read.txt   (advisory sidecar)

``cache_root()`` is ``$FORECITE_CACHE_DIR`` when set, else ``./.temp`` (the
historical location). ``manifest.json`` records the inputs that shape the
cached frame (time window, filter, column lists, subsample, source file
stamps, dataset class) so a stale cache is detected and rebuilt rather than
silently served. It also records the requesting experiment as descriptive
metadata, but that value is not part of the cache fingerprint: experiment
files with identical dataset configs share one cache. Each dataset builds the
manifest with ``config_manifest`` from its own config, so a new config field
invalidates by default; every dataset also records its class name, so two
dataset classes sharing one ``name`` do not serve each other's frame.
``last_read.txt`` is an advisory sidecar recording the last successful read;
it never takes part in hit detection.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Mapping, Sequence, Set
from datetime import datetime, timezone
from logging import getLogger
from pathlib import Path
from typing import Any

import polars as pl

from neurogen.utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)

DEFAULT_CACHE_ROOT = Path("./.temp")
CACHE_SUBDIR = "hot"
MANIFEST_NAME = "manifest.json"
LAST_READ_NAME = "last_read.txt"

# Remote source stamps carry ``etag:<value>`` as the third element; local
# stamps carry the file's ``mtime_ns`` integer instead.
REMOTE_ETAG_PREFIX = "etag:"

# Set by the train/eval pipelines so every manifest records which experiment
# requested the cache; read once per manifest build in ``config_manifest``.
EXPERIMENT_ENV_VAR = "FORECITE_EXPERIMENT"

# Manifest fields recorded for tooling, not for cache validity. The requesting
# experiment is useful to ``cache list``/``remove``, but two experiment files
# with identical dataset configs must be able to share one cached frame.
MANIFEST_METADATA_FIELDS = frozenset({"experiment"})

# Config fields that cannot shape the cached frame: dropping them keeps a
# cache hit across changes that only affect batching/loss (``pad``,
# ``pad_token_id``), the caller's own retention policy (``auto_remove``), or
# per-item token wrapping (``add_special_tokens``, ``tokenizer_name``).
# Everything else is included by default, so a new cache-shaping field
# invalidates existing caches automatically.
POST_CACHE_FIELDS = frozenset(
    {
        "auto_remove",
        "pad",
        "pad_token_id",
        "add_special_tokens",
        "tokenizer_name",
    }
)


def cache_root() -> Path:
    """Root directory holding all hot IPC caches."""
    return Path(os.environ.get("FORECITE_CACHE_DIR") or DEFAULT_CACHE_ROOT)


def hot_path(name: str) -> Path:
    """Cache directory for a single dataset ``name``."""
    return cache_root() / CACHE_SUBDIR / name


def _identity_field(identity: object, name: str) -> Any:
    """Read ``name`` from a mapping or a dataclass-like remote identity."""
    if isinstance(identity, Mapping):
        return identity.get(name)
    return getattr(identity, name, None)


def source_stamp(
    files: Sequence[Path],
    *,
    remote_identity: Mapping[Path, object] | None = None,
) -> list[list[Any]]:
    """Ordered source stamp, remote identity first and mtime as fallback.

    For an S3-staged dataset the stamp uses the object size and ETag recorded
    in the staging manifest, so re-downloading unchanged bytes does not
    invalidate the IPC cache while a changed ETag or size does. Local files
    keep the historical ``(path, size, mtime_ns)`` triple.
    """
    stamp: list[list[Any]] = []
    for file in sorted(files):
        identity = remote_identity.get(file) if remote_identity else None
        if identity is not None:
            size = _identity_field(identity, "size")
            etag = _identity_field(identity, "etag")
            stamp.append([str(file), size, f"{REMOTE_ETAG_PREFIX}{etag}"])
            continue
        try:
            stat = file.stat()
            stamp.append([str(file), stat.st_size, stat.st_mtime_ns])
        except OSError:
            stamp.append([str(file), None, None])
    return stamp


def config_manifest(
    config: Any,
    *,
    exclude: Set[str] = POST_CACHE_FIELDS,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Manifest for :func:`load_or_build` derived from a dataset config.

    Every config field is included by default, so a newly added field that
    shapes the cached frame invalidates existing caches without a manual
    manifest edit. ``exclude`` drops the fields that cannot change the frame
    (``POST_CACHE_FIELDS`` plus any per-dataset additions) and ``extra``
    carries the dataset-owned entries (``name``, ``dataset_class``,
    ``source``, ...). ``dataset_class`` is the owning dataset class name, so
    two dataset classes that share a ``name`` (every experiment uses
    ``train``/``val``) rebuild instead of serving each other's cached frame.
    ``filter`` is stored as its ``str``: a Polars expression
    is not JSON-serialisable, and ``str`` renders the full deterministic
    predicate without the object address that ``repr`` embeds (and without
    the truncation ``repr`` applies), so equal predicates fingerprint
    identically across runs and across re-created expression objects. The
    requesting experiment is recorded as metadata but is excluded from the
    equality fingerprint by :func:`_manifest_matches`.
    """
    data: dict[str, Any] = config.model_dump()
    for key in exclude:
        data.pop(key, None)
    if "filter" in data:
        data["filter"] = str(data["filter"])
    data["experiment"] = os.environ.get(EXPERIMENT_ENV_VAR)
    data.update(extra or {})
    return data


def _fingerprint(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The manifest fields that decide whether a cache can be reused."""
    return {
        key: value
        for key, value in manifest.items()
        if key not in MANIFEST_METADATA_FIELDS
    }


def _dump(manifest: Mapping[str, Any]) -> str:
    return json.dumps(manifest, default=str, sort_keys=True)


def _dir_size(path: Path) -> int:
    """Bytes on disk under ``path`` (the cache dir only, never the source)."""
    total = 0
    for file in path.rglob("*"):
        if file.is_file():
            try:
                total += file.stat().st_size
            except OSError:
                continue
    return total


def _human_bytes(size: int) -> str:
    """Compact human-readable size for log lines."""
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GiB"


def _written_at(path: Path) -> str:
    """ISO-8601 UTC mtime of the manifest, or ``unknown`` when unreadable."""
    try:
        mtime = (path / MANIFEST_NAME).stat().st_mtime
    except OSError:
        return "unknown"
    return datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()


def _read_last_read(path: Path) -> str:
    """Previous read timestamp from the sidecar, ``never`` when absent."""
    try:
        return (path / LAST_READ_NAME).read_text(encoding="utf-8").strip() or "never"
    except OSError:
        return "never"


def _write_last_read(path: Path) -> None:
    """Stamp the sidecar after a successful read.

    Advisory only: a failure here must not turn a successful cache read into
    an error, and the sidecar is never consulted for hit detection.
    """
    try:
        (path / LAST_READ_NAME).write_text(
            datetime.now(timezone.utc).isoformat(), encoding="utf-8"
        )
    except OSError:
        pass


def _rows_written(file: Path) -> int:
    """Row count of an IPC part, scanned lazily so the frame stays on disk."""
    return pl.scan_ipc(file).select(pl.len()).collect().item()


def list_cache_dirs() -> list[Path]:
    """Every ``<cache_root>/hot/<name>`` dir holding a ``manifest.json``."""
    hot = cache_root() / CACHE_SUBDIR
    if not hot.is_dir():
        return []
    return sorted(
        path
        for path in hot.iterdir()
        if path.is_dir() and (path / MANIFEST_NAME).is_file()
    )


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads((path / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _remote_source_entries(manifest: Mapping[str, Any]) -> list[list[Any]]:
    """Source stamp entries that carry a remote ETag identity."""
    source = manifest.get("source")
    if not isinstance(source, list):
        return []
    return [
        entry
        for entry in source
        if isinstance(entry, list)
        and len(entry) >= 3
        and isinstance(entry[2], str)
        and entry[2].startswith(REMOTE_ETAG_PREFIX)
    ]


class _StagingLookup:
    """Nearest-ancestor staging discovery with memoized manifest reads.

    One lookup is shared by a whole cache's source entries. Once a staging
    directory is found, every later file below it resolves from the known
    root without reading another manifest, so nested staged subdirectories
    cost no extra reads. Unsuccessful ancestor probes are memoized too, which
    keeps the read count proportional to the distinct directories explored
    rather than to the number of staged objects.
    """

    def __init__(self) -> None:
        from neurogen.data.datasets.staging import (
            MANIFEST_NAME as STAGING_MANIFEST_NAME,
            StagingManifest,
        )

        self._manifest_name = STAGING_MANIFEST_NAME
        self._read = StagingManifest.read
        self._probed: dict[Path, tuple[Path, Any] | None] = {}
        self._roots: list[tuple[Path, Any]] = []

    def find(self, file: Path) -> tuple[Path, Any] | None:
        """Return the nearest staging directory owning ``file``."""
        parents = file.parent
        known = [
            (root, manifest)
            for root, manifest in self._roots
            if root == parents or root in parents.parents
        ]
        if known:
            return max(known, key=lambda item: len(item[0].parts))

        found: tuple[Path, Any] | None = None
        probed: list[Path] = []
        for parent in (parents, *parents.parents):
            if parent in self._probed:
                found = self._probed[parent]
                break
            manifest = self._read(parent / self._manifest_name)
            if manifest is not None:
                found = (parent, manifest)
                self._roots.append(found)
                probed.append(parent)
                break
            self._probed[parent] = None
            probed.append(parent)
        for parent in probed:
            self._probed[parent] = found
        return found


def staging_dirs(path: Path) -> list[Path]:
    """Staging directories that hold one cache dir's remote source files.

    Only caches whose manifest was written from a remote source stamp have
    staging dirs; a local-only cache returns an empty list. The staging
    manifest's own ``manifest.json`` identifies the directory, so a custom
    ``[source.s3].staging_dir`` is honoured without consulting machine
    settings.
    """
    entries = _remote_source_entries(_read_manifest(path))
    if not entries:
        return []
    lookup = _StagingLookup()
    dirs: list[Path] = []
    for entry in entries:
        found = lookup.find(Path(str(entry[0])))
        if found is not None and found[0] not in dirs:
            dirs.append(found[0])
    return dirs


def _remote_source_identity(
    entries: Sequence[list[Any]],
) -> dict[str, str] | None:
    """Bucket and prefix of a cache's staging manifest, when discoverable."""
    lookup = _StagingLookup()
    for entry in entries:
        found = lookup.find(Path(str(entry[0])))
        if found is not None:
            manifest = found[1]
            return {"bucket": manifest.bucket, "prefix": manifest.prefix}
    return None


def describe_cache(path: Path) -> dict[str, Any]:
    """Read-only summary of one cache dir for the ``cache`` CLI.

    ``rows`` is the cached frame's row count: every ``.ipc`` part holds one
    column of the same frame, so the parts agree on a healthy cache and the
    largest count is the frame's. ``experiment`` is ``None`` for a manifest
    written before the experiment key existed.

    A manifest written from a remote source stamp also reports
    ``remote_source`` (bucket/prefix), ``staged_size`` (bytes), and
    ``object_count``. Local-only caches keep their existing keys.
    """
    manifest = _read_manifest(path)
    try:
        counts = [_rows_written(file) for file in sorted(path.glob("*.ipc"))]
        rows = max(counts, default=0)
    except Exception:
        # A truncated part must not stop the CLI from listing or removing the
        # cache dir; rows is advisory here.
        rows = 0
    entry: dict[str, Any] = {
        "name": path.name,
        "path": path,
        "experiment": manifest.get("experiment"),
        "rows": rows,
        "size": _dir_size(path),
        "written_at": _written_at(path),
        "last_read": _read_last_read(path),
    }
    remote_entries = _remote_source_entries(manifest)
    if remote_entries:
        entry["remote_source"] = _remote_source_identity(remote_entries)
        entry["staged_size"] = sum(
            int(stamp[1])
            for stamp in remote_entries
            if isinstance(stamp[1], int)
        )
        entry["object_count"] = len(remote_entries)
    return entry


def _remove_cache(
    path: Path, name: str, reason: str, *, silent: bool = False
) -> None:
    """Log and delete an existing cache dir; called by both delete sites.

    ``silent`` suppresses the log line only; the directory is always removed.
    """
    # Best-effort accounting: a part left truncated by an interrupted
    # ``sink_ipc`` must still be removable, since this branch exists to
    # absorb partial state.
    try:
        counts = {
            file.stem: _rows_written(file) for file in sorted(path.glob("*.ipc"))
        }
        rows: int | str = next(iter(counts.values()), 0)
        parts: str = str(counts)
    except Exception as exc:
        rows = "unknown"
        parts = f"unreadable ({type(exc).__name__})"
    if not silent:
        logger.info(
            f"{name}: cache deleted reason={reason} rows={rows} "
            f"parts={parts} size={_human_bytes(_dir_size(path))} "
            f"written_at={_written_at(path)}"
        )
    shutil.rmtree(path)


def _manifest_matches(path: Path, manifest: Mapping[str, Any]) -> bool:
    manifest_path = path / MANIFEST_NAME
    if not manifest_path.exists():
        return False
    try:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(existing, dict):
        return False
    return _fingerprint(existing) == _fingerprint(json.loads(_dump(manifest)))


def _build(
    path: Path,
    parts: Mapping[str, pl.LazyFrame],
    manifest: Mapping[str, Any],
) -> dict[str, int]:
    """Write every part with ``sink_ipc``; return the rows written per part."""
    path.mkdir(parents=True, exist_ok=True)
    rows: dict[str, int] = {}
    for stem, lf in parts.items():
        file = path / f"{stem}.ipc"
        lf.sink_ipc(file)
        rows[stem] = _rows_written(file)
    (path / MANIFEST_NAME).write_text(_dump(manifest), encoding="utf-8")
    return rows


def load_or_build(
    *,
    name: str,
    columns: Sequence[str],
    build: Callable[[], Mapping[str, pl.LazyFrame]],
    manifest: Mapping[str, Any],
    auto_remove: bool,
    silent: bool = False,
) -> dict[str, pl.DataFrame]:
    """Return a memory-mapped DataFrame per requested column group.

    Reuses ``<cache_root>/hot/<name>`` when every expected ``<column>.ipc``
    file and a matching ``manifest.json`` exist and ``auto_remove`` is False.
    Otherwise (re)builds every part with ``sink_ipc``. ``build`` is only
    invoked when a rebuild is required, so no source work is done on a hit.

    ``silent`` suppresses the cache created/hit/deleted log lines for callers
    that do not want them in the log (the text-showcase dataset copy). Default
    False keeps every existing caller unchanged.
    """
    path = hot_path(name)
    if path.exists() and auto_remove:
        _remove_cache(path, name, reason="auto_remove", silent=silent)
    complete = path.exists() and all(
        (path / f"{column}.ipc").exists() for column in columns
    )
    if complete and not _manifest_matches(path, manifest):
        complete = False
    if not complete:
        if path.exists():
            _remove_cache(path, name, reason="stale or incomplete", silent=silent)
        parts = build()
        missing = set(columns) - set(parts)
        if missing:
            raise ValueError(
                f"{name}: ipc cache build missing column(s) {sorted(missing)}"
            )
        rows_written = _build(path, parts, manifest)
        # Every part is a column of the same frame, so they share a row count;
        # report that count once and the per-part breakdown alongside it.
        if not silent:
            logger.info(
                f"{name}: cache created rows={next(iter(rows_written.values()), 0)} "
                f"parts={rows_written} size={_human_bytes(_dir_size(path))} "
                f"written_at={_written_at(path)}"
            )

    frames = {
        column: pl.read_ipc(path / f"{column}.ipc", memory_map=True)
        for column in columns
    }
    if complete and not silent:
        # Read the previous stamp before it is overwritten below.
        previous_read = _read_last_read(path)
        rows_read = {column: len(frame) for column, frame in frames.items()}
        logger.info(
            f"{name}: cache hit rows={next(iter(rows_read.values()), 0)} "
            f"parts={rows_read} size={_human_bytes(_dir_size(path))} "
            f"written_at={_written_at(path)} last_read={previous_read}"
        )
    _write_last_read(path)
    return frames
