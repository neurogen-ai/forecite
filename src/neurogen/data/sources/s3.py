"""S3-compatible dataset source with a local staging cache.

An ``s3://<bucket>[/<prefix>]`` dataset location stages every parquet object
under the prefix into a local directory. Staging completes inside ``resolve``
so the dataset's presence check and parquet scan see a plain local directory.
When a dataset split is named, ``resolve`` returns a matching subdirectory
under the staged prefix if one exists.

The local staging manifest records each object's size and ETag. An unchanged
object is skipped, a changed one is downloaded again, and the dataset IPC
cache uses the manifest identity rather than the staged file mtime. Writes are
transactional per stage: downloads go to temporary files and are only renamed
into place after every object validates, so a failed stage leaves the previous
complete files and manifest intact.

Dataset upload is deliberately not implemented here. Artifact and checkpoint
uploads belong to the artifact processors, which have their own transport and
identity rules.
"""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from logging import getLogger
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, ClassVar, Iterable, Mapping
from urllib.parse import urlsplit

from pydantic import Field, field_validator

from neurogen.data.sources.base import (
    SourceConfig,
    SourceConfigError,
    SourceHandler,
    SourceNotFoundError,
    source_error_message,
)
from neurogen.utils.logging import setup_logger

if TYPE_CHECKING:
    from neurogen.data.datasets.staging import StagedObject, StagingManifest

logger = getLogger(__name__)
_ = setup_logger(logger)

PART_SUFFIX = ".part"
_MAX_BACKOFF_SECONDS = 2.0
_CHUNK_BYTES = 1024 * 1024
_PROGRESS_LOG_MIN_BYTES = 64 * 1024**2
_PROGRESS_LOG_STEP_PERCENT = 10


def _s3_client(endpoint_url: str, region: str, path_style: bool) -> Any:
    """Create the object-store client lazily.

    Importing boto3 inside the factory keeps module import light; tests
    substitute this factory with a fake client so no network call is made.
    """
    import boto3
    from botocore.config import Config

    addressing_style = "path" if path_style else "virtual"
    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        region_name=region,
        config=Config(s3={"addressing_style": addressing_style}),
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_etag(etag: object) -> str:
    return str(etag or "").strip().strip('"')


def _single_part_md5(etag: str) -> str | None:
    """The hex digest of a single-part ETag, or ``None`` for a multipart one.

    Multipart ETags use ``<md5-of-part-md5s>-<part-count>`` and cannot be
    compared with one whole-file MD5; those are validated through the listing
    identity and ContentLength instead.
    """
    normalized = _normalize_etag(etag)
    if "-" in normalized:
        return None
    if len(normalized) != 32:
        return None
    try:
        int(normalized, 16)
    except ValueError:
        return None
    return normalized


def _file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _is_missing_object(exc: BaseException) -> bool:
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return isinstance(exc, FileNotFoundError)
    error = response.get("Error")
    code = ""
    if isinstance(error, dict):
        code = str(error.get("Code", ""))
    metadata = response.get("ResponseMetadata")
    status = metadata.get("HTTPStatusCode") if isinstance(metadata, dict) else None
    return code in {"404", "NoSuchKey", "NotFound"} or status == 404


_FATAL_DISK_ERRNOS = frozenset(
    {errno.ENOSPC, errno.EACCES, errno.EROFS, errno.EDQUOT}
)


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, OSError):
        # Local filesystem failures (no space, permissions, read-only, quota)
        # are not transport problems and retrying them only delays the error.
        if exc.errno in _FATAL_DISK_ERRNOS:
            return False
        return not isinstance(exc, (FileNotFoundError, NotADirectoryError))
    try:
        from botocore import exceptions as botocore_exceptions
    except ImportError:  # pragma: no cover - boto3 is a hard dependency
        botocore_exceptions = None
    if botocore_exceptions is not None and isinstance(
        exc,
        (
            botocore_exceptions.EndpointConnectionError,
            botocore_exceptions.ConnectionClosedError,
            botocore_exceptions.IncompleteReadError,
            botocore_exceptions.ReadTimeoutError,
            botocore_exceptions.ConnectTimeoutError,
        ),
    ):
        # botocore transport failures are not OSError subclasses, so they need
        # an explicit classification for the bounded retry paths.
        return True
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return False
    metadata = response.get("ResponseMetadata")
    status = metadata.get("HTTPStatusCode") if isinstance(metadata, dict) else None
    if isinstance(status, int) and status >= 500:
        return True
    error = response.get("Error")
    code = str(error.get("Code", "")) if isinstance(error, dict) else ""
    return code in {
        "InternalError",
        "RequestTimeout",
        "ServiceUnavailable",
        "SlowDown",
        "ThrottlingException",
    }


def _iter_body(body: object) -> Iterable[bytes]:
    read = getattr(body, "read")
    try:
        chunk = read(_CHUNK_BYTES)
    except TypeError:
        chunk = read()
        if chunk:
            yield bytes(chunk)
        return
    while chunk:
        yield bytes(chunk)
        chunk = read(_CHUNK_BYTES)


def _staged_relative_path(prefix: str, key: str) -> Path:
    """Object key below ``prefix`` as a safe relative local path."""
    prefix_parts = [part for part in prefix.split("/") if part]
    key_parts = list(PurePosixPath(key).parts)
    if key_parts[: len(prefix_parts)] == prefix_parts:
        key_parts = key_parts[len(prefix_parts) :]
    if not key_parts:
        raise ValueError(f"S3 object {key!r} has no path below prefix {prefix!r}")
    for part in key_parts:
        if part in {"", ".", ".."} or part.startswith("/"):
            raise ValueError(
                f"S3 object key {key!r} cannot be staged safely below {prefix!r}"
            )
    return Path(*key_parts)


def _available_bytes(path: Path) -> int:
    candidate = path
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            return 0
        candidate = parent
    return shutil.disk_usage(candidate).free


def _last_modified(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)



class S3SourceConfig(SourceConfig):
    """Typed view of ``[source.s3]`` and its staging defaults."""

    DEFAULT_MAX_WORKERS: ClassVar[int] = 4
    DEFAULT_RETRIES: ClassVar[int] = 3
    DEFAULT_DISK_RESERVE: ClassVar[int] = 10 * 1024**3

    endpoint_url: str = Field(min_length=1)
    region: str = "auto"
    path_style: bool = True
    staging_dir: Path | None = None
    max_workers: int = Field(default=DEFAULT_MAX_WORKERS, ge=1)
    retries: int = Field(default=DEFAULT_RETRIES, ge=0)
    disk_reserve: int = DEFAULT_DISK_RESERVE
    client: Any = Field(default=None, exclude=True)
    client_factory: Any = Field(default=None, exclude=True)

    @field_validator("endpoint_url")
    @classmethod
    def _require_endpoint(cls, value: str) -> str:
        endpoint = value.strip()
        if not endpoint:
            raise ValueError("endpoint_url is required")
        return endpoint

    @field_validator("region")
    @classmethod
    def _default_region(cls, value: str) -> str:
        return value.strip() or "auto"

    @field_validator("staging_dir", mode="before")
    @classmethod
    def _blank_staging_dir(cls, value: object) -> object:
        if value is None or str(value).strip() == "":
            return None
        return value

    @field_validator("disk_reserve", mode="before")
    @classmethod
    def _parse_disk_reserve(cls, value: object) -> int:
        from neurogen.data.datasets.staging import parse_byte_size

        return parse_byte_size(value)  # type: ignore[arg-type]



class S3SourceHandler(SourceHandler):
    """Stage an ``s3://`` dataset location into a local directory.

    The selected ``[source.s3]`` config is read here, never by an unselected
    local or Modal handler. ``resolve()`` performs the listing, validation,
    download, and manifest write.
    """

    backend = "s3"
    config_section = "[source.s3]"
    config_type = S3SourceConfig

    def __init__(
        self,
        *,
        loc: str,
        name: str | None = None,
        config: dict[str, Any] | S3SourceConfig | None = None,
        dataset: str | None = None,
    ) -> None:
        bucket, prefix = _parse_s3_location(loc)
        super().__init__(
            loc=loc,
            name=name if name is not None else prefix,
            config=config,
            dataset=dataset,
        )
        self.bucket = bucket
        self.prefix = prefix
        self._client_obj: Any = self.config.client
        self._client_factory = self.config.client_factory
        self.manifest: StagingManifest | None = None
        self.staging_path: Path | None = None
        self._resolved_path: Path | None = None

    def _client(self) -> Any:
        if self._client_obj is None:
            if self._client_factory is not None:
                self._client_obj = self._client_factory()
            else:
                self._client_obj = _s3_client(
                    self.config.endpoint_url, self.config.region, self.config.path_style
                )
        return self._client_obj

    def resolve(self) -> Path:
        if self._resolved_path is not None:
            return self._resolved_path
        from neurogen.data.datasets.staging import staging_root

        root = staging_root(
            bucket=self.bucket, prefix=self.prefix, staging_dir=self.config.staging_dir
        )
        self.manifest = self._stage(
            bucket=self.bucket, prefix=self.prefix, root=root
        )
        self.staging_path = root
        selected = self._select_dataset(root)
        logger.info(
            "Staged s3://%s/%s at %s objects=%d",
            self.bucket,
            self.prefix.strip("/"),
            root,
            len(self.manifest.objects),
        )
        self._resolved_path = selected
        return selected

    def resolve_output(self) -> Path:
        raise NotImplementedError(
            "S3 dataset upload is not implemented yet. Write ETL outputs to a "
            "local or Modal source. Artifact uploads are handled separately "
            "by artifact processors."
        )

    def _select_dataset(self, root: Path) -> Path:
        """Pick the dataset split below a staged prefix when one exists.

        A flat prefix remains supported for backward compatibility. When a
        split label is supplied and neither that split nor the flat prefix has
        parquet files, fail with the available labels instead of silently
        reading an empty directory.
        """
        if not self.dataset:
            return root
        split = Path(self.dataset)
        if split.is_absolute() or any(part == ".." for part in split.parts):
            raise self.config_error(
                "dataset split must be a relative name inside the staged prefix",
                hint="use a split label such as train or val",
            )
        candidate = root / split
        if candidate.is_dir() and any(candidate.rglob("*.parquet")):
            return candidate
        if any(root.rglob("*.parquet")):
            return root
        available = sorted(
            child.name
            for child in root.iterdir()
            if child.is_dir() and any(child.rglob("*.parquet"))
        )
        available_text = ", ".join(available) if available else "<none>"
        raise SourceNotFoundError(
            source_error_message(
                backend=self.backend,
                loc=self.loc,
                name=self.name,
                dataset=self.dataset,
                config_section=self.config_section,
                resolved_path=candidate,
                reason=(
                    f"dataset split {self.dataset!r} was not found under the "
                    "staged prefix and the prefix has no flat parquet files"
                ),
                hint=f"available staged splits: {available_text}",
            )
        )

    def source_identity(self) -> dict[Path, StagedObject]:
        """Source identity for staged files, used by the IPC cache stamp."""
        if self.manifest is None:
            return {}
        return self.manifest.identities()

    def describe(self) -> dict[str, object]:
        info = super().describe()
        info.update(
            {
                "bucket": self.bucket,
                "prefix": self.prefix,
                "endpoint_url": self.config.endpoint_url,
                "staging_dir": (
                    None
                    if self.config.staging_dir is None
                    else str(self.config.staging_dir)
                ),
            }
        )
        return info

    # --- listing ---------------------------------------------------------

    def _list_objects(self, bucket: str, prefix: str) -> list[dict[str, Any]]:
        attempts = self.config.retries + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                logger.info(
                    "Listing s3://%s/%s for parquet objects (attempt %d/%d)",
                    bucket,
                    prefix.strip("/") or "<root>",
                    attempt + 1,
                    attempts,
                )
                objects: list[dict[str, Any]] = []
                token: str | None = None
                while True:
                    kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
                    if token:
                        kwargs["ContinuationToken"] = token
                    page = self._client().list_objects_v2(**kwargs)
                    objects.extend(page.get("Contents") or [])
                    if not page.get("IsTruncated"):
                        break
                    token = page.get("NextContinuationToken")
                    if not token:
                        break
                return objects
            except Exception as exc:
                last_error = exc
                if not _is_transient(exc) or attempt + 1 >= attempts:
                    raise
                delay = min(0.1 * (2**attempt), _MAX_BACKOFF_SECONDS)
                logger.warning(
                    "Listing s3://%s/%s failed (%s); retrying in %.1fs",
                    bucket,
                    prefix,
                    type(exc).__name__,
                    delay,
                )
                time.sleep(delay)
        raise AssertionError(f"unreachable listing retry state: {last_error}")

    def _objects_to_stage(
        self, bucket: str, prefix: str
    ) -> list[dict[str, Any]]:
        listed = [
            entry
            for entry in self._list_objects(bucket, prefix)
            if str(entry.get("Key", "")).lower().endswith(".parquet")
        ]
        listed.sort(key=lambda entry: str(entry["Key"]))
        if not listed:
            raise SourceNotFoundError(
                source_error_message(
                    backend=self.backend,
                    loc=self.loc,
                    name=self.name,
                    dataset=self.dataset,
                    config_section=self.config_section,
                    reason=(
                        "no parquet objects were found at "
                        f"s3://{bucket}/{prefix.strip('/')}"
                    ),
                    hint=(
                        "check the bucket and prefix, and upload parquet "
                        "objects before resolving the dataset"
                    ),
                )
            )
        return listed

    # --- staging ---------------------------------------------------------

    def _stage(self, *, bucket: str, prefix: str, root: Path) -> StagingManifest:
        from neurogen.data.datasets.staging import (
            StagedObject,
            StagingManifest,
            human_bytes,
        )

        logger.info(
            "Preparing S3 stage s3://%s/%s -> %s",
            bucket,
            prefix.strip("/") or "<root>",
            root,
        )
        root.mkdir(parents=True, exist_ok=True)
        self._remove_stale_parts(root)
        previous = StagingManifest.read(root / "manifest.json")
        previous_entries = previous.identities() if previous is not None else {}
        by_key = {
            entry.key: entry
            for entry in (previous.objects if previous is not None else ())
        }
        listed = self._objects_to_stage(bucket, prefix)
        listed_bytes = sum(int(entry.get("Size", 0)) for entry in listed)
        logger.info(
            "Found %d parquet object(s) (%s) at s3://%s/%s",
            len(listed),
            human_bytes(listed_bytes),
            bucket,
            prefix.strip("/") or "<root>",
        )

        plan: list[tuple[dict[str, Any], Path, StagedObject | None]] = []
        pending_bytes = 0
        started_at = _now()
        for entry in listed:
            key = str(entry["Key"])
            size = int(entry.get("Size", 0))
            etag = _normalize_etag(entry.get("ETag"))
            dest = root / _staged_relative_path(prefix, key)
            prior = by_key.get(key)
            if self._is_unchanged(
                prior=prior,
                dest=dest,
                size=size,
                etag=etag,
            ):
                plan.append((entry, dest, prior))
            else:
                plan.append((entry, dest, None))
                pending_bytes += size

        download_count = sum(1 for _, _, prior in plan if prior is None)
        available_bytes = _available_bytes(root)
        logger.info(
            "S3 staging plan: download %d object(s) (%s), reuse %d; "
            "available disk %s (%d bytes), disk reserve %s",
            download_count,
            human_bytes(pending_bytes),
            len(plan) - download_count,
            human_bytes(available_bytes),
            available_bytes,
            human_bytes(self.config.disk_reserve),
        )
        self._preflight(
            required_bytes=pending_bytes,
            available_bytes=available_bytes,
            bucket=bucket,
            prefix=prefix,
        )

        entries: dict[str, StagedObject] = {}
        downloads: list[tuple[dict[str, Any], Path, Path]] = []
        for entry, dest, prior in plan:
            key = str(entry["Key"])
            if prior is not None:
                entries[key] = prior
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = dest.with_name(f"{dest.name}{PART_SUFFIX}")
            downloads.append((entry, dest, tmp_path))

        try:
            self._download_all(bucket=bucket, downloads=downloads)
            for entry, dest, tmp_path in downloads:
                os.replace(tmp_path, dest)
                key = str(entry["Key"])
                stamp = _now()
                entries[key] = StagedObject(
                    bucket=bucket,
                    key=key,
                    size=int(entry.get("Size", 0)),
                    etag=_normalize_etag(entry.get("ETag")),
                    last_modified=_last_modified(entry.get("LastModified")),
                    staged_path=dest,
                    complete=True,
                    started_at=started_at,
                    completed_at=stamp,
                )
        except Exception:
            for _, _, tmp_path in downloads:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

        manifest = StagingManifest(
            bucket=bucket,
            prefix=prefix,
            started_at=started_at,
            completed_at=_now(),
            objects=tuple(entries[str(entry["Key"])] for entry in listed),
        )
        self._cleanup_stale_files(
            root=root,
            keep={entry.staged_path for entry in manifest.objects},
            previous=previous_entries,
        )
        manifest.write(root / "manifest.json")
        return manifest

    def _is_unchanged(
        self,
        *,
        prior: StagedObject | None,
        dest: Path,
        size: int,
        etag: str,
    ) -> bool:
        if prior is None or not prior.complete:
            return False
        if prior.size != size or _normalize_etag(prior.etag) != etag:
            return False
        try:
            return dest.is_file() and dest.stat().st_size == size
        except OSError:
            return False

    def _preflight(
        self,
        *,
        required_bytes: int,
        available_bytes: int,
        bucket: str,
        prefix: str,
    ) -> None:
        from neurogen.data.datasets.staging import human_bytes

        needed = required_bytes + self.config.disk_reserve
        if needed <= available_bytes:
            return
        raise OSError(
            f"Insufficient disk to stage s3://{bucket}/{prefix.strip('/')}: "
            f"required {required_bytes} bytes ({human_bytes(required_bytes)}), "
            f"available {available_bytes} bytes ({human_bytes(available_bytes)}), "
            f"disk_reserve {self.config.disk_reserve} bytes "
            f"({human_bytes(self.config.disk_reserve)})"
        )

    def _download_all(
        self,
        *,
        bucket: str,
        downloads: list[tuple[dict[str, Any], Path, Path]],
    ) -> None:
        from neurogen.data.datasets.staging import human_bytes

        if downloads:
            total_bytes = sum(
                int(entry.get("Size", 0)) for entry, _, _ in downloads
            )
            workers = (
                1
                if self.config.max_workers == 1 or len(downloads) <= 1
                else self.config.max_workers
            )
            logger.info(
                "Starting S3 download: %d object(s), %s total, %d worker(s)",
                len(downloads),
                human_bytes(total_bytes),
                workers,
            )
        else:
            logger.info("S3 staging needs no downloads; all objects are reused")

        def download(entry: dict[str, Any], dest: Path, tmp_path: Path) -> None:
            self._download_object(
                bucket=bucket,
                entry=entry,
                dest=dest,
                tmp_path=tmp_path,
            )

        if self.config.max_workers == 1 or len(downloads) <= 1:
            for entry, dest, tmp_path in downloads:
                download(entry, dest, tmp_path)
            return

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as pool:
            futures = {
                pool.submit(download, entry, dest, tmp_path): (
                    entry,
                    dest,
                    tmp_path,
                )
                for entry, dest, tmp_path in downloads
            }
            try:
                for future in as_completed(futures):
                    future.result()
            except Exception:
                for future in futures:
                    future.cancel()
                raise

    def _download_object(
        self,
        *,
        bucket: str,
        entry: dict[str, Any],
        dest: Path,
        tmp_path: Path,
    ) -> None:
        from neurogen.data.datasets.staging import human_bytes

        key = str(entry["Key"])
        expected_size = int(entry.get("Size", 0))
        expected_etag = _normalize_etag(entry.get("ETag"))
        attempts = self.config.retries + 1
        last_error: Exception | None = None
        logger.info(
            "Downloading s3://%s/%s (%s) to %s",
            bucket,
            key,
            human_bytes(expected_size),
            tmp_path,
        )
        started = time.monotonic()
        for attempt in range(attempts):
            try:
                self._download_once(
                    bucket=bucket,
                    key=key,
                    expected_size=expected_size,
                    expected_etag=expected_etag,
                    tmp_path=tmp_path,
                )
                logger.info(
                    "Downloaded s3://%s/%s (%s) in %.1fs",
                    bucket,
                    key,
                    human_bytes(expected_size),
                    time.monotonic() - started,
                )
                return
            except Exception as exc:
                last_error = exc
                if _is_missing_object(exc):
                    raise FileNotFoundError(
                        f"S3 object s3://{bucket}/{key} disappeared while staging"
                    ) from exc
                if not _is_transient(exc) or attempt + 1 >= attempts:
                    raise
                delay = min(0.1 * (2**attempt), _MAX_BACKOFF_SECONDS)
                logger.warning(
                    "Download of s3://%s/%s failed (%s); retrying in %.1fs",
                    bucket,
                    key,
                    type(exc).__name__,
                    delay,
                )
                time.sleep(delay)
        raise AssertionError(f"unreachable download retry state: {last_error}")

    def _download_once(
        self,
        *,
        bucket: str,
        key: str,
        expected_size: int,
        expected_etag: str,
        tmp_path: Path,
    ) -> None:
        from neurogen.data.datasets.staging import human_bytes

        response = self._client().get_object(Bucket=bucket, Key=key)
        content_length = response.get("ContentLength")
        if content_length is not None and int(content_length) != expected_size:
            raise RuntimeError(
                f"S3 object s3://{bucket}/{key} has ContentLength "
                f"{content_length}, expected {expected_size}"
            )
        response_etag = _normalize_etag(response.get("ETag"))
        if response_etag and expected_etag and response_etag != expected_etag:
            raise RuntimeError(
                f"S3 object s3://{bucket}/{key} has ETag {response_etag!r}, "
                f"expected {expected_etag!r}"
            )

        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        next_progress = _PROGRESS_LOG_STEP_PERCENT
        report_progress = expected_size >= _PROGRESS_LOG_MIN_BYTES
        with tmp_path.open("wb") as handle:
            for chunk in _iter_body(response["Body"]):
                handle.write(chunk)
                written += len(chunk)
                if report_progress:
                    percent = min(100, written * 100 // expected_size)
                    if percent >= next_progress and percent < 100:
                        logger.info(
                            "Downloading s3://%s/%s: %d%% (%s/%s)",
                            bucket,
                            key,
                            percent,
                            human_bytes(written),
                            human_bytes(expected_size),
                        )
                        next_progress = min(
                            100,
                            (percent // _PROGRESS_LOG_STEP_PERCENT + 1)
                            * _PROGRESS_LOG_STEP_PERCENT,
                        )

        actual_size = tmp_path.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(
                f"Downloaded s3://{bucket}/{key} has {actual_size} bytes, "
                f"expected {expected_size}"
            )
        expected_md5 = _single_part_md5(expected_etag)
        if expected_md5 is not None and _file_md5(tmp_path) != expected_md5:
            raise RuntimeError(
                f"Downloaded s3://{bucket}/{key} does not match ETag "
                f"{expected_etag!r}"
            )

    def _remove_stale_parts(self, root: Path) -> None:
        for part in root.rglob(f"*{PART_SUFFIX}"):
            try:
                part.unlink()
            except OSError:
                continue

    def _cleanup_stale_files(
        self,
        *,
        root: Path,
        keep: set[Path],
        previous: Mapping[Path, StagedObject],
    ) -> None:
        """Remove files that a previous complete manifest listed but the
        current remote listing no longer contains."""
        for old_path in previous:
            if old_path in keep:
                continue
            if root not in old_path.parents:
                continue
            try:
                old_path.unlink()
            except OSError:
                continue


def _s3_loc_error(
    loc: str, reason: str, *, hint: str | None = None
) -> SourceConfigError:
    return SourceConfigError(
        source_error_message(
            backend="s3",
            loc=loc,
            name="",
            config_section="[source.s3]",
            reason=reason,
            hint=hint,
        )
    )


def _parse_s3_location(loc: str) -> tuple[str, str]:
    parts = urlsplit(loc)
    if parts.scheme.lower() != "s3":
        raise _s3_loc_error(
            loc,
            "expected an s3:// dataset location",
            hint="use s3://<bucket>[/<prefix>]",
        )
    if not parts.netloc:
        raise _s3_loc_error(
            loc,
            "the location does not name a bucket",
            hint="use s3://<bucket>[/<prefix>]",
        )
    if parts.query or parts.fragment:
        raise _s3_loc_error(
            loc,
            "the location carries a query string or fragment",
            hint="use s3://<bucket>[/<prefix>] with no ?query or #fragment",
        )
    return parts.netloc, parts.path.strip("/")
