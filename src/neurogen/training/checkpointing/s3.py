import hashlib
import os
import tempfile
import time
from dataclasses import dataclass, field
from logging import getLogger
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import torch

from neurogen.utils.logging import setup_logger

from .base import (
    ArtifactNotFoundError,
    ArtifactProcessor,
    Checkpoint,
    CheckpointRef,
    get_filesize,
)

logger = getLogger(__name__)
_ = setup_logger(logger)

#: Default local checkpoint-cache budget for one run (20 GiB).
DEFAULT_LOCAL_CACHE_BYTES = 20 * 1024**3

#: Local checkpoint cache lives below ``<cache root>/checkpoints/<run-id>``.
CACHE_SUBDIR = "checkpoints"
DEFAULT_CACHE_ROOT = Path("./.temp")

_MAX_BACKOFF_SECONDS = 8.0


def _s3_client(endpoint_url: str, region: str, path_style: bool) -> Any:
    """Create the object-store client lazily.

    Importing boto3 inside the factory keeps ``import neurogen.cli`` free of
    the SDK (docs/design/lazy-import-boundary.md). Tests substitute this
    factory with a fake client so no network call is made.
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


def _mlflow_client() -> Any:
    """Create the MLflow client used to resolve a run's experiment id."""
    from mlflow.tracking import MlflowClient

    from neurogen.runtime.mlflow_auth import configure_mlflow_auth

    configure_mlflow_auth()
    return MlflowClient()


def _cache_root() -> Path:
    """Root holding local artifact caches, matching the project-wide convention."""
    return Path(os.environ.get("FORECITE_CACHE_DIR") or DEFAULT_CACHE_ROOT)


def _is_missing_object(exc: BaseException) -> bool:
    """True only for a genuine object-store 404/NoSuchKey.

    Auth, permission, connectivity, and server errors keep their original
    type so the composite reader does not mistake them for a missing object.
    """
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return False
    error = response.get("Error")
    code = ""
    if isinstance(error, dict):
        code = str(error.get("Code", ""))
    metadata = response.get("ResponseMetadata")
    status = metadata.get("HTTPStatusCode") if isinstance(metadata, dict) else None
    if code == "NoSuchBucket":
        # A bucket-level 404 is a configuration/transport failure, not a
        # missing object: falling through would silently mask a bad URI.
        return False
    return code in {"404", "NoSuchKey", "NotFound"} or status == 404


def _md5_matches(path: Path, etag: str) -> bool:
    """Compare a local file with a single-part S3 ETag.

    Multipart ETags carry a ``-<part count>`` suffix and cannot be compared
    with a plain MD5, so those are left to the ContentLength check.
    """
    normalized = etag.strip('"')
    if not normalized or "-" in normalized:
        return True
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == normalized


@dataclass(kw_only=True)
class S3ArtifactProcessor(ArtifactProcessor):
    """S3-compatible artifact processor.

    Objects are keyed exactly as
    ``s3://<artifact-prefix>/<experiment-id>/<run-id>/<name>``; the numeric
    MLflow experiment id is supplied by the caller for writes and resolved
    once per run through the configured tracking URI for reads.

    Checkpoints stage into a local per-run cache. An upload writes an
    ``.uploaded`` marker only after the object is confirmed, and pruning
    removes only marked checkpoints while the directory is over
    ``local_cache_bytes``. Named small artifacts are uploaded through a
    temporary file and are not retained in the checkpoint cache.
    """

    artifact_uri: str
    endpoint_url: str
    region: str = "auto"
    path_style: bool = True
    local_cache_bytes: int = DEFAULT_LOCAL_CACHE_BYTES
    upload_retries: int = 3

    get_filesize = staticmethod(get_filesize)

    _bucket: str = field(init=False, repr=False)
    _prefix: str = field(init=False, repr=False)
    _client_obj: Any = field(default=None, init=False, repr=False)
    _experiment_ids: dict[str, str] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        parts = urlsplit(self.artifact_uri)
        if parts.scheme.lower() != "s3":
            raise ValueError(
                "S3ArtifactProcessor.artifact_uri must be s3://<bucket>[/<prefix>], "
                f"got {self.artifact_uri!r}"
            )
        if not parts.netloc:
            raise ValueError(
                "S3ArtifactProcessor.artifact_uri must name a bucket, "
                f"got {self.artifact_uri!r}"
            )
        if not self.endpoint_url:
            raise ValueError("S3ArtifactProcessor.endpoint_url must be non-empty")
        if self.local_cache_bytes < 0:
            raise ValueError("S3ArtifactProcessor.local_cache_bytes must be >= 0")
        if self.upload_retries < 0:
            raise ValueError("S3ArtifactProcessor.upload_retries must be >= 0")
        self._bucket = parts.netloc
        self._prefix = parts.path.strip("/")

    def _client(self) -> Any:
        if self._client_obj is None:
            self._client_obj = _s3_client(
                self.endpoint_url, self.region, self.path_style
            )
        return self._client_obj

    def _key(self, *, experiment_id: str, run_id: str, name: str) -> str:
        parts = [
            part
            for part in (self._prefix, str(experiment_id), run_id, name)
            if part
        ]
        return "/".join(parts)

    def _uri(self, key: str) -> str:
        return f"s3://{self._bucket}/{key}"

    def _run_cache_dir(self, run_id: str) -> Path:
        return _cache_root() / CACHE_SUBDIR / run_id

    def _local_checkpoint(self, run_id: str, epoch: int) -> Path:
        return self._run_cache_dir(run_id) / f"epoch-{epoch}.pt"

    @staticmethod
    def _marker_path(checkpoint: Path) -> Path:
        return checkpoint.with_name(f"{checkpoint.name}.uploaded")

    def _experiment_id(self, run_id: str) -> str:
        experiment_id = self._experiment_ids.get(run_id)
        if experiment_id is None:
            info = _mlflow_client().get_run(run_id).info
            experiment_id = str(info.experiment_id)
            self._experiment_ids[run_id] = experiment_id
        return experiment_id

    def _write_checkpoint(self, state: Checkpoint, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_path = tempfile.mkstemp(
            dir=path.parent,
            prefix=f"{path.stem}-",
            suffix=f"{path.suffix}.tmp",
        )
        try:
            with os.fdopen(tmp_fd, "wb") as tmp_file:
                torch.save(state._asdict(), tmp_file)
            os.replace(tmp_path, path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def _upload(self, path: Path, *, key: str, run_id: str) -> None:
        attempts = self.upload_retries + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                self._client().upload_file(str(path), self._bucket, key)
                return
            except Exception as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    delay = min(0.5 * (2**attempt), _MAX_BACKOFF_SECONDS)
                    logger.warning(
                        "Upload of artifact key %r for run %s failed (%s); "
                        "retrying in %.1fs",
                        key,
                        run_id,
                        type(exc).__name__,
                        delay,
                    )
                    time.sleep(delay)
        raise RuntimeError(
            f"Failed to upload artifact key {key!r} for run {run_id!r} after "
            f"{attempts} attempt(s)"
        ) from last_error

    def _verify_uploaded(
        self, *, path: Path, key: str, expected_size: int, run_id: str
    ) -> None:
        response = self._client().head_object(Bucket=self._bucket, Key=key)
        content_length = int(response.get("ContentLength", -1))
        if content_length != expected_size:
            raise RuntimeError(
                f"Uploaded artifact key {key!r} for run {run_id!r} has "
                f"ContentLength {content_length}, expected {expected_size}"
            )
        etag = response.get("ETag")
        if etag is not None and not _md5_matches(path, str(etag)):
            raise RuntimeError(
                f"Uploaded artifact key {key!r} for run {run_id!r} has "
                f"ETag {etag!r}, which does not match the local bytes"
            )

    def _mark_uploaded(self, checkpoint: Path) -> None:
        marker = self._marker_path(checkpoint)
        marker.write_text("", encoding="utf-8")

    def _download(self, *, key: str, dest: Path, run_id: str) -> Path:
        head = self._client().head_object(Bucket=self._bucket, Key=key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(
            dir=dest.parent,
            prefix=f"{dest.stem}-",
            suffix=f"{dest.suffix}.download",
        )
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        try:
            self._client().download_file(self._bucket, key, str(tmp_path))
            expected_size = int(head.get("ContentLength", -1))
            actual_size = tmp_path.stat().st_size
            if actual_size != expected_size:
                raise RuntimeError(
                    f"Downloaded artifact key {key!r} for run {run_id!r} has "
                    f"{actual_size} bytes, expected {expected_size}"
                )
            etag = head.get("ETag")
            if etag is not None and not _md5_matches(tmp_path, str(etag)):
                raise RuntimeError(
                    f"Downloaded artifact key {key!r} for run {run_id!r} "
                    f"has ETag {etag!r}, which does not match the local bytes"
                )
            os.replace(tmp_path, dest)
        except Exception:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise
        return dest

    def _marked_checkpoints(self, run_id: str) -> list[tuple[float, Path]]:
        cache_dir = self._run_cache_dir(run_id)
        if not cache_dir.is_dir():
            return []
        marked: list[tuple[float, Path]] = []
        for checkpoint in cache_dir.glob("*.pt"):
            marker = self._marker_path(checkpoint)
            if marker.is_file():
                marked.append((marker.stat().st_mtime, checkpoint))
        return sorted(marked, key=lambda item: (item[0], item[1].name))

    def _cache_size(self, run_id: str) -> int:
        """Bytes of managed checkpoint data (``*.pt``) in the run cache.

        The retention budget accounts for checkpoint files only. Uploaded
        markers and abandoned temp/download debris are not checkpoint data,
        so they neither consume the budget nor cause pruning decisions to
        delete a good checkpoint. Unmarked ``*.pt`` files still count toward
        the budget; only marked files are eligible for deletion.
        """
        cache_dir = self._run_cache_dir(run_id)
        if not cache_dir.is_dir():
            return 0
        return sum(
            path.stat().st_size
            for path in cache_dir.glob("*.pt")
            if path.is_file()
        )

    def _prune_local_cache(
        self, run_id: str, experiment_id: str | None = None
    ) -> None:
        """Delete the oldest marked checkpoints while over the cache budget.

        Unmarked files may still be uploading and are never pruned. A single
        checkpoint larger than the whole budget is deleted only after
        ``head_object`` confirms its S3 object exists.
        """
        while self._cache_size(run_id) > self.local_cache_bytes:
            candidates = self._marked_checkpoints(run_id)
            if not candidates:
                return
            _, checkpoint = candidates[0]
            size = checkpoint.stat().st_size
            if size > self.local_cache_bytes:
                key = self._key(
                    experiment_id=experiment_id or self._experiment_id(run_id),
                    run_id=run_id,
                    name=checkpoint.name,
                )
                try:
                    self._client().head_object(Bucket=self._bucket, Key=key)
                except Exception:
                    # An unconfirmed object is never a licence to delete the
                    # only local copy.
                    logger.warning(
                        "Could not confirm S3 presence of %s; keeping it",
                        checkpoint,
                    )
                    return
            checkpoint.unlink()
            try:
                self._marker_path(checkpoint).unlink()
            except OSError:
                pass
            logger.info("Pruned local checkpoint %s", checkpoint)

    def save(
        self, *, state: Checkpoint, run_id: str, experiment_id: str
    ) -> str:
        local = self._local_checkpoint(run_id, state.epoch)
        key = self._key(
            experiment_id=experiment_id, run_id=run_id, name=local.name
        )
        self._write_checkpoint(state, local)
        size = self.get_filesize(local)
        self._upload(local, key=key, run_id=run_id)
        self._verify_uploaded(
            path=local, key=key, expected_size=size, run_id=run_id
        )
        self._mark_uploaded(local)
        logger.info(
            "Checkpoint uploaded to %s (%d bytes)", self._uri(key), size
        )
        self._prune_local_cache(run_id, experiment_id)
        return self._uri(key)

    def load(self, *, ref: CheckpointRef, map_location: torch.device) -> Checkpoint:
        local = self._local_checkpoint(ref.run_id, ref.epoch)
        # The marker is written only after S3 confirmed the upload, so an
        # unmarked local file is not authoritative for a resume.
        if not (local.is_file() and self._marker_path(local).is_file()):
            key = self._key(
                experiment_id=self._experiment_id(ref.run_id),
                run_id=ref.run_id,
                name=local.name,
            )
            try:
                self._download(key=key, dest=local, run_id=ref.run_id)
            except Exception as exc:
                if _is_missing_object(exc):
                    raise ArtifactNotFoundError(
                        f"Checkpoint not found for run {ref.run_id} at "
                        f"epoch {ref.epoch} (key {key!r})"
                    ) from exc
                raise
            self._mark_uploaded(local)
        raw = torch.load(local, map_location=map_location, weights_only=False)
        if not isinstance(raw, dict):
            raise TypeError(f"Checkpoint at {local} is not a dict")
        return Checkpoint(
            model=raw["model"],
            optimizer=raw.get("optimizer"),
            scheduler=raw.get("scheduler"),
            epoch=raw["epoch"],
            rng=raw.get("rng"),
        )

    def save_artifact(
        self,
        *,
        path: Path,
        name: str,
        run_id: str,
        experiment_id: str,
    ) -> str:
        key = self._key(experiment_id=experiment_id, run_id=run_id, name=name)
        cache_dir = self._run_cache_dir(run_id)
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(
            dir=cache_dir,
            prefix=f"{Path(name).stem}-",
            suffix=f"{Path(name).suffix}.tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(tmp_fd, "wb") as tmp_file:
                with path.open("rb") as source:
                    while chunk := source.read(1024 * 1024):
                        tmp_file.write(chunk)
            size = self.get_filesize(tmp_path)
            self._upload(tmp_path, key=key, run_id=run_id)
            self._verify_uploaded(
                path=tmp_path, key=key, expected_size=size, run_id=run_id
            )
        finally:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        logger.info("Artifact %r uploaded to %s", name, self._uri(key))
        return self._uri(key)

    def artifact_exists(
        self, *, name: str, run_id: str, experiment_id: str
    ) -> bool:
        key = self._key(
            experiment_id=experiment_id,
            run_id=run_id,
            name=name,
        )
        try:
            self._client().head_object(Bucket=self._bucket, Key=key)
        except Exception as exc:
            if _is_missing_object(exc):
                return False
            raise
        return True

    def download_artifact(
        self,
        *,
        name: str,
        run_id: str,
        experiment_id: str,
        dest: Path,
    ) -> Path:
        key = self._key(
            experiment_id=experiment_id,
            run_id=run_id,
            name=name,
        )
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / name
        try:
            return self._download(key=key, dest=target, run_id=run_id)
        except Exception as exc:
            if _is_missing_object(exc):
                raise ArtifactNotFoundError(
                    f"Artifact {name!r} not found for run {run_id} (key {key!r})"
                ) from exc
            raise
