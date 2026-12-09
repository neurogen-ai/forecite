"""S3 dataset source: listing, staging identity, and failure behaviour.

A fake object-store client exercises the transport without network access.
The tests pin deterministic key order, unchanged-object skipping, size/ETag
changes, missing objects, bounded transient retries, and the local resolver
that makes an ``s3://`` dataset location stage before construction.
"""

from __future__ import annotations

import errno
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pytest
from botocore import exceptions as botocore_exceptions

from neurogen.config.env import Env
from neurogen.data.sources import (
    S3SourceHandler,
    SourceConfigError,
    resolve_dataset_source,
)
from neurogen.data.sources import s3 as s3_module


class _Body:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    def read(self, size: int | None = None) -> bytes:
        if size is None:
            chunk = self._data[self._pos :]
            self._pos = len(self._data)
            return chunk
        chunk = self._data[self._pos : self._pos + size]
        self._pos += len(chunk)
        return chunk


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


class FakeS3:
    """Minimal S3 client with deterministic list and observable downloads."""

    def __init__(
        self,
        objects: dict[str, bytes],
        *,
        response_etags: dict[str, str] | None = None,
    ) -> None:
        self.objects = objects
        self.etags = {key: _md5(data) for key, data in objects.items()}
        self.response_etags = response_etags or {}
        self.get_calls: list[str] = []
        self.list_calls: list[str] = []
        self.failures: dict[str, list[BaseException]] = {}
        self.list_failures: list[BaseException] = []

    def list_objects_v2(
        self, *, Bucket: str, Prefix: str, ContinuationToken: str | None = None
    ) -> dict[str, object]:
        self.list_calls.append(Prefix)
        if self.list_failures:
            raise self.list_failures.pop(0)
        contents = [
            {
                "Key": key,
                "Size": len(data),
                "ETag": f'"{self.etags[key]}"',
                "LastModified": datetime(2024, 1, 1, tzinfo=timezone.utc),
            }
            for key, data in sorted(self.objects.items(), reverse=True)
            if key.startswith(Prefix)
        ]
        return {"Contents": contents, "IsTruncated": False}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        self.get_calls.append(Key)
        failures = self.failures.get(Key)
        if failures:
            raise failures.pop(0)
        data = self.objects[Key]
        return {
            "Body": _Body(data),
            "ContentLength": len(data),
            "ETag": f'"{self.response_etags.get(Key, self.etags[Key])}"',
        }


def _env(tmp_path: Path) -> Env:
    return Env(
        tracking_uri="sqlite:///mlflow.db",
        artifact_uri="mlflow://",
        source={
            "default": "local",
            "local": {"base_dir": str(tmp_path / "data")},
            "s3": {
                "endpoint_url": "https://objects.example.invalid",
                "region": "auto",
                "path_style": True,
                "staging_dir": str(tmp_path / "staging"),
            },
            "modal": {"volume": "test-volume"},
        },
    )


def _backend(
    tmp_path: Path, fake: FakeS3, **tuning: object
) -> s3_module.S3SourceHandler:
    return s3_module.S3SourceHandler(
        loc="s3://bucket/prefix",
        name="prefix",
        config={
            "endpoint_url": "https://objects.example.invalid",
            "staging_dir": str(tmp_path / "staging"),
            "client": fake,
            **tuning,
        },
    )


def _resolve(handler: s3_module.S3SourceHandler) -> s3_module.S3SourceHandler:
    handler.resolve()
    return handler


def test_s3_handler_takes_constructor_tuning(tmp_path: Path) -> None:
    backend = s3_module.S3SourceHandler(
        loc="s3://bucket/prefix",
        name="prefix",
        config={
            "endpoint_url": "https://objects.example.invalid",
            "region": "auto",
            "path_style": False,
            "staging_dir": str(tmp_path / "staging"),
            "max_workers": 2,
            "retries": 1,
            "disk_reserve": "1 MiB",
        },
    )

    assert backend.backend == "s3"
    assert backend.config.region == "auto"
    assert backend.config.path_style is False
    assert backend.config.max_workers == 2
    assert backend.config.retries == 1
    assert backend.config.disk_reserve == 1024**2


def test_s3_handler_requires_transport_endpoint() -> None:
    with pytest.raises(SourceConfigError) as exc_info:
        s3_module.S3SourceHandler(
            loc="s3://bucket/prefix",
            name="prefix",
            config={},
        )

    message = str(exc_info.value)
    assert "[source.s3]" in message
    assert "endpoint_url" in message


def test_listing_is_sorted_and_includes_nested_prefixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = {
        "prefix/z.parquet": b"z",
        "prefix/nested/a.parquet": b"a",
        "prefix/README.txt": b"ignored",
        "other.parquet": b"outside prefix",
    }
    fake = FakeS3(objects)
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake, max_workers=1)

    source = _resolve(backend)

    assert isinstance(source, S3SourceHandler)
    assert [entry.key for entry in source.manifest.objects] == [
        "prefix/nested/a.parquet",
        "prefix/z.parquet",
    ]
    assert (source.resolve() / "nested" / "a.parquet").read_bytes() == b"a"
    assert (source.resolve() / "z.parquet").read_bytes() == b"z"
    assert source.backend == "s3"


def test_staging_logs_the_download_plan_and_available_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _RecordingLogger:
        def __init__(self) -> None:
            self.infos: list[str] = []
            self.warnings: list[str] = []

        def info(self, message: str, *args: object) -> None:
            self.infos.append(message % args)

        def warning(self, message: str, *args: object) -> None:
            self.warnings.append(message % args)

    fake = FakeS3({"prefix/a.parquet": b"a"})
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    recording = _RecordingLogger()
    monkeypatch.setattr(s3_module, "logger", recording)

    _resolve(_backend(tmp_path, fake))

    logs = "\n".join(recording.infos)
    assert "Listing s3://bucket/prefix for parquet objects" in logs
    assert "Found 1 parquet object(s)" in logs
    assert "S3 staging plan: download 1 object(s)" in logs
    assert "available disk" in logs
    assert "Starting S3 download: 1 object(s)" in logs
    assert "Downloading s3://bucket/prefix/a.parquet" in logs
    assert "Downloaded s3://bucket/prefix/a.parquet" in logs


def test_downloads_are_renamed_from_temporary_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"a"})
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake)
    replacements: list[tuple[str, str]] = []
    original = s3_module.os.replace

    def tracking_replace(src: object, dst: object) -> None:
        replacements.append((str(src), str(dst)))
        original(src, dst)

    monkeypatch.setattr(s3_module.os, "replace", tracking_replace)

    source = _resolve(backend)

    part_replaces = [
        (src, dst) for src, dst in replacements if src.endswith(".part")
    ]
    assert part_replaces == [
        (
            str(source.resolve() / "a.parquet.part"),
            str(source.resolve() / "a.parquet"),
        )
    ]
    assert (source.resolve() / "a.parquet").read_bytes() == b"a"


def test_unchanged_objects_are_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"same bytes"})
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake)

    first = _resolve(backend)
    second = _resolve(backend)

    assert fake.get_calls == ["prefix/a.parquet"]
    assert first.manifest.identities() == second.manifest.identities()


def test_changed_etag_invalidates_and_redownloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"one"})
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake)

    first = _resolve(backend)
    fake.objects["prefix/a.parquet"] = b"two"
    fake.etags["prefix/a.parquet"] = _md5(b"two")
    second = _resolve(_backend(tmp_path, fake))

    assert fake.get_calls == ["prefix/a.parquet", "prefix/a.parquet"]
    assert (
        first.manifest.objects[0].etag != second.manifest.objects[0].etag
    )
    assert (second.resolve() / "a.parquet").read_bytes() == b"two"


def test_changed_size_invalidates_and_redownloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"one"})
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake)

    first = _resolve(backend)
    fake.objects["prefix/a.parquet"] = b"longer"
    fake.etags["prefix/a.parquet"] = _md5(b"longer")
    second = _resolve(_backend(tmp_path, fake))

    assert fake.get_calls == ["prefix/a.parquet", "prefix/a.parquet"]
    assert first.manifest.objects[0].size != second.manifest.objects[0].size


def test_missing_object_fails_with_its_s3_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"a", "prefix/b.parquet": b"b"})
    fake.failures["prefix/b.parquet"] = [FileNotFoundError("gone")]
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake, max_workers=1, retries=3)

    with pytest.raises(FileNotFoundError, match="prefix/b.parquet"):
        _resolve(backend)


_TRANSPORT_ERRORS = [
    pytest.param(
        lambda: botocore_exceptions.EndpointConnectionError(
            endpoint_url="https://objects.example.invalid"
        ),
        id="endpoint-connection",
    ),
    pytest.param(
        lambda: botocore_exceptions.ConnectionClosedError(
            endpoint_url="https://objects.example.invalid"
        ),
        id="connection-closed",
    ),
    pytest.param(
        lambda: botocore_exceptions.IncompleteReadError(
            actual_bytes=1, expected_bytes=2
        ),
        id="incomplete-read",
    ),
    pytest.param(
        lambda: botocore_exceptions.ReadTimeoutError(
            endpoint_url="https://objects.example.invalid"
        ),
        id="read-timeout",
    ),
    pytest.param(
        lambda: botocore_exceptions.ConnectTimeoutError(
            endpoint_url="https://objects.example.invalid"
        ),
        id="connect-timeout",
    ),
]


@pytest.mark.parametrize("make_error", _TRANSPORT_ERRORS)
def test_botocore_transport_listing_errors_retry_with_configured_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_error
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"a"})
    fake.list_failures = [make_error(), make_error()]
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake, retries=2)

    source = _resolve(backend)

    assert (source.resolve() / "a.parquet").read_bytes() == b"a"
    assert len(fake.list_calls) == 3


@pytest.mark.parametrize("make_error", _TRANSPORT_ERRORS)
def test_botocore_transport_download_errors_retry_with_configured_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_error
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"a"})
    fake.failures["prefix/a.parquet"] = [make_error(), make_error()]
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake, retries=2)

    source = _resolve(backend)

    assert (source.resolve() / "a.parquet").read_bytes() == b"a"
    assert len(fake.get_calls) == 3


def test_exhausted_botocore_retries_reraise_the_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = botocore_exceptions.EndpointConnectionError(
        endpoint_url="https://objects.example.invalid"
    )
    fake = FakeS3({"prefix/a.parquet": b"a"})
    fake.failures["prefix/a.parquet"] = [error] * 3
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake, retries=2)

    with pytest.raises(type(error)) as exc_info:
        _resolve(backend)

    assert exc_info.value is error
    assert len(fake.get_calls) == 3


def test_access_denied_client_error_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = botocore_exceptions.ClientError(
        {
            "Error": {"Code": "AccessDenied", "Message": "denied"},
            "ResponseMetadata": {"HTTPStatusCode": 403},
        },
        "ListObjectsV2",
    )
    fake = FakeS3({"prefix/a.parquet": b"a"})
    fake.list_failures = [error]
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake, retries=3)

    with pytest.raises(botocore_exceptions.ClientError) as exc_info:
        _resolve(backend)

    assert exc_info.value is error
    assert len(fake.list_calls) == 1


def test_local_disk_full_error_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = OSError(errno.ENOSPC, "No space left on device")
    fake = FakeS3({"prefix/a.parquet": b"a"})
    fake.failures["prefix/a.parquet"] = [error]
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake, retries=3)

    with pytest.raises(OSError) as exc_info:
        _resolve(backend)

    assert exc_info.value is error
    assert len(fake.get_calls) == 1


def test_transient_download_errors_retry_then_succeed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"a"})
    fake.failures["prefix/a.parquet"] = [
        OSError("connection reset"),
        OSError("connection reset"),
    ]
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake, retries=2)

    source = _resolve(backend)

    assert (source.resolve() / "a.parquet").read_bytes() == b"a"
    assert len(fake.get_calls) == 3


def test_transient_download_errors_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"a"})
    fake.failures["prefix/a.parquet"] = [OSError("down")] * 10
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake, retries=2)

    with pytest.raises(OSError, match="down"):
        _resolve(backend)

    assert len(fake.get_calls) == 3


def test_download_etag_mismatch_aborts_and_keeps_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"old"})
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake)

    first = _resolve(backend)
    old_manifest = (first.resolve() / "manifest.json").read_text(encoding="utf-8")

    fake.objects["prefix/a.parquet"] = b"new"
    fake.etags["prefix/a.parquet"] = _md5(b"new")
    fake.response_etags["prefix/a.parquet"] = _md5(b"different")
    with pytest.raises(RuntimeError, match="ETag"):
        _resolve(_backend(tmp_path, fake))

    assert (first.resolve() / "a.parquet").read_bytes() == b"old"
    assert (first.resolve() / "manifest.json").read_text(
        encoding="utf-8"
    ) == old_manifest


def test_resolver_stages_s3_but_keeps_bare_and_local_names_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_root = tmp_path / "data"
    (local_root / "bare").mkdir(parents=True)
    (local_root / "named").mkdir()
    fake = FakeS3({"prefix/a.parquet": b"a"})
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    env = _env(tmp_path)

    staged = resolve_dataset_source("s3://bucket/prefix", env)
    bare = resolve_dataset_source("bare", env)
    named = resolve_dataset_source("local:named", env)

    assert isinstance(staged, S3SourceHandler)
    assert staged.resolve().is_dir()
    assert bare.resolve() == local_root / "bare"
    assert named.resolve() == local_root / "named"


def test_resolver_scheme_wins_over_a_modal_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"a"})
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    env = _env(tmp_path)
    env.source["default"] = "modal"

    bare = resolve_dataset_source("bare", env)
    explicit_local = resolve_dataset_source("local:bare", env)
    staged = resolve_dataset_source("s3://bucket/prefix", env)

    assert bare.backend == "modal"
    assert explicit_local.backend == "local"
    assert isinstance(staged, S3SourceHandler)


def test_resolver_selects_a_named_split_under_the_staged_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3(
        {
            "prefix/train/a.parquet": b"train",
            "prefix/val/a.parquet": b"val",
        }
    )
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    env = _env(tmp_path)

    train = resolve_dataset_source(
        "s3://bucket/prefix", env, dataset="train"
    )
    val = resolve_dataset_source("s3://bucket/prefix", env, dataset="val")

    assert isinstance(train, S3SourceHandler)
    assert train.resolve() == tmp_path / "staging" / "bucket" / "prefix" / "train"
    assert val.resolve() == tmp_path / "staging" / "bucket" / "prefix" / "val"


def test_nested_keys_keep_their_relative_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/nested/a.parquet": b"x"})
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    source = _resolve(_backend(tmp_path, fake))

    assert source.resolve() / "nested" / "a.parquet" == (
        source.manifest.objects[0].staged_path
    )
