"""S3 dataset staging manifest and transactional local cache behaviour.

Staging writes a manifest of remote identity and stages objects through
temporary files. A failed stage must not damage the previous complete cache;
a resume must download only missing or changed objects and clean up temporary
files left by an interrupted run.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from neurogen.data.datasets.staging import (
    StagingManifest,
    parse_byte_size,
    staging_root,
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
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects
        self.etags = {key: _md5(data) for key, data in objects.items()}
        self.response_etags: dict[str, str] = {}
        self.get_calls: list[str] = []
        self.failures: dict[str, list[BaseException]] = {}

    def list_objects_v2(
        self, *, Bucket: str, Prefix: str, ContinuationToken: str | None = None
    ) -> dict[str, object]:
        return {
            "Contents": [
                {
                    "Key": key,
                    "Size": len(data),
                    "ETag": f'"{self.etags[key]}"',
                    "LastModified": datetime(2024, 1, 1, tzinfo=timezone.utc),
                }
                for key, data in self.objects.items()
                if key.startswith(Prefix)
            ],
            "IsTruncated": False,
        }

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


def _backend(tmp_path: Path, fake: FakeS3, **tuning: object):
    return s3_module.S3SourceHandler(
        loc="s3://bucket/prefix",
        name="prefix",
        config={
            "endpoint_url": "https://objects.example.invalid",
            "staging_dir": str(tmp_path / "staging"),
            "client": fake,
            "max_workers": 1,
            **tuning,
        },
    )


def _resolve(handler: s3_module.S3SourceHandler) -> s3_module.S3SourceHandler:
    """Stage the handler once; re-staging means resolving a fresh handler."""
    handler.resolve()
    return handler


def _manifest(path: Path) -> dict[str, object]:
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


def test_parse_byte_size_units_and_plain_integers() -> None:
    assert parse_byte_size("10 GiB") == 10 * 1024**3
    assert parse_byte_size("10GiB") == 10 * 1024**3
    assert parse_byte_size("512 MiB") == 512 * 1024**2
    assert parse_byte_size("1024") == 1024
    assert parse_byte_size(42) == 42
    with pytest.raises(ValueError, match="negative|>= 0"):
        parse_byte_size(-1)
    with pytest.raises(ValueError, match="unknown byte size unit"):
        parse_byte_size("10 furlongs")


def test_staging_root_defaults_below_the_cache_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))

    root = staging_root(bucket="bucket", prefix="nested/prefix/")

    assert root == tmp_path / "cache" / "remote" / "bucket" / "nested" / "prefix"
    assert staging_root(
        bucket="bucket",
        prefix="p",
        staging_dir=tmp_path / "configured",
    ) == tmp_path / "configured" / "bucket" / "p"


def test_manifest_records_the_remote_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/nested/a.parquet": b"abc"})
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)

    source = _resolve(_backend(tmp_path, fake))

    raw = _manifest(source.resolve())
    assert raw["bucket"] == "bucket"
    assert raw["prefix"] == "prefix"
    assert raw["started_at"]
    assert raw["completed_at"]
    entry = raw["objects"][0]
    assert entry["bucket"] == "bucket"
    assert entry["key"] == "prefix/nested/a.parquet"
    assert entry["size"] == 3
    assert entry["etag"] == _md5(b"abc")
    assert entry["last_modified"]
    assert entry["staged_path"] == str(source.resolve() / "nested" / "a.parquet")
    assert entry["complete"] is True
    assert entry["started_at"]
    assert entry["completed_at"]


def test_disk_preflight_names_required_and_available_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"abc"})
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    monkeypatch.setattr(s3_module, "_available_bytes", lambda path: 100)
    backend = _backend(tmp_path, fake, disk_reserve="1 GiB")

    with pytest.raises(OSError) as exc_info:
        _resolve(backend)

    message = str(exc_info.value)
    assert "required 3 bytes" in message
    assert "available 100 bytes" in message
    assert fake.get_calls == []


def test_failed_stage_preserves_every_previous_file_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3(
        {"prefix/a.parquet": b"old-a", "prefix/b.parquet": b"old-b"}
    )
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake)
    first = _resolve(backend)
    manifest_before = (first.resolve() / "manifest.json").read_bytes()

    fake.objects["prefix/a.parquet"] = b"new-a"
    fake.etags["prefix/a.parquet"] = _md5(b"new-a")
    fake.objects["prefix/b.parquet"] = b"new-b"
    fake.etags["prefix/b.parquet"] = _md5(b"new-b")
    fake.failures["prefix/b.parquet"] = [OSError("connection reset")] * 10

    with pytest.raises(OSError):
        _resolve(_backend(tmp_path, fake))

    # Both object downloads happen before any rename, so the failed stage
    # leaves the entire previous complete cache untouched.
    assert (first.resolve() / "a.parquet").read_bytes() == b"old-a"
    assert (first.resolve() / "b.parquet").read_bytes() == b"old-b"
    assert (first.resolve() / "manifest.json").read_bytes() == manifest_before
    assert not list(first.resolve().rglob("*.part"))


def test_resume_downloads_only_the_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3(
        {"prefix/a.parquet": b"a", "prefix/b.parquet": b"b"}
    )
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake)
    first = _resolve(backend)
    (first.resolve() / "b.parquet").unlink()
    fake.get_calls.clear()

    second = _resolve(_backend(tmp_path, fake))

    assert fake.get_calls == ["prefix/b.parquet"]
    assert (second.resolve() / "b.parquet").read_bytes() == b"b"


def test_stage_cleans_stale_temp_and_deleted_remote_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3(
        {"prefix/a.parquet": b"a", "prefix/b.parquet": b"b"}
    )
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake)
    first = _resolve(backend)
    stale_part = first.resolve() / "a.parquet.part"
    stale_part.write_bytes(b"partial")

    del fake.objects["prefix/b.parquet"]
    second = _resolve(_backend(tmp_path, fake))

    assert not stale_part.exists()
    assert not (second.resolve() / "b.parquet").exists()
    assert [entry.key for entry in second.manifest.objects] == [
        "prefix/a.parquet"
    ]


def test_partial_manifest_resumes_from_its_complete_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"a"})
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake)
    first = _resolve(backend)

    # A previous partial manifest has one complete object and one incomplete
    # entry that has no file yet. The complete one must not be downloaded.
    raw = _manifest(first.resolve())
    partial = {
        **raw,
        "completed_at": None,
        "objects": [
            raw["objects"][0],
            {
                "bucket": "bucket",
                "key": "prefix/c.parquet",
                "size": 1,
                "etag": _md5(b"c"),
                "last_modified": None,
                "staged_path": str(first.resolve() / "c.parquet"),
                "complete": False,
                "started_at": None,
                "completed_at": None,
            },
        ],
    }
    StagingManifest.from_dict(partial).write(first.resolve() / "manifest.json")
    fake.objects["prefix/c.parquet"] = b"c"
    fake.etags["prefix/c.parquet"] = _md5(b"c")
    fake.get_calls.clear()

    second = _resolve(_backend(tmp_path, fake))

    assert fake.get_calls == ["prefix/c.parquet"]
    assert [entry.key for entry in second.manifest.objects] == [
        "prefix/a.parquet",
        "prefix/c.parquet",
    ]


def test_multipart_etag_is_accepted_and_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"multipart body"})
    multipart = f"{_md5(b'part-1')}-2"
    fake.etags["prefix/a.parquet"] = multipart
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake)

    source = _resolve(backend)
    assert source.manifest.objects[0].etag == multipart

    fake.objects["prefix/a.parquet"] = b"changed body"
    fake.response_etags["prefix/a.parquet"] = f"{_md5(b'other')}-2"
    with pytest.raises(RuntimeError, match="ETag"):
        _resolve(_backend(tmp_path, fake))


def test_downloaded_size_mismatch_aborts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3({"prefix/a.parquet": b"abc"})
    monkeypatch.setattr(s3_module, "_s3_client", lambda *args: fake)
    backend = _backend(tmp_path, fake)
    original = fake.get_object

    def wrong_length(*, Bucket: str, Key: str) -> dict[str, object]:
        response = original(Bucket=Bucket, Key=Key)
        response["ContentLength"] = 99
        return response

    fake.get_object = wrong_length  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="ContentLength"):
        _resolve(backend)
