"""Remote-aware ``cache`` app behaviour over a fake S3 source.

The cache app reports the staged source identity recorded by the dataset IPC
manifest, stages before building, and removes staged files with the named
cache. Remote objects are never deleted.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from neurogen.apps.cache import app
from neurogen.data.datasets.ipc_cache import (
    EXPERIMENT_ENV_VAR,
    describe_cache,
    hot_path,
    staging_dirs,
)
from neurogen.data.datasets.staging import StagingManifest
from neurogen.data.datasets.text_sequence_dataset import (
    TextSequenceDataset,
    TextSequenceDatasetConfig,
)
from neurogen.data.sources import s3 as s3_module

runner = CliRunner()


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


class FakeS3:
    """Minimal S3 client whose delete calls fail the test when touched."""

    def __init__(
        self, objects: dict[str, bytes], *, list_error: BaseException | None = None
    ) -> None:
        self.objects = objects
        self.etags = {
            key: hashlib.md5(data).hexdigest() for key, data in objects.items()
        }
        self.list_error = list_error
        self.delete_calls: list[dict[str, object]] = []

    def list_objects_v2(
        self, *, Bucket: str, Prefix: str, ContinuationToken: str | None = None
    ) -> dict[str, object]:
        if self.list_error is not None:
            raise self.list_error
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
        data = self.objects[Key]
        return {
            "Body": _Body(data),
            "ContentLength": len(data),
            "ETag": f'"{self.etags[Key]}"',
        }

    def delete_object(self, **kwargs: object) -> None:
        self.delete_calls.append(kwargs)
        raise AssertionError("cache remove must never delete remote objects")

    def delete_objects(self, **kwargs: object) -> None:
        self.delete_calls.append(kwargs)
        raise AssertionError("cache remove must never delete remote objects")


def _parquet_bytes(rows: list[dict[str, object]]) -> bytes:
    buffer = io.BytesIO()
    pl.DataFrame(rows).write_parquet(buffer)
    return buffer.getvalue()


def _config(name: str) -> TextSequenceDatasetConfig:
    return TextSequenceDatasetConfig(
        loc="unused",
        x=["text_bytes"],
        id_col="id",
        max_len=8,
        pad_token_id=0,
        name=name,
        time_col=None,
        pad=True,
        truncate=True,
    )


def _backend(
    tmp_path: Path,
    fake: FakeS3,
    *,
    staging: str = "staging",
    loc: str = "s3://bucket/prefix",
) -> s3_module.S3SourceHandler:
    _, _, prefix = loc.removeprefix("s3://").partition("/")
    return s3_module.S3SourceHandler(
        loc=loc,
        name=prefix,
        config={
            "endpoint_url": "https://objects.example.invalid",
            "staging_dir": str(tmp_path / staging),
            "client": fake,
            "max_workers": 1,
        },
    )


def _stage(
    tmp_path: Path,
    fake: FakeS3,
    *,
    name: str,
    loc: str = "s3://bucket/prefix",
    staging: str = "staging",
    experiment: str | None = None,
) -> Path:
    previous = os.environ.get(EXPERIMENT_ENV_VAR)
    if experiment is not None:
        os.environ[EXPERIMENT_ENV_VAR] = experiment
    try:
        source = _backend(tmp_path, fake, staging=staging, loc=loc)
        source.resolve()
        TextSequenceDataset(config=_config(name), source=source)
        return source.resolve()
    finally:
        if previous is None:
            os.environ.pop(EXPERIMENT_ENV_VAR, None)
        else:
            os.environ[EXPERIMENT_ENV_VAR] = previous


@pytest.fixture
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "cache"
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(root))
    return root


@pytest.fixture
def remote_objects() -> dict[str, bytes]:
    return {
        "prefix/part.0.parquet": _parquet_bytes(
            [{"id": 0, "text_bytes": [b"a", b"b"]}]
        ),
        "prefix/part.1.parquet": _parquet_bytes(
            [{"id": 1, "text_bytes": [b"c", b"d"]}]
        ),
    }


def test_list_reports_remote_identity_staged_size_and_object_count(
    tmp_path: Path,
    cache_dir: Path,
    remote_objects: dict[str, bytes],
) -> None:
    fake = FakeS3(remote_objects)
    _stage(tmp_path, fake, name="train")

    result = runner.invoke(app, ["list", "--json"], obj={})

    assert result.exit_code == 0, result.output
    entry = json.loads(result.output)["caches"][0]
    assert entry["remote_source"] == {"bucket": "bucket", "prefix": "prefix"}
    assert entry["object_count"] == 2
    assert entry["staged_size"] == sum(len(data) for data in remote_objects.values())

    table = runner.invoke(app, ["list"], obj={})
    assert table.exit_code == 0, table.output
    assert "s3://bucket/prefix" in table.output
    assert str(entry["staged_size"]) in table.output
    assert str(entry["object_count"]) in table.output


def test_staging_lookup_reads_each_manifest_directory_once(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging_root = tmp_path / "staging" / "bucket" / "prefix"
    files: list[Path] = []
    # The first source entry is deepest so discovery has to probe both nested
    # directories before finding the staging root; the rest must reuse it.
    for index in range(40):
        depth = 2 if index == 0 else index % 3
        directory = staging_root
        for level in range(depth):
            directory = directory / f"nested-{level}"
        directory.mkdir(parents=True, exist_ok=True)
        file = directory / f"part-{index}.parquet"
        file.write_bytes(b"x")
        files.append(file)
    StagingManifest(
        bucket="bucket", prefix="prefix", started_at="2024-01-01T00:00:00Z"
    ).write(staging_root / "manifest.json")

    cache = hot_path("remote")
    cache.mkdir(parents=True)
    (cache / "manifest.json").write_text(
        json.dumps(
            {
                "name": "remote",
                "experiment": None,
                "source": [
                    [str(file), 1, "etag:etag-0"] for file in files
                ],
            }
        ),
        encoding="utf-8",
    )

    original_read = StagingManifest.read
    reads: list[Path] = []

    def counting_read(cls: type[StagingManifest], path: Path) -> StagingManifest | None:
        reads.append(path)
        return original_read(path)

    monkeypatch.setattr(StagingManifest, "read", classmethod(counting_read))

    described = describe_cache(cache)
    assert described["remote_source"] == {
        "bucket": "bucket",
        "prefix": "prefix",
    }
    assert described["object_count"] == len(files)
    assert len(reads) <= 4  # one distinct staging dir plus its probe path
    assert len(reads) < len(files)

    reads.clear()
    assert staging_dirs(cache) == [staging_root]
    assert len(reads) <= 4
    assert len(reads) < len(files)


def test_local_only_cache_keeps_existing_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
    from neurogen.data.datasets.ipc_cache import load_or_build

    load_or_build(
        name="train",
        columns=["x"],
        build=lambda: {"x": pl.LazyFrame({"v": [1, 2, 3]})},
        manifest={"name": "train", "experiment": None},
        auto_remove=False,
    )

    result = runner.invoke(app, ["list", "--json"], obj={})

    assert result.exit_code == 0, result.output
    entry = json.loads(result.output)["caches"][0]
    assert set(entry) == {
        "name",
        "path",
        "experiment",
        "rows",
        "size",
        "written_at",
        "last_read",
    }


def test_build_stages_the_remote_source_then_writes_the_ipc_cache(
    tmp_path: Path,
    cache_dir: Path,
    remote_objects: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeS3(remote_objects)

    def fake_load_experiment(stem: str, runtime: object, *, env: object) -> object:
        _stage(tmp_path, fake, name="train")
        return object()

    monkeypatch.setattr(
        "neurogen.config.loader.load_experiment", fake_load_experiment
    )
    monkeypatch.setattr("neurogen.config.env.load_env", lambda: object())
    monkeypatch.setattr(
        "neurogen.training.pipeline._common.build_run_context", lambda **kw: object()
    )

    result = runner.invoke(app, ["build"], obj={"experiment_name": "rhae"})

    assert result.exit_code == 0, result.output
    assert hot_path("train").is_dir()
    staged_manifest = tmp_path / "staging" / "bucket" / "prefix" / "manifest.json"
    assert staged_manifest.is_file()
    assert fake.delete_calls == []


def test_build_staging_failure_surfaces_before_any_ipc_cache(
    tmp_path: Path,
    cache_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeS3(
        {"prefix/part.0.parquet": _parquet_bytes([{"id": 0, "text_bytes": [b"a"]}])},
        list_error=OSError("object store unavailable"),
    )

    def fake_load_experiment(stem: str, runtime: object, *, env: object) -> object:
        _stage(tmp_path, fake, name="train")
        return object()

    monkeypatch.setattr(
        "neurogen.config.loader.load_experiment", fake_load_experiment
    )
    monkeypatch.setattr("neurogen.config.env.load_env", lambda: object())
    monkeypatch.setattr(
        "neurogen.training.pipeline._common.build_run_context", lambda **kw: object()
    )

    result = runner.invoke(app, ["build"], obj={"experiment_name": "rhae"})

    assert result.exit_code != 0
    assert "object store unavailable" in str(result.exception)
    assert not hot_path("train").exists()


def test_build_with_an_unchanged_etag_still_hits_the_ipc_cache(
    tmp_path: Path,
    cache_dir: Path,
    remote_objects: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeS3(remote_objects)

    def fake_load_experiment(stem: str, runtime: object, *, env: object) -> object:
        _stage(tmp_path, fake, name="train")
        return object()

    monkeypatch.setattr(
        "neurogen.config.loader.load_experiment", fake_load_experiment
    )
    monkeypatch.setattr("neurogen.config.env.load_env", lambda: object())
    monkeypatch.setattr(
        "neurogen.training.pipeline._common.build_run_context", lambda **kw: object()
    )

    first = runner.invoke(app, ["build"], obj={"experiment_name": "rhae"})
    assert first.exit_code == 0, first.output
    part = hot_path("train") / "x.ipc"
    built_at = part.stat().st_mtime_ns

    # A re-download of unchanged bytes changes the staged mtime. The remote
    # ETag in the manifest still identifies the same object, so the IPC cache
    # must stay hot.
    staged = tmp_path / "staging" / "bucket" / "prefix" / "part.0.parquet"
    stat = staged.stat()
    os.utime(staged, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    second = runner.invoke(app, ["build"], obj={"experiment_name": "rhae"})
    assert second.exit_code == 0, second.output
    assert part.stat().st_mtime_ns == built_at


def test_remove_deletes_only_the_named_cache_staging(
    tmp_path: Path,
    cache_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeS3(
        {
            "one/part.0.parquet": _parquet_bytes(
                [{"id": 0, "text_bytes": [b"a"]}]
            ),
            "two/part.0.parquet": _parquet_bytes(
                [{"id": 1, "text_bytes": [b"b"]}]
            ),
        }
    )
    train_staging = _stage(
        tmp_path, fake, name="train", loc="s3://bucket/one", staging="staging-one"
    )
    val_staging = _stage(
        tmp_path, fake, name="val", loc="s3://bucket/two", staging="staging-two"
    )

    result = runner.invoke(app, ["remove", "--name", "train", "--yes"], obj={})

    assert result.exit_code == 0, result.output
    assert not hot_path("train").exists()
    assert hot_path("val").is_dir()
    assert not train_staging.exists()
    assert val_staging.is_dir()
    assert fake.delete_calls == []

    listed = runner.invoke(app, ["list", "--json"], obj={})
    payload = json.loads(listed.output)
    assert [entry["name"] for entry in payload["caches"]] == ["val"]
    assert payload["caches"][0]["remote_source"] == {
        "bucket": "bucket",
        "prefix": "two",
    }


def test_remove_by_experiment_and_all_cleans_the_selected_staging(
    tmp_path: Path,
    cache_dir: Path,
) -> None:
    fake = FakeS3(
        {
            "one/part.0.parquet": _parquet_bytes(
                [{"id": 0, "text_bytes": [b"a"]}]
            ),
            "two/part.0.parquet": _parquet_bytes(
                [{"id": 1, "text_bytes": [b"b"]}]
            ),
            "three/part.0.parquet": _parquet_bytes(
                [{"id": 2, "text_bytes": [b"c"]}]
            ),
        }
    )
    train = _stage(
        tmp_path,
        fake,
        name="train",
        loc="s3://bucket/one",
        staging="staging-one",
        experiment="exp-a",
    )
    val = _stage(
        tmp_path,
        fake,
        name="val",
        loc="s3://bucket/two",
        staging="staging-two",
        experiment="exp-a",
    )
    other = _stage(
        tmp_path,
        fake,
        name="other",
        loc="s3://bucket/three",
        staging="staging-three",
        experiment="exp-b",
    )

    by_experiment = runner.invoke(
        app, ["remove", "--experiment", "exp-a", "--yes"], obj={}
    )

    assert by_experiment.exit_code == 0, by_experiment.output
    assert not hot_path("train").exists()
    assert not hot_path("val").exists()
    assert hot_path("other").is_dir()
    assert not train.exists()
    assert not val.exists()
    assert other.is_dir()

    remove_all = runner.invoke(app, ["remove", "--all", "--yes"], obj={})

    assert remove_all.exit_code == 0, remove_all.output
    assert not hot_path("other").exists()
    assert not other.exists()
    assert fake.delete_calls == []


def test_remove_keeps_shared_staging_while_another_cache_uses_it(
    tmp_path: Path,
    cache_dir: Path,
    remote_objects: dict[str, bytes],
) -> None:
    fake = FakeS3(remote_objects)
    staging = _stage(tmp_path, fake, name="train")
    _stage(tmp_path, fake, name="val")

    result = runner.invoke(app, ["remove", "--name", "train", "--yes"], obj={})

    assert result.exit_code == 0, result.output
    assert not hot_path("train").exists()
    assert hot_path("val").is_dir()
    assert staging.is_dir()


def test_remove_dry_run_keeps_remote_staging(
    tmp_path: Path,
    cache_dir: Path,
    remote_objects: dict[str, bytes],
) -> None:
    fake = FakeS3(remote_objects)
    staging = _stage(tmp_path, fake, name="train")

    result = runner.invoke(
        app, ["remove", "--name", "train", "--dry-run"], obj={}
    )

    assert result.exit_code == 0, result.output
    assert "would remove 1 cache(s) and 1 staged source(s)" in result.output
    assert hot_path("train").is_dir()
    assert staging.is_dir()
    assert fake.delete_calls == []
