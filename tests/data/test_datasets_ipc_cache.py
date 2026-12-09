"""Dataset IPC cache and S3 staging-manifest suite.

Covers the cache fingerprint (``config_manifest``/``source_stamp``), the
shared-cache INFO logging contract, the staging manifest identity, and
transactional staging: downloads land in temporary files and only replace the
previous complete cache after every object validates.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator, Mapping
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from neurogen.data.datasets.ipc_cache import (
    EXPERIMENT_ENV_VAR,
    config_manifest,
    describe_cache,
    hot_path,
    load_or_build,
    source_stamp,
    staging_dirs,
)
from neurogen.data.datasets.staging import (
    StagingManifest,
    parse_byte_size,
    staging_root,
)
from neurogen.data.datasets.text_sequence_dataset import TextSequenceDatasetConfig
from neurogen.data.sources import s3 as s3_module
from tests.support.sources_fakes import FakeS3, md5

LOGGER_NAME = "neurogen.data.datasets.ipc_cache"
MANIFEST: dict[str, object] = {"window": [2000, 2001], "columns": ["x"]}
SIZE = re.compile(r"\bsize=([0-9.]+) ([KMGT]?i?B)\b")
UNITS = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3, "TiB": 1024**4}


def _text_config(**overrides: object) -> TextSequenceDatasetConfig:
    base: dict[str, object] = {
        "loc": "source",
        "x": ["a"],
        "max_len": 8,
        "pad_token_id": 0,
        "name": "train",
        "auto_remove": False,
    }
    base.update(overrides)
    return TextSequenceDatasetConfig(**base)  # type: ignore[arg-type]


def _s3_handler(tmp_path: Path, fake: FakeS3, **tuning: object):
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
    handler.resolve()
    return handler


def _manifest(path: Path) -> dict[str, object]:
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


def _frames() -> Mapping[str, pl.LazyFrame]:
    return {"x": pl.LazyFrame({"value": [1, 2, 3]})}


def _load(
    *,
    manifest: Mapping[str, object] = MANIFEST,
    auto_remove: bool = False,
) -> dict[str, pl.DataFrame]:
    return load_or_build(
        name="demo",
        columns=["x"],
        build=_frames,
        manifest=manifest,
        auto_remove=auto_remove,
    )


@pytest.fixture
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "cache"
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(root))
    return root


@pytest.fixture
def capture(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """Capture the module logger's records.

    ``setup_logger`` sets ``propagate = False``, so pytest's root handler never
    sees these records; attach the caplog handler to the module logger itself.
    """
    logger = logging.getLogger(LOGGER_NAME)
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        logger.addHandler(caplog.handler)
        try:
            yield caplog
        finally:
            logger.removeHandler(caplog.handler)


def _messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOGGER_NAME]


def _only(caplog: pytest.LogCaptureFixture, event: str) -> str:
    matches = [m for m in _messages(caplog) if event in m]
    assert len(matches) == 1, f"expected one {event!r} log line, got {matches}"
    return matches[0]


def _logged_bytes(message: str) -> float:
    match = SIZE.search(message)
    assert match, f"no size= field in {message!r}"
    return float(match.group(1)) * UNITS[match.group(2)]


def _cache_bytes() -> int:
    return sum(f.stat().st_size for f in hot_path("demo").rglob("*") if f.is_file())


class TestConfigManifest:
    def test_filter_fingerprint_is_stable_and_experiment_comes_from_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(EXPERIMENT_ENV_VAR, "exp-a")
        predicate = pl.col("a") > 1
        config = _text_config(filter=predicate)

        manifest = config_manifest(config, extra={"name": "train"})

        assert manifest["filter"] == str(predicate)
        assert isinstance(manifest["filter"], str)
        assert " at 0x" not in manifest["filter"]
        assert manifest["experiment"] == "exp-a"
        assert manifest["name"] == "train"

        monkeypatch.delenv(EXPERIMENT_ENV_VAR, raising=False)
        assert config_manifest(config)["experiment"] is None

    def test_equal_filters_fingerprint_identically_across_objects(self) -> None:
        # ``repr(pl.Expr)`` embeds the object's heap address, so two equal
        # predicates built independently used to fingerprint differently and
        # invalidate the cache on every run; ``str`` must not.
        first = config_manifest(_text_config(filter=pl.col("a") > 1))
        second = config_manifest(_text_config(filter=pl.col("a") > 1))

        assert first["filter"] == second["filter"]
        assert " at 0x" not in first["filter"]

    def test_experiment_metadata_does_not_invalidate_the_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
        calls = 0

        def build() -> dict[str, pl.LazyFrame]:
            nonlocal calls
            calls += 1
            return {"x": pl.LazyFrame({"v": [1, 2, 3]})}

        def load(experiment: str) -> None:
            monkeypatch.setenv(EXPERIMENT_ENV_VAR, experiment)
            load_or_build(
                name="train",
                columns=["x"],
                build=build,
                manifest=config_manifest(_text_config()),
                auto_remove=False,
            )

        load("exp-a")
        assert calls == 1

        # The same dataset config in another experiment file reuses the frame.
        # The experiment stays in the manifest as metadata for cache list/remove.
        load("exp-b")
        assert calls == 1
        manifest = json.loads(
            (hot_path("train") / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest["experiment"] == "exp-a"

    def test_cache_shaping_field_misses_but_post_cache_field_hits(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
        calls = 0

        def build() -> dict[str, pl.LazyFrame]:
            nonlocal calls
            calls += 1
            return {"x": pl.LazyFrame({"v": [1, 2, 3]})}

        def load(config: TextSequenceDatasetConfig) -> None:
            load_or_build(
                name="train",
                columns=["x"],
                build=build,
                manifest=config_manifest(config),
                auto_remove=False,
            )

        load(_text_config())
        assert calls == 1

        load(_text_config())
        assert calls == 1

        # A post-cache field (pad_token_id) does not shape the frame: still a hit.
        load(_text_config(pad_token_id=1))
        assert calls == 1

        # A cache-shaping field (the selected source column) forces a rebuild.
        load(_text_config(x=["b"]))
        assert calls == 2

    def test_remote_identity_ignores_mtime_and_tracks_the_etag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
        staged = tmp_path / "staged" / "part.0.parquet"
        staged.parent.mkdir(parents=True)
        staged.write_bytes(b"rows")
        calls = 0

        def build() -> dict[str, pl.LazyFrame]:
            nonlocal calls
            calls += 1
            return {"x": pl.LazyFrame({"v": [1, 2, 3]})}

        def load(etag: str) -> None:
            stamp = source_stamp(
                [staged], remote_identity={staged: {"size": 4, "etag": etag}}
            )
            load_or_build(
                name="remote",
                columns=["x"],
                build=build,
                manifest=config_manifest(_text_config(), extra={"source": stamp}),
                auto_remove=False,
            )

        load("etag-1")
        assert calls == 1

        # Re-downloading unchanged bytes changes the staged file mtime; the
        # remote identity must keep the cache hot.
        staged.write_bytes(b"rows")
        load("etag-1")
        assert calls == 1

        load("etag-2")
        assert calls == 2


class TestSharedCacheLogging:
    def test_create_logs_rows_and_size(
        self, cache_dir: Path, capture: pytest.LogCaptureFixture
    ) -> None:
        loaded = _load()

        assert len(loaded["x"]) == 3
        message = _only(capture, "cache created")
        assert "rows=3" in message
        assert "parts={'x': 3}" in message
        assert "written_at=unknown" not in message
        assert _logged_bytes(message) > 0
        assert abs(_logged_bytes(message) - _cache_bytes()) < 1024

    def test_hit_logs_previous_last_read(
        self, cache_dir: Path, capture: pytest.LogCaptureFixture
    ) -> None:
        _load()
        capture.clear()
        calls = 0

        def build() -> Mapping[str, pl.LazyFrame]:
            nonlocal calls
            calls += 1
            return _frames()

        load_or_build(
            name="demo",
            columns=["x"],
            build=build,
            manifest=MANIFEST,
            auto_remove=False,
        )

        assert calls == 0, "a hit must not rebuild"
        message = _only(capture, "cache hit")
        assert "rows=3" in message
        assert "parts={'x': 3}" in message
        assert "written_at=unknown" not in message
        assert "last_read=never" not in message
        assert "last_read=2" in message  # ISO-8601 year 2xxx

        # The sidecar is advisory: removing it neither forces a rebuild nor a miss.
        (hot_path("demo") / "last_read.txt").unlink()
        capture.clear()
        _load()
        assert "last_read=never" in _only(capture, "cache hit")

    def test_auto_remove_logs_delete(
        self, cache_dir: Path, capture: pytest.LogCaptureFixture
    ) -> None:
        _load()
        capture.clear()

        _load(auto_remove=True)

        message = _only(capture, "cache deleted")
        assert "auto_remove" in message
        assert "rows=3" in message
        assert "parts={'x': 3}" in message
        assert _logged_bytes(message) > 0
        assert "written_at=unknown" not in message
        assert "cache created" in "\n".join(_messages(capture))

    def test_changed_manifest_logs_stale_delete(
        self, cache_dir: Path, capture: pytest.LogCaptureFixture
    ) -> None:
        _load()
        capture.clear()

        _load(manifest={**MANIFEST, "window": [2000, 2002]})

        message = _only(capture, "cache deleted")
        assert "stale" in message
        assert "rows=3" in message
        assert "cache created" in "\n".join(_messages(capture))
        assert "cache hit" not in "\n".join(_messages(capture))

    def test_incomplete_cache_logs_stale_delete(
        self, cache_dir: Path, capture: pytest.LogCaptureFixture
    ) -> None:
        _load()
        capture.clear()

        # A missing part with a matching manifest is the incomplete trigger.
        (hot_path("demo") / "x.ipc").unlink()
        _load()

        assert "stale" in _only(capture, "cache deleted")
        assert "cache hit" not in "\n".join(_messages(capture))
        assert "cache created" in "\n".join(_messages(capture))

    def test_corrupt_part_does_not_block_stale_delete(
        self, cache_dir: Path, capture: pytest.LogCaptureFixture
    ) -> None:
        _load()
        capture.clear()

        # A truncated part plus a stale manifest: the delete accounting must not
        # raise, or the broken cache can never be recovered.
        (hot_path("demo") / "x.ipc").write_bytes(b"")
        _load(manifest={**MANIFEST, "window": [2000, 2002]})

        message = _only(capture, "cache deleted")
        assert "stale" in message
        assert "rows=unknown" in message
        assert "unreadable" in message
        assert "cache created" in "\n".join(_messages(capture))
        assert len(_load()["x"]) == 3

    def test_size_on_disk_logged_and_positive(
        self, cache_dir: Path, capture: pytest.LogCaptureFixture
    ) -> None:
        _load()
        assert _logged_bytes(_only(capture, "cache created")) > 0

        capture.clear()
        _load()
        assert _logged_bytes(_only(capture, "cache hit")) > 0

    def test_last_read_sidecar_is_advisory(
        self, cache_dir: Path, capture: pytest.LogCaptureFixture
    ) -> None:
        _load()

        sidecar = hot_path("demo") / "last_read.txt"
        assert sidecar.exists()
        datetime.fromisoformat(sidecar.read_text(encoding="utf-8"))
        manifest = json.loads(
            (hot_path("demo") / "manifest.json").read_text(encoding="utf-8")
        )
        assert "last_read" not in manifest
        # The cache stores the manifest it was handed verbatim.
        assert manifest == MANIFEST


class TestStagingManifest:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param("10 GiB", 10 * 1024**3, id="gib-space"),
            pytest.param("10GiB", 10 * 1024**3, id="gib-suffix"),
            pytest.param("512 MiB", 512 * 1024**2, id="mib"),
            pytest.param("1024", 1024, id="plain-integer-string"),
            pytest.param(42, 42, id="integer"),
        ],
    )
    def test_parse_byte_size_units(self, value: object, expected: int) -> None:
        assert parse_byte_size(value) == expected

    @pytest.mark.parametrize(
        ("value", "reason"),
        [
            pytest.param(-1, "negative|>= 0", id="negative"),
            pytest.param("10 furlongs", "unknown byte size unit", id="unknown-unit"),
        ],
    )
    def test_parse_byte_size_rejects_bad_values(
        self, value: object, reason: str
    ) -> None:
        with pytest.raises(ValueError, match=reason):
            parse_byte_size(value)

    def test_staging_root_defaults_below_the_cache_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))

        root = staging_root(bucket="bucket", prefix="nested/prefix/")

        assert root == tmp_path / "cache" / "remote" / "bucket" / "nested" / "prefix"
        assert (
            staging_root(
                bucket="bucket", prefix="p", staging_dir=tmp_path / "configured"
            )
            == tmp_path / "configured" / "bucket" / "p"
        )

    def test_manifest_records_the_remote_identity(self, tmp_path: Path) -> None:
        source = _resolve(
            _s3_handler(tmp_path, FakeS3({"prefix/nested/a.parquet": b"abc"}))
        )

        raw = _manifest(source.resolve())
        assert raw["bucket"] == "bucket"
        assert raw["prefix"] == "prefix"
        assert raw["started_at"]
        assert raw["completed_at"]
        entry = raw["objects"][0]
        assert entry["bucket"] == "bucket"
        assert entry["key"] == "prefix/nested/a.parquet"
        assert entry["size"] == 3
        assert entry["etag"] == md5(b"abc")
        assert entry["last_modified"]
        assert entry["staged_path"] == str(source.resolve() / "nested" / "a.parquet")
        assert entry["complete"] is True
        assert entry["started_at"]
        assert entry["completed_at"]


class TestTransactionalStaging:
    def test_disk_preflight_names_required_and_available_bytes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = FakeS3({"prefix/a.parquet": b"abc"})
        monkeypatch.setattr(s3_module, "_available_bytes", lambda path: 100)
        backend = _s3_handler(tmp_path, fake, disk_reserve="1 GiB")

        with pytest.raises(OSError) as exc_info:
            _resolve(backend)

        message = str(exc_info.value)
        assert "required 3 bytes" in message
        assert "available 100 bytes" in message
        assert fake.get_calls == []

    def test_failed_stage_preserves_every_previous_file_and_manifest(
        self, tmp_path: Path
    ) -> None:
        fake = FakeS3(
            {"prefix/a.parquet": b"old-a", "prefix/b.parquet": b"old-b"}
        )
        first = _resolve(_s3_handler(tmp_path, fake))
        manifest_before = (first.resolve() / "manifest.json").read_bytes()

        fake.objects["prefix/a.parquet"] = b"new-a"
        fake.etags["prefix/a.parquet"] = md5(b"new-a")
        fake.objects["prefix/b.parquet"] = b"new-b"
        fake.etags["prefix/b.parquet"] = md5(b"new-b")
        fake.failures["prefix/b.parquet"] = [OSError("connection reset")] * 10

        with pytest.raises(OSError):
            _resolve(_s3_handler(tmp_path, fake))

        # Both object downloads happen before any rename, so the failed stage
        # leaves the entire previous complete cache untouched.
        assert (first.resolve() / "a.parquet").read_bytes() == b"old-a"
        assert (first.resolve() / "b.parquet").read_bytes() == b"old-b"
        assert (first.resolve() / "manifest.json").read_bytes() == manifest_before
        assert not list(first.resolve().rglob("*.part"))

    def test_resume_downloads_only_the_missing_file(
        self, tmp_path: Path
    ) -> None:
        fake = FakeS3({"prefix/a.parquet": b"a", "prefix/b.parquet": b"b"})
        first = _resolve(_s3_handler(tmp_path, fake))
        (first.resolve() / "b.parquet").unlink()
        fake.get_calls.clear()

        second = _resolve(_s3_handler(tmp_path, fake))

        assert fake.get_calls == ["prefix/b.parquet"]
        assert (second.resolve() / "b.parquet").read_bytes() == b"b"

    def test_stage_cleans_stale_temp_and_deleted_remote_files(
        self, tmp_path: Path
    ) -> None:
        fake = FakeS3({"prefix/a.parquet": b"a", "prefix/b.parquet": b"b"})
        first = _resolve(_s3_handler(tmp_path, fake))
        stale_part = first.resolve() / "a.parquet.part"
        stale_part.write_bytes(b"partial")

        del fake.objects["prefix/b.parquet"]
        second = _resolve(_s3_handler(tmp_path, fake))

        assert not stale_part.exists()
        assert not (second.resolve() / "b.parquet").exists()
        assert [entry.key for entry in second.manifest.objects] == [
            "prefix/a.parquet"
        ]

    def test_partial_manifest_resumes_from_its_complete_entries(
        self, tmp_path: Path
    ) -> None:
        fake = FakeS3({"prefix/a.parquet": b"a"})
        first = _resolve(_s3_handler(tmp_path, fake))

        # A previous partial manifest has one complete object and one
        # incomplete entry that has no file yet. The complete one must not be
        # downloaded.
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
                    "etag": md5(b"c"),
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
        fake.etags["prefix/c.parquet"] = md5(b"c")
        fake.get_calls.clear()

        second = _resolve(_s3_handler(tmp_path, fake))

        assert fake.get_calls == ["prefix/c.parquet"]
        assert [entry.key for entry in second.manifest.objects] == [
            "prefix/a.parquet",
            "prefix/c.parquet",
        ]

    def test_multipart_etag_is_accepted_and_checked(self, tmp_path: Path) -> None:
        fake = FakeS3({"prefix/a.parquet": b"multipart body"})
        multipart = f"{md5(b'part-1')}-2"
        fake.etags["prefix/a.parquet"] = multipart

        source = _resolve(_s3_handler(tmp_path, fake))
        assert source.manifest.objects[0].etag == multipart

        fake.objects["prefix/a.parquet"] = b"changed body"
        fake.response_etags["prefix/a.parquet"] = f"{md5(b'other')}-2"
        with pytest.raises(RuntimeError, match="ETag"):
            _resolve(_s3_handler(tmp_path, fake))

    def test_downloaded_size_mismatch_aborts(self, tmp_path: Path) -> None:
        fake = FakeS3({"prefix/a.parquet": b"abc"})
        original = fake.get_object

        def wrong_length(*, Bucket: str, Key: str) -> dict[str, object]:
            response = original(Bucket=Bucket, Key=Key)
            response["ContentLength"] = 99
            return response

        fake.get_object = wrong_length  # type: ignore[method-assign]

        with pytest.raises(RuntimeError, match="ContentLength"):
            _resolve(_s3_handler(tmp_path, fake))


class TestDescribeCache:
    def test_staging_lookup_reads_each_manifest_directory_once(
        self, tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        staging_root_path = tmp_path / "staging" / "bucket" / "prefix"
        files: list[Path] = []
        # The first source entry is deepest so discovery has to probe both
        # nested directories before finding the staging root; the rest reuse it.
        for index in range(40):
            depth = 2 if index == 0 else index % 3
            directory = staging_root_path
            for level in range(depth):
                directory = directory / f"nested-{level}"
            directory.mkdir(parents=True, exist_ok=True)
            file = directory / f"part-{index}.parquet"
            file.write_bytes(b"x")
            files.append(file)
        StagingManifest(
            bucket="bucket", prefix="prefix", started_at="2024-01-01T00:00:00Z"
        ).write(staging_root_path / "manifest.json")

        cache = hot_path("remote")
        cache.mkdir(parents=True)
        (cache / "manifest.json").write_text(
            json.dumps(
                {
                    "name": "remote",
                    "experiment": None,
                    "source": [[str(file), 1, "etag:etag-0"] for file in files],
                }
            ),
            encoding="utf-8",
        )

        original_read = StagingManifest.read
        reads: list[Path] = []

        def counting_read(
            cls: type[StagingManifest], path: Path
        ) -> StagingManifest | None:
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
        assert staging_dirs(cache) == [staging_root_path]
        assert len(reads) <= 4
        assert len(reads) < len(files)

    def test_local_only_cache_keeps_existing_keys(self, cache_dir: Path) -> None:
        load_or_build(
            name="train",
            columns=["x"],
            build=lambda: {"x": pl.LazyFrame({"v": [1, 2, 3]})},
            manifest={"name": "train", "experiment": None},
            auto_remove=False,
        )

        described = describe_cache(hot_path("train"))

        assert set(described) == {
            "name",
            "path",
            "experiment",
            "rows",
            "size",
            "written_at",
            "last_read",
        }
