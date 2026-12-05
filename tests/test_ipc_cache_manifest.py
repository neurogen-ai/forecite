"""Invalidation contract for ``config_manifest`` (shared IPC cache).

The manifest is derived from the dataset config so a new cache-shaping field
invalidates by default; only the fields that cannot change the cached frame
are dropped (``POST_CACHE_FIELDS`` plus per-dataset additions). The end-to-end
case pins the behaviour: a config-shaping change forces a rebuild while a
post-cache change still hits.

These cases are dataset-independent: the deleted dataset classes that used to
own them are gone, but ``config_manifest`` and ``load_or_build`` survive and
``TextSequenceDatasetConfig`` exercises the same contract.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from neurogen.data.datasets.ipc_cache import (
    EXPERIMENT_ENV_VAR,
    config_manifest,
    hot_path,
    load_or_build,
    source_stamp,
)
from neurogen.data.datasets.text_sequence_dataset import TextSequenceDatasetConfig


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


def test_filter_fingerprint_is_stable_and_experiment_comes_from_env(
    monkeypatch: pytest.MonkeyPatch,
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


def test_equal_filters_fingerprint_identically_across_objects() -> None:
    # ``repr(pl.Expr)`` embeds the object's heap address, so two equal
    # predicates built independently used to fingerprint differently and
    # invalidate the cache on every run; ``str`` must not.
    first = config_manifest(_text_config(filter=pl.col("a") > 1))
    second = config_manifest(_text_config(filter=pl.col("a") > 1))

    assert first["filter"] == second["filter"]
    assert " at 0x" not in first["filter"]


def test_experiment_metadata_does_not_invalidate_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

    # The same dataset config in another experiment file reuses the frame. The
    # experiment stays in the manifest as metadata for ``cache list/remove``.
    load("exp-b")
    assert calls == 1
    manifest = json.loads(
        (hot_path("train") / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["experiment"] == "exp-a"


def test_cache_shaping_field_misses_but_post_cache_field_hits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

    # Same config: hit, no rebuild.
    load(_text_config())
    assert calls == 1

    # A post-cache field (pad_token_id) does not shape the frame, so it still
    # hits.
    load(_text_config(pad_token_id=1))
    assert calls == 1

    # A cache-shaping field (the selected source column) forces a miss and
    # rebuild.
    load(_text_config(x=["b"]))
    assert calls == 2


def test_remote_identity_ignores_mtime_and_tracks_the_etag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
            [staged],
            remote_identity={staged: {"size": 4, "etag": etag}},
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

    # Re-downloading unchanged bytes changes the staged file mtime; the remote
    # identity must keep the cache hot.
    staged.write_bytes(b"rows")
    load("etag-1")
    assert calls == 1

    # A changed ETag must invalidate it.
    load("etag-2")
    assert calls == 2
