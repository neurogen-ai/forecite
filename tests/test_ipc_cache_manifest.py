"""Invalidation contract for ``config_manifest`` (shared IPC cache).

The manifest is derived from the dataset config so a new cache-shaping field
invalidates by default; only the fields that cannot change the cached frame
are dropped (``POST_CACHE_FIELDS`` plus per-dataset additions). The last test
pins the behaviour end-to-end: a config-shaping change forces a rebuild while
a post-cache change still hits.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from data.datasets.graph_dataset import CitationGraphDatasetConfig
from data.datasets.ipc_cache import (
    EXPERIMENT_ENV_VAR,
    POST_CACHE_FIELDS,
    config_manifest,
    load_or_build,
)
from data.datasets.retrieval_dataset import (
    EmbeddingDatasetConfig,
    VectorStoreDatasetConfig,
)
from data.datasets.text_token_dataset import TextTokenDatasetConfig

MANIFEST_EXCLUDES = {
    "vector-store": POST_CACHE_FIELDS | {"max_rows", "normalize", "delta_years"},
    "embedding": POST_CACHE_FIELDS | {"max_rows"},
    "graph": POST_CACHE_FIELDS | {"shuffle", "sample", "return_mask"},
}


def _text_config(**overrides: object) -> TextTokenDatasetConfig:
    base: dict[str, object] = {
        "loc": "source",
        "x": ["a"],
        "y": ["b"],
        "max_len": 8,
        "pad_token_id": 0,
        "name": "train",
        "auto_remove": False,
    }
    base.update(overrides)
    return TextTokenDatasetConfig(**base)  # type: ignore[arg-type]


def test_drops_post_cache_fields_and_keeps_cache_shaping_ones() -> None:
    config = _text_config(theta=5.0, pad=True, auto_remove=True)

    manifest = config_manifest(config)

    for field in POST_CACHE_FIELDS:
        assert field not in manifest, field
    # Cache-shaping fields stay by default-inclusion.
    assert manifest["max_len"] == 8
    assert manifest["x"] == ["a"]
    assert manifest["y"] == ["b"]
    assert manifest["truncate"] is True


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


def test_vector_store_extras_are_excluded() -> None:
    config = VectorStoreDatasetConfig(
        loc="source",
        embedding_col="e",
        filter=pl.col("a") > 1,
        max_rows=10,
        normalize=False,
        delta_years=2.0,
        time_col="publication_date",
        t_start=date(2000, 1, 1),
        t_end=date(2010, 1, 1),
        name="vector-store",
    )

    manifest = config_manifest(
        config,
        exclude=MANIFEST_EXCLUDES["vector-store"],
        extra={"name": "vector-store", "needed": ["e"], "source": []},
    )

    for field in ("max_rows", "normalize", "delta_years"):
        assert field not in manifest, field
    assert manifest["embedding_col"] == "e"
    assert manifest["t_start"] == date(2000, 1, 1)
    assert manifest["needed"] == ["e"]


def test_embedding_dataset_excludes_max_rows() -> None:
    config = EmbeddingDatasetConfig(
        loc="source",
        embedding_col="e",
        y="t",
        max_rows=5,
        name="train",
    )

    manifest = config_manifest(config, exclude=MANIFEST_EXCLUDES["embedding"])

    assert "max_rows" not in manifest
    assert "auto_remove" not in manifest
    assert manifest["embedding_col"] == "e"
    assert manifest["y"] == "t"


def test_graph_dataset_excludes_loader_only_fields() -> None:
    config = CitationGraphDatasetConfig(
        loc="source",
        x=["a"],
        y=["b"],
        meta_cols=[],
        filter=None,
        weights=None,
        max_len=8,
        graph_max_len=4,
        shuffle=True,
        sample=None,
        return_mask=False,
        pad=True,
        pad_value=0,
        truncate=True,
        truncate_method="truncate",
        name="train",
        auto_remove=True,
        time_col="publication_date",
        t_start=None,
        t_end=None,
        return_id=True,
        subsample=None,
        category_cols=["field"],
        sort_cols=["date"],
        top_k=3,
        add_x=["a"],
        max_mem_rows=1000,
    )

    manifest = config_manifest(
        config, exclude=MANIFEST_EXCLUDES["graph"]
    )

    for field in ("shuffle", "sample", "return_mask"):
        assert field not in manifest, field
    # auto_remove rides POST_CACHE_FIELDS too.
    assert "auto_remove" not in manifest
    assert manifest["graph_max_len"] == 4
    assert manifest["top_k"] == 3


def test_cache_shaping_field_misses_but_post_cache_field_hits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
    calls = 0

    def build() -> dict[str, pl.LazyFrame]:
        nonlocal calls
        calls += 1
        return {"x": pl.LazyFrame({"v": [1, 2, 3]})}

    def load(config: TextTokenDatasetConfig) -> None:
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

    # A post-cache field (theta) does not shape the frame, so it still hits.
    load(_text_config(theta=5.0))
    assert calls == 1

    # A cache-shaping field (max_len) forces a miss and rebuild.
    load(_text_config(max_len=16))
    assert calls == 2


def test_dataset_class_is_carried_from_extra() -> None:
    manifest = config_manifest(
        _text_config(), extra={"dataset_class": "TextTokenDataset"}
    )

    assert manifest["dataset_class"] == "TextTokenDataset"


def test_dataset_class_change_misses_same_name_and_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(tmp_path / "cache"))
    calls = 0

    def build() -> dict[str, pl.LazyFrame]:
        nonlocal calls
        calls += 1
        return {"x": pl.LazyFrame({"v": [1, 2, 3]})}

    def load(dataset_class: str) -> None:
        load_or_build(
            name="train",
            columns=["x"],
            build=build,
            manifest=config_manifest(
                _text_config(), extra={"dataset_class": dataset_class}
            ),
            auto_remove=False,
        )

    load("TextTokenDataset")
    assert calls == 1

    # Same name and config: hit, even from a separately built manifest.
    load("TextTokenDataset")
    assert calls == 1

    # A different dataset class sharing the ``name`` must not be served.
    load("TextSequenceDataset")
    assert calls == 2
