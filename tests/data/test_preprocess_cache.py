"""Scoped-op cache behaviour and partition-scope ordering for preprocessing.

The pipeline splits ops into dataset-scope and partition-scope passes, can
materialise an intermediate parquet cache, cleans that cache up by default and
assigns gap-free ids after all partition filtering. These tests drive the whole
pipeline over local parquet fixtures with test-local ops so they do not depend
on discovery wiring.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pydantic import BaseModel, ConfigDict

from neurogen.data.preprocess.cache import (
    cache_partition_files,
    directory_size,
    human_bytes,
    preprocess_cache_root,
)
from neurogen.data.preprocess.ops import preprocess_op
from neurogen.data.preprocess.pipeline import (
    PreprocessJob,
    run_preprocess_pipeline,
)
from neurogen.data.preprocess.steps import OpStep
from neurogen.data.sources.local import LocalDataSource

# --------------------------------------------------------------- test ops


class _DatasetFilterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    threshold: int


@preprocess_op("test-dataset")
class DatasetFilterOp:
    """Keep rows whose ``n`` is below a threshold; runs once per dataset."""

    scope = "dataset"
    config = _DatasetFilterConfig

    def __init__(self, config: _DatasetFilterConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: Any) -> pl.LazyFrame:
        del ctx
        return lf.filter(pl.col("n") < self.config.threshold)


class _PartitionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    even_only: bool = False
    uppercase: bool = False
    fail: bool = False


@preprocess_op("test-partition")
class PartitionOp:
    """Optionally filter and rewrite rows; runs once per partition."""

    config = _PartitionConfig

    def __init__(self, config: _PartitionConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: Any) -> pl.LazyFrame:
        del ctx
        if self.config.fail:
            raise RuntimeError("partition op failed")
        if self.config.even_only:
            lf = lf.filter(pl.col("n") % 2 == 0)
        if self.config.uppercase:
            lf = lf.with_columns(pl.col("text").str.to_uppercase())
        return lf


def _dataset_step(**config: Any) -> OpStep:
    return OpStep(
        op="test-dataset",
        module=__name__,
        cls="DatasetFilterOp",
        config=config,
    )


def _partition_step(**config: Any) -> OpStep:
    return OpStep(
        op="test-partition",
        module=__name__,
        cls="PartitionOp",
        config=config,
    )


# --------------------------------------------------------------- fixtures


class _StubRuntime:
    supported_source_backends: set[str] = {"local"}


def _dataset(tmp_path: Path, name: str, rows: int, *, ids: bool = False) -> LocalDataSource:
    dataset_dir = tmp_path / name
    dataset_dir.mkdir()
    frame = pl.DataFrame(
        {
            "n": list(range(rows)),
            "text": [f"row {i}" for i in range(rows)],
        }
    )
    if ids:
        frame = frame.with_columns(pl.col("n").alias("id"))
    frame.write_parquet(dataset_dir / "part_0.parquet")
    return LocalDataSource(base_dir=tmp_path, name=name)


def _read_output(result: LocalDataSource) -> pl.DataFrame:
    files = sorted(result.resolve_output().glob("*.parquet"))
    assert files
    return pl.read_parquet(files)


def _cache_files() -> list[Path]:
    root = preprocess_cache_root()
    if not root.exists():
        return []
    return sorted(root.glob("*/*/*.parquet"))


def _log_text(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(record.getMessage() for record in caplog.records)


@pytest.fixture
def cache_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "cache"
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(root))
    return root / "preprocess"


# ---------------------------------------------------------------- caching


def test_cache_writes_and_logs_path_rows_columns_size(
    tmp_path: Path,
    cache_root: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    origin = _dataset(tmp_path, "src", 10)
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(),
        rows_per_part=4,
        clear_temp=False,
    )

    with caplog.at_level(
        logging.INFO, logger="neurogen.data.preprocess.pipeline"
    ):
        result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]

    assert _read_output(result).height == 10
    caches = _cache_files()
    assert len(caches) == 3
    cache_dir = caches[0].parents[1]
    assert cache_dir.parent == cache_root

    log = _log_text(caplog)
    assert str(cache_dir.resolve()) in log
    assert "rows=10" in log
    # ``n`` and ``text``; the partition key is not stored in the part file.
    assert "columns=2" in log
    assert "partitions=3" in log
    assert human_bytes(directory_size(cache_dir)) in log


def test_cache_does_not_sort_and_writes_one_file_per_partition(
    tmp_path: Path,
    cache_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cache must partition while writing, not globally sort the frame."""

    def fail_sort(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("preprocess cache must not sort the whole dataset")

    monkeypatch.setattr(pl.LazyFrame, "sort", fail_sort)
    origin = _dataset(tmp_path, "src", 10)
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(),
        rows_per_part=4,
        clear_temp=False,
    )

    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]

    assert _read_output(result).height == 10
    caches = _cache_files()
    assert len(caches) == 3
    cache_dir = caches[0].parents[1]
    for part, height in enumerate((4, 4, 2)):
        files = cache_partition_files(cache_dir, "__preprocess_part", part)
        assert len(files) == 1
        assert pl.read_parquet(files[0]).height == height


def test_cache_off_creates_no_cache(
    tmp_path: Path,
    cache_root: Path,
) -> None:
    origin = _dataset(tmp_path, "src", 6)
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(),
        rows_per_part=2,
        cache=False,
        clear_temp=False,
    )

    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]

    assert _read_output(result).height == 6
    assert not cache_root.exists()


def test_cache_cleanup_when_clear_temp(
    tmp_path: Path,
    cache_root: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    origin = _dataset(tmp_path, "src", 5)
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(),
        rows_per_part=2,
        clear_temp=True,
    )

    with caplog.at_level(
        logging.INFO, logger="neurogen.data.preprocess.pipeline"
    ):
        result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]

    assert _read_output(result).height == 5
    assert _cache_files() == []
    log = _log_text(caplog)
    assert "Removed preprocess cache" in log
    assert "freed" in log


def test_cache_retained_when_clear_temp_false(
    tmp_path: Path,
    cache_root: Path,
) -> None:
    origin = _dataset(tmp_path, "src", 5)
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(),
        rows_per_part=2,
        clear_temp=False,
    )

    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]

    assert _read_output(result).height == 5
    caches = _cache_files()
    assert len(caches) == 3
    assert all(cache.stat().st_size > 0 for cache in caches)


def test_cache_cleanup_on_failure(
    tmp_path: Path,
    cache_root: Path,
) -> None:
    origin = _dataset(tmp_path, "src", 5)
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(_partition_step(fail=True),),
        cache=True,
        clear_temp=True,
    )

    with pytest.raises(RuntimeError, match="partition op failed"):
        run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]

    assert _cache_files() == []


def test_cache_retained_on_failure_when_clear_temp_false(
    tmp_path: Path,
    cache_root: Path,
) -> None:
    origin = _dataset(tmp_path, "src", 5)
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(_partition_step(fail=True),),
        cache=True,
        clear_temp=False,
    )

    with pytest.raises(RuntimeError, match="partition op failed"):
        run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]

    caches = _cache_files()
    assert len(caches) == 1
    assert caches[0].stat().st_size > 0


def test_cache_on_and_off_match_with_assign_id(
    tmp_path: Path,
    cache_root: Path,
) -> None:
    origin = _dataset(tmp_path, "src", 20, ids=True)
    outputs: list[pl.DataFrame] = []
    for cache in (True, False):
        destination = LocalDataSource(base_dir=tmp_path, name=f"dst-{cache}")
        job = PreprocessJob(
            origin=origin,
            destination=destination,
            steps=(_partition_step(even_only=True),),
            rows_per_part=3,
            assign_id=True,
            cache=cache,
        )
        result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
        outputs.append(_read_output(result).sort("id"))

    on, off = outputs
    assert on.equals(off)
    assert on["id"].to_list() == list(range(10))
    assert on["n"].to_list() == list(range(0, 20, 2))


def test_empty_filtered_dataset_does_not_write_extra_parts(
    tmp_path: Path,
    cache_root: Path,
) -> None:
    origin = _dataset(tmp_path, "src", 6)
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(_dataset_step(threshold=0),),
        n_partitions=6,
    )

    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]

    out = _read_output(result)
    assert out.height == 0
    assert len(list(result.resolve_output().glob("*.parquet"))) == 1


def test_source_idx_and_part_columns_are_preserved(
    tmp_path: Path,
    cache_root: Path,
) -> None:
    dataset_dir = tmp_path / "src"
    dataset_dir.mkdir()
    pl.DataFrame(
        {
            "idx": list(range(6)),
            "part": [100 + i for i in range(6)],
            "n": list(range(6)),
            "text": [f"row {i}" for i in range(6)],
        }
    ).write_parquet(dataset_dir / "part_0.parquet")
    origin = LocalDataSource(base_dir=tmp_path, name="src")
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(),
        rows_per_part=2,
    )

    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
    out = _read_output(result).sort("n")

    assert out["idx"].to_list() == list(range(6))
    assert out["part"].to_list() == [100 + i for i in range(6)]


# ------------------------------------------------------------- staging


def test_dataset_op_runs_before_partitioning(tmp_path: Path, cache_root: Path) -> None:
    origin = _dataset(tmp_path, "src", 10)
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(
            _dataset_step(threshold=5),
            _partition_step(uppercase=True),
        ),
        rows_per_part=2,
    )

    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
    out = _read_output(result).sort("n")

    assert out.height == 5
    assert out["n"].to_list() == [0, 1, 2, 3, 4]
    assert out["text"].to_list() == [f"ROW {i}" for i in range(5)]


def test_dataset_op_after_partition_op_is_rejected(
    tmp_path: Path, cache_root: Path
) -> None:
    origin = _dataset(tmp_path, "src", 4)
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(
            _partition_step(uppercase=True),
            _dataset_step(threshold=2),
        ),
    )

    with pytest.raises(
        ValueError, match="dataset-scope op .* after a partition-scope op"
    ):
        run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]


# ------------------------------------------------------------- assign id


def test_assign_id_is_gap_free_across_parts_after_filtering(
    tmp_path: Path, cache_root: Path
) -> None:
    origin = _dataset(tmp_path, "src", 20, ids=True)
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(_partition_step(even_only=True),),
        rows_per_part=3,
        assign_id=True,
    )

    result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]
    out = _read_output(result).sort("id")

    assert out.height == 10
    assert out["id"].to_list() == list(range(10))
    assert out["id"].dtype == pl.UInt32
    assert out["n"].to_list() == list(range(0, 20, 2))


# ---------------------------------------------------------------- logging


def test_per_part_rows_written_logs(
    tmp_path: Path,
    cache_root: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    origin = _dataset(tmp_path, "src", 10)
    destination = LocalDataSource(base_dir=tmp_path, name="dst")
    job = PreprocessJob(
        origin=origin,
        destination=destination,
        steps=(),
        rows_per_part=3,
        cache=False,
    )

    with caplog.at_level(
        logging.INFO, logger="neurogen.data.preprocess.pipeline"
    ):
        result = run_preprocess_pipeline(job, _StubRuntime())  # type: ignore[arg-type]

    assert _read_output(result).height == 10
    log = _log_text(caplog)
    for part in range(4):
        assert f"Part {part + 1}/4: wrote" in log
    assert "run total 10, destination total 10" in log
