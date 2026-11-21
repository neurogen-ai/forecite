"""Tests for the describe pipeline's all-column listing."""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl
import pytest

from data.pipeline.describe import DescribeJob, run_describe_pipeline


class _LocalSource:
    """Minimal DataSource stand-in resolving to a local directory."""

    backend = "local"

    def __init__(self, path: Path) -> None:
        self._path = path

    def resolve(self) -> Path:
        return self._path


def _write_dataset(path: Path) -> None:
    pl.DataFrame(
        {
            "publication_date": [1, 2, 3],
            "text": ["a", "b", "c"],
            "score": [0.1, 0.2, 0.3],
        }
    ).write_parquet(path / "data.parquet")


def test_lists_all_columns_at_info_without_selection(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_dataset(tmp_path)
    job = DescribeJob(source=_LocalSource(tmp_path))

    with caplog.at_level(logging.INFO):
        run_describe_pipeline(job)

    messages = "\n".join(record.getMessage() for record in caplog.records)
    for name, dtype in (
        ("publication_date", "Int64"),
        ("text", "String"),
        ("score", "Float64"),
    ):
        assert name in messages
        assert dtype in messages
