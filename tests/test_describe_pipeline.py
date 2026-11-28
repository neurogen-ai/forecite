"""Tests for the describe pipeline's column listing and random sample."""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl
import pytest

from neurogen.data.pipeline.describe import DescribeJob, run_describe_pipeline, split_columns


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


def _write_frame(path: Path, data: dict[str, list[object]]) -> None:
    pl.DataFrame(data).write_parquet(path / "data.parquet")


def _messages(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(record.getMessage() for record in caplog.records)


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


def test_sample_prints_all_columns_with_descriptors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_dataset(tmp_path)
    job = DescribeJob(source=_LocalSource(tmp_path), sample=100)

    with caplog.at_level(logging.INFO):
        run_describe_pipeline(job)

    messages = _messages(caplog)
    assert "Random sample (3 rows)" in messages
    assert "Sample 1/3" in messages
    assert "Sample 3/3" in messages
    for dtype in ("dtype=Int64", "dtype=String", "dtype=Float64"):
        assert dtype in messages
    assert "charlength=" in messages


def test_sample_restricted_to_selected_columns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_frame(
        tmp_path,
        {
            "text": ["alpha", "beta", "gamma"],
            "marker": [
                "UNIQUE_MARKER_123",
                "UNIQUE_MARKER_456",
                "UNIQUE_MARKER_789",
            ],
        },
    )
    job = DescribeJob(
        source=_LocalSource(tmp_path), describe_cols=["text"], sample=100
    )

    with caplog.at_level(logging.INFO):
        run_describe_pipeline(job)

    messages = _messages(caplog)
    assert "alpha" in messages
    assert "UNIQUE_MARKER_123" not in messages


def test_sample_truncates_to_char_limit_but_reports_full_length(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    long_value = "abcdefghijklmnopqrstuvwxyz"
    _write_frame(tmp_path, {"text": [long_value]})
    job = DescribeJob(source=_LocalSource(tmp_path), sample=100, char_limit=5)

    with caplog.at_level(logging.INFO):
        run_describe_pipeline(job)

    messages = _messages(caplog)
    assert "abcde…" in messages
    assert long_value not in messages
    assert f"charlength={len(long_value)}" in messages


def test_sample_zero_disables_sample_section(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_dataset(tmp_path)
    job = DescribeJob(source=_LocalSource(tmp_path), sample=0)

    with caplog.at_level(logging.INFO):
        run_describe_pipeline(job)

    messages = _messages(caplog)
    assert "Sample" not in messages
    assert "Random sample" not in messages


def test_sample_larger_than_row_count_prints_available_rows(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_dataset(tmp_path)
    job = DescribeJob(source=_LocalSource(tmp_path), sample=10)

    with caplog.at_level(logging.INFO):
        run_describe_pipeline(job)

    messages = _messages(caplog)
    assert "Random sample (3 rows)" in messages
    assert "Sample 3/3" in messages
    assert "Sample 4/3" not in messages
    assert messages.count("Sample ") == 3


def test_sample_renders_newlines_safely_and_nulls_readably(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_frame(tmp_path, {"text": ["line1\nline2", None]})
    job = DescribeJob(source=_LocalSource(tmp_path), sample=100)

    with caplog.at_level(logging.INFO):
        run_describe_pipeline(job)

    messages = _messages(caplog)
    assert "line1↵line2" in messages
    assert "null" in messages


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", []),
        ("text", ["text"]),
        ("text,title,score", ["text", "title", "score"]),
        (" text , title , score ", ["text", "title", "score"]),
        ("text,,title,", ["text", "title"]),
        (",", []),
        ("   ", []),
        (["text"], ["text"]),
        (["text,title", "score"], ["text", "title", "score"]),
        ([" text ", "", "score,,title"], ["text", "score", "title"]),
        ([], []),
    ],
)
def test_split_columns(raw: str | list[str], expected: list[str]) -> None:
    assert split_columns(raw) == expected
