"""Tests for the ``byte-encoding`` preprocess op.

The handler test imports ``data.preprocess.pipeline`` inside the test body so
this file still collects when the environment cannot import the heavy
preprocess dependencies (transformers/PIL) needed by that module.
"""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest
import typer

from neurogen.apps.preprocess_ops import _parse_ops
from neurogen.data.preprocess.steps import (
    ByteEncodingStep,
    step_from_dict,
    step_to_dict,
)


def test_byte_encoding_parses_in_order() -> None:
    steps = _parse_ops(
        ["clean:text", "byte-encoding:title,abstract", "dropna:title"]
    )
    assert [type(s).__name__ for s in steps] == [
        "CleanStep",
        "ByteEncodingStep",
        "DropNaStep",
    ]
    assert steps[1].cols == ("title", "abstract")


def test_byte_encoding_step_roundtrip() -> None:
    step = ByteEncodingStep(cols=("title", "abstract"))
    assert step_from_dict(step_to_dict(step)) == step


def test_byte_encoding_json_list_cols_roundtrip() -> None:
    step = ByteEncodingStep(cols=("title",))
    d = step_to_dict(step)
    d["cols"] = list(d["cols"])  # JSON turns the tuple into a list
    assert step_from_dict(d) == step


def test_byte_encoding_rejects_duplicate_columns() -> None:
    with pytest.raises(typer.BadParameter, match="duplicate column"):
        _parse_ops(["byte-encoding:title,title"])


def test_byte_encoding_rejects_empty_columns() -> None:
    with pytest.raises(typer.BadParameter, match="empty column"):
        _parse_ops(["byte-encoding:title,"])


def test_byte_encoding_parses_suffix() -> None:
    steps = _parse_ops(["byte-encoding:title,suffix=_raw"])
    assert steps[0].suffix == "_raw"


def test_byte_encoding_handler_casts_to_binary() -> None:
    from neurogen.data.preprocess.pipeline import HANDLERS, _run_byte_encoding

    assert HANDLERS[ByteEncodingStep] is _run_byte_encoding

    lf = pl.LazyFrame(
        {
            "text": ["héllo", None],
            "cat": ["a", "b"],
            "num": [1, 2],
            "date": [date(2024, 1, 1), date(2024, 1, 2)],
            "raw": [b"a", None],
            "text_bytes": ["old", "old"],
        }
    ).with_columns(pl.col("cat").cast(pl.Categorical))

    out = _run_byte_encoding(
        lf,
        ByteEncodingStep(cols=("text", "cat", "num", "date", "raw")),
    ).collect()

    schema = out.collect_schema()
    for name in (
        "text_bytes",
        "cat_bytes",
        "num_bytes",
        "date_bytes",
        "raw_bytes",
    ):
        assert schema[name] == pl.Binary, name

    assert out["text_bytes"].to_list() == [b"h\xc3\xa9llo", None]
    assert out["cat_bytes"].to_list() == [b"a", b"b"]
    assert out["num_bytes"].to_list() == [b"1", b"2"]
    assert out["date_bytes"].to_list() == [b"2024-01-01", b"2024-01-02"]
    assert out["raw_bytes"].to_list() == [b"a", None]


def test_byte_encoding_binary_input_is_identity() -> None:
    from neurogen.data.preprocess.pipeline import _run_byte_encoding

    lf = pl.LazyFrame({"raw": [b"\xff\xfe", b"ok", None]})
    out = _run_byte_encoding(lf, ByteEncodingStep(cols=("raw",))).collect()
    assert out["raw_bytes"].to_list() == [b"\xff\xfe", b"ok", None]


def test_byte_encoding_custom_suffix() -> None:
    from neurogen.data.preprocess.pipeline import _run_byte_encoding

    lf = pl.LazyFrame({"text": ["hi"]})
    out = _run_byte_encoding(
        lf, ByteEncodingStep(cols=("text",), suffix="_raw")
    ).collect()
    assert "text_raw" in out.columns
    assert "text_bytes" not in out.columns
    assert out["text_raw"].to_list() == [b"hi"]
