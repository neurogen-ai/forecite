"""Tests for the dtype-aware truncation length helper and policy.

Polars only: the helper is the polars-side counterpart of the tensor
extractors, so these tests must not import torch.
"""

from __future__ import annotations

import polars as pl

from neurogen.data.datasets.truncation import (
    apply_min_length,
    apply_truncation_policy,
    length_expr,
)


def test_binary_length_is_byte_size() -> None:
    lf = pl.LazyFrame({"b": [b"hello", b"de", None]})
    out = lf.select(length_expr("b", pl.Binary).alias("n")).collect()
    assert out["n"].to_list() == [5, 2, 0]


def test_list_binary_length_sums_bytes_not_elements() -> None:
    lf = pl.LazyFrame({"b": [[b"hello", b"x" * 100], [b"abc"], None]})
    out = lf.select(length_expr("b", pl.List(pl.Binary)).alias("n")).collect()
    # 5 + 100 bytes; the old ``list.len()`` would report 2 elements.
    assert out["n"].to_list() == [105, 3, 0]
    old = lf.select(pl.col("b").list.len().alias("n")).collect()
    assert old["n"].to_list() == [2, 1, None]


def test_list_length_is_element_count() -> None:
    lf = pl.LazyFrame({"l": [[1, 2, 3], [1], None]})
    out = lf.select(length_expr("l", pl.List(pl.Int64)).alias("n")).collect()
    assert out["n"].to_list() == [3, 1, 0]


def test_drop_removes_over_length_byte_rows() -> None:
    lf = pl.LazyFrame({"b": [[b"x" * 10], [b"ok"]]})
    out = apply_truncation_policy(
        lf,
        name="test",
        limits={"b": 5},
        method="drop",
    ).collect()
    assert out["b"].to_list() == [[b"ok"]]


def test_truncate_keeps_over_length_byte_rows() -> None:
    lf = pl.LazyFrame({"b": [[b"x" * 10], [b"ok"]]})
    out = apply_truncation_policy(
        lf,
        name="test",
        limits={"b": 5},
        method="truncate",
    ).collect()
    assert out["b"].to_list() == [[b"x" * 10], [b"ok"]]


def test_min_length_removes_short_byte_rows() -> None:
    lf = pl.LazyFrame({"b": [[b"x" * 10], [b"ok"]]})
    out = apply_min_length(lf, name="test", col="b", min_length=3).collect()
    assert out["b"].to_list() == [[b"x" * 10]]


def test_min_length_counts_bytes_not_elements() -> None:
    # Two elements but ten bytes; a byte threshold of 3 must keep the row.
    lf = pl.LazyFrame({"b": [[b"hello", b"world"]]})
    out = apply_min_length(lf, name="test", col="b", min_length=3).collect()
    assert len(out) == 1
    # The element-count reading would have dropped it.
    old = lf.select((pl.col("b").list.len() < 3).alias("n")).collect()
    assert old["n"].to_list() == [True]


def test_min_length_drops_short_int_list_rows() -> None:
    lf = pl.LazyFrame({"l": [[1, 2, 3], [1]]})
    out = apply_min_length(lf, name="test", col="l", min_length=2).collect()
    assert out["l"].to_list() == [[1, 2, 3]]


def test_min_length_zero_is_noop() -> None:
    lf = pl.LazyFrame({"b": [[b"ok"], [b"x" * 10]]})
    assert apply_min_length(lf, name="test", col="b", min_length=0) is lf
