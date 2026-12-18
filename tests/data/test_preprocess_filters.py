"""Behavioural and validation tests for the dataset-scope filter ops."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import polars as pl
import pytest
from pydantic import ValidationError

from neurogen.data.preprocess.filters import (
    FilterEqConfig,
    FilterEqOp,
    FilterGeConfig,
    FilterGeOp,
    FilterInConfig,
    FilterInOp,
    FilterLtConfig,
    FilterLtOp,
)


def _run(op: Any, frame: pl.DataFrame) -> pl.DataFrame:
    """Apply ``op`` to ``frame`` and collect the lazy result."""
    return op.process(frame.lazy(), None).collect()


# ------------------------------------------------------------------ filter-eq


def test_filter_eq_string() -> None:
    frame = pl.DataFrame({"s": ["a", "b", "a", "c"]})

    result = _run(FilterEqOp(FilterEqConfig(cols=("s",), val="a")), frame)

    assert result["s"].to_list() == ["a", "a"]


def test_filter_eq_int() -> None:
    frame = pl.DataFrame({"n": [1, 2, 2, 3]})

    result = _run(FilterEqOp(FilterEqConfig(cols=("n",), val=2)), frame)

    assert result["n"].to_list() == [2, 2]


def test_filter_eq_bool() -> None:
    frame = pl.DataFrame({"flag": [True, False, True]})

    result = _run(FilterEqOp(FilterEqConfig(cols=("flag",), val=True)), frame)

    assert result["flag"].to_list() == [True, True]


# ------------------------------------------------------------------ filter-in


def test_filter_in_keeps_union_of_values() -> None:
    frame = pl.DataFrame({"s": ["a", "b", "c", "d"]})

    result = _run(
        FilterInOp(FilterInConfig(cols=("s",), vals=("a", "c"))), frame
    )

    assert result["s"].to_list() == ["a", "c"]


def test_filter_in_accepts_scalar_vals() -> None:
    frame = pl.DataFrame({"s": ["a", "b", "a"]})

    result = _run(FilterInOp(FilterInConfig(cols=("s",), vals="a")), frame)

    assert result["s"].to_list() == ["a", "a"]


def test_filter_in_rejects_empty_vals() -> None:
    with pytest.raises(ValidationError, match="at least one value"):
        FilterInConfig(cols=("s",), vals=())


# --------------------------------------------------------------- filter-ge/lt


def test_filter_ge_numeric() -> None:
    frame = pl.DataFrame({"n": [1, 2, 3, 4]})

    result = _run(FilterGeOp(FilterGeConfig(cols=("n",), val=3)), frame)

    assert result["n"].to_list() == [3, 4]


def test_filter_lt_numeric() -> None:
    frame = pl.DataFrame({"n": [1, 2, 3, 4]})

    result = _run(FilterLtOp(FilterLtConfig(cols=("n",), val=3)), frame)

    assert result["n"].to_list() == [1, 2]


@pytest.mark.parametrize(
    ("op_cls", "config_cls", "expected"),
    [
        (FilterGeOp, FilterGeConfig, [datetime(2024, 1, 2), datetime(2024, 1, 3)]),
        (FilterLtOp, FilterLtConfig, [datetime(2024, 1, 1)]),
    ],
)
def test_filter_ordered_datetime_from_iso_string(
    op_cls: type,
    config_cls: type,
    expected: list[datetime],
) -> None:
    frame = pl.DataFrame(
        {
            "ts": [
                datetime(2024, 1, 1),
                datetime(2024, 1, 2),
                datetime(2024, 1, 3),
            ]
        }
    )
    config = config_cls(
        cols=("ts",), val="2024-01-02T00:00:00", value_type="datetime"
    )

    result = _run(op_cls(config), frame)

    assert result["ts"].to_list() == expected


def test_filter_ge_auto_string_comparison() -> None:
    frame = pl.DataFrame({"s": ["a", "b", "c", "d"]})

    result = _run(FilterGeOp(FilterGeConfig(cols=("s",), val="b")), frame)

    assert result["s"].to_list() == ["b", "c", "d"]


# ----------------------------------------------------------------- validation


@pytest.mark.parametrize(
    ("config_cls", "extra"),
    [
        (FilterEqConfig, {"val": 1}),
        (FilterInConfig, {"vals": (1,)}),
        (FilterGeConfig, {"val": 1}),
        (FilterLtConfig, {"val": 1}),
    ],
)
@pytest.mark.parametrize("cols", [(), ("a", "b")])
def test_filter_configs_require_exactly_one_column(
    config_cls: type, extra: dict[str, Any], cols: tuple[str, ...]
) -> None:
    with pytest.raises(ValidationError, match="exactly one column"):
        config_cls(cols=cols, **extra)


@pytest.mark.parametrize(
    ("config_cls", "extra"),
    [
        (FilterEqConfig, {"val": 1}),
        (FilterInConfig, {"vals": (1,)}),
        (FilterGeConfig, {"val": 1}),
        (FilterLtConfig, {"val": 1}),
    ],
)
def test_filter_configs_reject_extra_keys(
    config_cls: type, extra: dict[str, Any]
) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        config_cls(cols=("a",), unexpected="nope", **extra)


@pytest.mark.parametrize(
    "op_cls", [FilterEqOp, FilterInOp, FilterGeOp, FilterLtOp]
)
def test_filter_ops_are_dataset_scope(op_cls: type) -> None:
    assert op_cls.scope == "dataset"
