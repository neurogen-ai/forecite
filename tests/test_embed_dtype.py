"""Shape-to-polars-dtype mapping for embedder output shapes."""

from __future__ import annotations

import polars as pl
import pytest

from neurogen.data.preprocess.embed_dtype import polars_dtype_for_shape


def test_vector_shape_is_flat_array() -> None:
    assert polars_dtype_for_shape((768,)) == pl.Array(pl.Float32, 768)


def test_matrix_shape_is_nested_array() -> None:
    assert polars_dtype_for_shape((3, 5)) == pl.Array(pl.Array(pl.Float32, 5), 3)


def test_triple_shape_nests_again() -> None:
    assert polars_dtype_for_shape((2, 3, 5)) == pl.Array(
        pl.Array(pl.Array(pl.Float32, 5), 3), 2
    )


def test_values_round_trip_through_dtype() -> None:
    dtype = polars_dtype_for_shape((3, 5))
    values = [[[float(i)] * 5 for i in range(3)], [[9.0] * 5 for _ in range(3)]]
    series = pl.Series(values, dtype=dtype)
    assert series.dtype == dtype
    assert series.to_list() == values


def test_empty_shape_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        polars_dtype_for_shape(())


def test_non_positive_dimension_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        polars_dtype_for_shape((3, 0))
