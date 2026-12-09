"""Polars- and tensor-side helpers shared by the columnar datasets.

``truncation`` measures a row's length per column dtype, filters short rows and
applies the drop/truncate policy; ``tensor_extract`` maps a column dtype to the
row-value -> tensor extractor; ``presence`` fails fast when a staged dataset is
missing. These are the seams the text datasets build on, so they are pinned
here rather than through a full dataset build.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import torch

from neurogen.data.datasets.presence import assert_dataset_present
from neurogen.data.datasets.tensor_extract import tensor_extractor
from neurogen.data.datasets.text_sequence_dataset import (
    TextSequenceDataset,
    TextSequenceDatasetConfig,
)
from neurogen.data.datasets.truncation import (
    apply_min_len,
    apply_truncation_policy,
    length_expr,
    random_truncation_offset,
)


class TestLengthExpr:
    @pytest.mark.parametrize(
        ("values", "dtype", "expected"),
        [
            pytest.param(
                [b"hello", b"de", None], pl.Binary, [5, 2, 0], id="binary-is-byte-size"
            ),
            pytest.param(
                [[b"hello", b"x" * 100], [b"abc"], None],
                pl.List(pl.Binary),
                [105, 3, 0],
                id="list-binary-sums-bytes",
            ),
            pytest.param(
                [[1, 2, 3], [1], None], pl.List(pl.Int64), [3, 1, 0], id="list-is-element-count"
            ),
        ],
    )
    def test_row_length(
        self, values: list[Any], dtype: pl.DataType, expected: list[int]
    ) -> None:
        frame = pl.LazyFrame({"c": values})

        out = frame.select(length_expr("c", dtype).alias("n")).collect()

        # Nulls measure as zero so a null row is never counted as over-length.
        assert out["n"].to_list() == expected

    def test_list_binary_length_counts_bytes_not_elements(self) -> None:
        """Regression: ``list.len()`` counted concatenated columns, not bytes."""
        frame = pl.LazyFrame({"b": [[b"hello", b"x" * 100], [b"abc"], None]})

        counted = frame.select(length_expr("b", pl.List(pl.Binary)).alias("n")).collect()

        assert counted["n"].to_list() == [105, 3, 0]
        elements = frame.select(pl.col("b").list.len().alias("n")).collect()
        assert elements["n"].to_list() == [2, 1, None]


class TestMinLen:
    @pytest.mark.parametrize(
        ("values", "dtype", "min_len", "expected"),
        [
            pytest.param(
                [[b"x" * 10], [b"ok"]],
                pl.List(pl.Binary),
                3,
                [[b"x" * 10]],
                id="drops-short-byte-rows",
            ),
            pytest.param(
                [[1, 2, 3], [1]],
                pl.List(pl.Int64),
                2,
                [[1, 2, 3]],
                id="drops-short-int-list-rows",
            ),
        ],
    )
    def test_filters_short_rows(
        self,
        values: list[Any],
        dtype: pl.DataType,
        min_len: int,
        expected: list[Any],
    ) -> None:
        frame = pl.LazyFrame({"c": values})

        out = apply_min_len(frame, name="test", col="c", min_len=min_len).collect()

        assert out["c"].to_list() == expected

    def test_counts_bytes_not_elements(self) -> None:
        """Regression: a two-element, ten-byte row must survive a byte threshold."""
        frame = pl.LazyFrame({"b": [[b"hello", b"world"]]})

        out = apply_min_len(frame, name="test", col="b", min_len=3).collect()

        assert len(out) == 1
        # The element-count reading would have dropped it.
        elements = frame.select((pl.col("b").list.len() < 3).alias("n")).collect()
        assert elements["n"].to_list() == [True]

    def test_zero_is_noop(self) -> None:
        frame = pl.LazyFrame({"b": [[b"ok"], [b"x" * 10]]})

        assert apply_min_len(frame, name="test", col="b", min_len=0) is frame


class TestTruncationPolicy:
    @pytest.mark.parametrize(
        ("method", "expected"),
        [
            pytest.param("drop", [[b"ok"]], id="drop"),
            pytest.param("truncate", [[b"x" * 10], [b"ok"]], id="truncate"),
        ],
    )
    def test_over_length_rows(self, method: str, expected: list[Any]) -> None:
        frame = pl.LazyFrame({"b": [[b"x" * 10], [b"ok"]]})

        out = apply_truncation_policy(
            frame,
            name="test",
            limits={"b": 5},
            method=method,  # type: ignore[arg-type]
        ).collect()

        assert out["b"].to_list() == expected


class TestRandomTruncationOffset:
    def test_deterministic_for_same_inputs(self) -> None:
        first = random_truncation_offset(seed=1, epoch=2, index=3, length=10, max_len=4)
        second = random_truncation_offset(seed=1, epoch=2, index=3, length=10, max_len=4)

        assert first == second

    @pytest.mark.parametrize(
        ("call", "low", "high"),
        [
            pytest.param(
                {"seed": 7, "length": 32, "max_len": 8, "offset": 3},
                0,
                21,
                id="default-floor",
            ),
            pytest.param(
                {"seed": 7, "length": 32, "max_len": 8, "offset": 4},
                0,
                20,
                id="larger-offset",
            ),
            pytest.param(
                {"seed": 3, "length": 64, "max_len": 8, "offset": 2, "min_len": 5},
                5,
                54,
                id="min-len-floor",
            ),
        ],
    )
    def test_within_truncation_range(
        self, call: dict[str, int], low: int, high: int
    ) -> None:
        for epoch in range(5):
            for index in range(20):
                start = random_truncation_offset(epoch=epoch, index=index, **call)
                assert low <= start <= high

    def test_offset_window_fits_in_source(self) -> None:
        """The start leaves room for the whole shifted target window."""
        for epoch in range(5):
            for index in range(20):
                start = random_truncation_offset(
                    seed=7, epoch=epoch, index=index, length=32, max_len=8, offset=4
                )
                assert start + 8 + 4 <= 32

    def test_min_len_returned_when_interval_is_empty(self) -> None:
        # length - max_len - offset = 2, below the floor of 5, so the floor wins.
        assert (
            random_truncation_offset(
                seed=0, epoch=0, index=0, length=12, max_len=8, offset=2, min_len=5
            )
            == 5
        )

    def test_no_room_for_offset_returns_zero(self) -> None:
        # Length only covers the input window, so the target cannot fit and
        # there is nothing to gain from truncating.
        assert (
            random_truncation_offset(
                seed=1, epoch=0, index=0, length=10, max_len=8, offset=2
            )
            == 0
        )

    def test_no_truncation_returns_zero(self) -> None:
        assert random_truncation_offset(seed=1, epoch=0, index=0, length=4, max_len=4) == 0

    def test_varies_with_epoch_and_index(self) -> None:
        offsets = {
            random_truncation_offset(
                seed=0, epoch=epoch, index=index, length=100, max_len=10
            )
            for epoch in range(4)
            for index in range(10)
        }

        assert len(offsets) > 1


class TestTensorExtractor:
    @pytest.mark.parametrize(
        ("dtype", "value", "expected", "expected_dtype"),
        [
            pytest.param(pl.Binary, b"abc", [97, 98, 99], torch.uint8, id="binary-decodes-bytes"),
            pytest.param(pl.Binary, None, [], torch.uint8, id="binary-none"),
            pytest.param(
                pl.List(pl.Binary),
                [b"ab", b"cd"],
                [97, 98, 99, 100],
                torch.uint8,
                id="list-binary-joins-bytes",
            ),
            pytest.param(pl.List(pl.Binary), None, [], torch.uint8, id="list-binary-none"),
            pytest.param(
                pl.List(pl.Binary),
                [b"ab", None, b"cd"],
                [97, 98, 99, 100],
                torch.uint8,
                id="list-binary-skips-none-elements",
            ),
            pytest.param(pl.Int64, [1, 2, 3], [1, 2, 3], torch.int64, id="default-torch-tensor"),
        ],
    )
    def test_extracts_row_value(
        self,
        dtype: pl.DataType,
        value: Any,
        expected: list[int],
        expected_dtype: torch.dtype,
    ) -> None:
        extracted = tensor_extractor(dtype)(value)

        assert extracted.dtype == expected_dtype
        assert extracted.tolist() == expected

    def test_non_binary_dtypes_share_default_extractor(self) -> None:
        assert tensor_extractor(pl.String) is tensor_extractor(pl.Int64)
        assert tensor_extractor(pl.Float64) is tensor_extractor(pl.Boolean)
        assert tensor_extractor(pl.Binary) is not tensor_extractor(pl.String)


@dataclass(frozen=True)
class _MissingSource:
    """DataSource whose resolved path does not exist (empty staged volume)."""

    path: Path

    @property
    def backend(self) -> str:
        return "local"

    def resolve(self) -> Path:
        return self.path


class TestDatasetPresence:
    def test_missing_dataset_raises_with_resolved_path(self, tmp_path: Path) -> None:
        missing = tmp_path / "staged" / "my-dataset"
        config = TextSequenceDatasetConfig(
            loc="unused",
            x=["title_tokens"],
            max_len=8,
            pad_token_id=0,
            name="my-dataset",
        )

        with pytest.raises(FileNotFoundError) as exc_info:
            TextSequenceDataset(config=config, source=_MissingSource(path=missing))

        message = str(exc_info.value)
        assert str(missing) in message
        assert "my-dataset" in message

    def test_present_dataset_returns_resolved_path(self, tmp_path: Path) -> None:
        staged = tmp_path / "staged" / "my-dataset"
        staged.mkdir(parents=True)

        assert assert_dataset_present(_MissingSource(path=staged), "my-dataset") == staged
