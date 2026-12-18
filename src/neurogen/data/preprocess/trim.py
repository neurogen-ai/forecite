"""Length-trim op over one or more text columns.

Split out of the legacy ``clean`` op (plan 2.1 T1b), keeping the corrected
trim semantics:

* ``min_chars`` is a hard minimum: rows with ``len_chars < min_chars`` drop.
* ``max_sigma`` drops rows above ``mean + max_sigma * std``, with the
  statistics computed per column over the current frame. There is no lower
  statistical bound.

Length statistics for every configured column are gathered with a single
collect, and temporary length columns use a collision-safe prefix that is
always dropped before returning the frame.
"""

from __future__ import annotations

import polars as pl
from pydantic import BaseModel, ConfigDict, field_validator

from neurogen.data.preprocess.ops import preprocess_op
from neurogen.data.preprocess.steps import StepContext

__all__ = ["LEN_COLUMN_PREFIX", "TrimConfig", "TrimOp"]

#: Prefix of the temporary length columns added while trimming.
LEN_COLUMN_PREFIX = "__trim_len_"


class TrimConfig(BaseModel):
    """Configuration for the trim op."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]
    min_chars: int | None = None  # hard minimum
    max_sigma: float | None = None  # mean + max_sigma * std upper cut

    @field_validator("cols")
    @classmethod
    def _non_empty_cols(cls, cols: tuple[str, ...]) -> tuple[str, ...]:
        if not cols:
            raise ValueError("trim requires at least one column in 'cols'")
        return cols

    @field_validator("min_chars")
    @classmethod
    def _non_negative_min_chars(cls, min_chars: int | None) -> int | None:
        if min_chars is not None and min_chars < 0:
            raise ValueError(
                f"trim 'min_chars' must be non-negative, got {min_chars}"
            )
        return min_chars


def _length_column_names(
    existing: set[str], cols: tuple[str, ...]
) -> list[str]:
    """Collision-safe temporary length column names, one per source column."""
    names: list[str] = []
    for col in cols:
        candidate = f"{LEN_COLUMN_PREFIX}{col}"
        while candidate in existing or candidate in names:
            candidate = f"{candidate}_"
        names.append(candidate)
    return names


@preprocess_op("trim")
class TrimOp:
    """Drop rows that fail the configured length bounds."""

    stage = "dataset"
    config = TrimConfig

    def __init__(self, config: TrimConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        len_names = _length_column_names(
            set(lf.collect_schema().names()), self.config.cols
        )
        lf = lf.with_columns(
            [
                pl.col(col).str.len_chars().alias(name)
                for col, name in zip(self.config.cols, len_names, strict=True)
            ]
        )

        predicates: list[pl.Expr] = []
        if self.config.min_chars is not None:
            min_chars = self.config.min_chars
            predicates.extend(pl.col(name) >= min_chars for name in len_names)

        if self.config.max_sigma is not None:
            # One collect for every column's length statistics.
            stats = lf.select(
                [pl.col(name) for name in len_names]
            ).collect(engine="streaming")
            for name in len_names:
                mean_v = stats[name].mean()
                std_v = stats[name].std()
                if not isinstance(mean_v, (int, float)):
                    continue
                if not isinstance(std_v, (int, float)):
                    continue
                high = float(mean_v) + (self.config.max_sigma * float(std_v))
                predicates.append(pl.col(name) <= pl.lit(high))

        if predicates:
            lf = lf.filter(*predicates)
        return lf.drop(len_names)
