"""Dataset-scope row filters over a single column.

Each op validates its configuration eagerly (exactly one column, required
comparison value) and applies a single row predicate. Filter expressions are
built only from the declared operator and literal; column text is never
interpreted as an expression.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from neurogen.data.preprocess.ops import preprocess_op
from neurogen.data.preprocess.steps import StepContext

__all__ = [
    "FilterEqConfig",
    "FilterEqOp",
    "FilterGeConfig",
    "FilterGeOp",
    "FilterInConfig",
    "FilterInOp",
    "FilterLtConfig",
    "FilterLtOp",
]

_ValueType = Literal["auto", "string", "int", "float", "bool", "date", "datetime"]

_SCALAR_DTYPES: dict[str, pl.DataType] = {
    "string": pl.String,
    "int": pl.Int64,
    "float": pl.Float64,
    "bool": pl.Boolean,
}


class _SingleColumnConfig(BaseModel):
    """Base config for filters that operate on exactly one column."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]

    @model_validator(mode="after")
    def _exactly_one_col(self) -> "_SingleColumnConfig":
        if len(self.cols) != 1:
            raise ValueError(
                f"filter op requires exactly one column, got {len(self.cols)}: "
                f"{self.cols!r}"
            )
        return self


class _ComparisonConfig(_SingleColumnConfig):
    """Base config for ordered comparisons (``ge``/``lt``)."""

    val: Any
    value_type: _ValueType = "auto"


class FilterEqConfig(_SingleColumnConfig):
    """Configuration for the equality filter op."""

    val: Any


class FilterInConfig(_SingleColumnConfig):
    """Configuration for the set-membership filter op."""

    vals: tuple[Any, ...]

    @field_validator("vals", mode="before")
    @classmethod
    def _wrap_scalar(cls, value: Any) -> Any:
        """Accept vals=x as well as the documented JSON-list form."""
        if isinstance(value, (list, tuple, set)):
            return value
        return (value,)

    @model_validator(mode="after")
    def _at_least_one_value(self) -> "FilterInConfig":
        if not self.vals:
            raise ValueError("filter-in requires at least one value in 'vals'")
        return self


class FilterGeConfig(_ComparisonConfig):
    """Configuration for the greater-than-or-equal filter op."""


class FilterLtConfig(_ComparisonConfig):
    """Configuration for the less-than filter op."""


def _comparison_literal(val: Any, value_type: _ValueType) -> pl.Expr:
    """Build the comparison literal for a declared value type."""
    if value_type == "auto":
        return pl.lit(val)
    if value_type == "date":
        parsed = date.fromisoformat(val) if isinstance(val, str) else val
        return pl.lit(parsed, dtype=pl.Date)
    if value_type == "datetime":
        parsed = datetime.fromisoformat(val) if isinstance(val, str) else val
        return pl.lit(parsed, dtype=pl.Datetime)
    return pl.lit(val, dtype=_SCALAR_DTYPES[value_type])


@preprocess_op("filter-eq")
class FilterEqOp:
    """Keep rows where the column equals ``val``."""

    scope = "dataset"
    config = FilterEqConfig

    def __init__(self, config: FilterEqConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        return lf.filter(pl.col(self.config.cols[0]) == pl.lit(self.config.val))


@preprocess_op("filter-in")
class FilterInOp:
    """Keep rows where the column is in ``vals``."""

    scope = "dataset"
    config = FilterInConfig

    def __init__(self, config: FilterInConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        return lf.filter(pl.col(self.config.cols[0]).is_in(self.config.vals))


@preprocess_op("filter-ge")
class FilterGeOp:
    """Keep rows where the column is greater than or equal to ``val``."""

    scope = "dataset"
    config = FilterGeConfig

    def __init__(self, config: FilterGeConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        value = _comparison_literal(self.config.val, self.config.value_type)
        return lf.filter(pl.col(self.config.cols[0]) >= value)


@preprocess_op("filter-lt")
class FilterLtOp:
    """Keep rows where the column is less than ``val``."""

    scope = "dataset"
    config = FilterLtConfig

    def __init__(self, config: FilterLtConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        value = _comparison_literal(self.config.val, self.config.value_type)
        return lf.filter(pl.col(self.config.cols[0]) < value)
