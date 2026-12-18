"""Lowercase op: canonicalise case across one or more text columns.

Split out of the legacy ``clean`` op (plan 2.1 T1b) so that case folding can
be scoped independently. LazyFrame in / LazyFrame out; no collect.
"""

from __future__ import annotations

import polars as pl
from pydantic import BaseModel, ConfigDict, field_validator

from neurogen.data.preprocess.ops import preprocess_op
from neurogen.data.preprocess.steps import StepContext

__all__ = ["LowercaseConfig", "LowercaseOp"]


class LowercaseConfig(BaseModel):
    """Configuration for the lowercase op."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]

    @field_validator("cols")
    @classmethod
    def _non_empty_cols(cls, cols: tuple[str, ...]) -> tuple[str, ...]:
        if not cols:
            raise ValueError(
                "lowercase requires at least one column in 'cols'"
            )
        return cols


@preprocess_op("lowercase")
class LowercaseOp:
    """Lowercase every configured column in place."""

    scope = "dataset"
    config = LowercaseConfig

    def __init__(self, config: LowercaseConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        return lf.with_columns(
            [
                pl.col(col).str.to_lowercase().alias(col)
                for col in self.config.cols
            ]
        )
