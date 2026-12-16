"""Byte-encoding op: reinterpret configured columns as UTF-8 ``Binary``."""

import polars as pl
from pydantic import BaseModel, ConfigDict

from neurogen.data.preprocess.ops import preprocess_op
from neurogen.data.preprocess.steps import BYTES_SUFFIX, StepContext

__all__ = ["ByteEncodingConfig", "ByteEncodingOp"]


class ByteEncodingConfig(BaseModel):
    """Configuration for the byte-encoding op."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]
    suffix: str | None = None  # None -> BYTES_SUFFIX


@preprocess_op("byte-encoding")
class ByteEncodingOp:
    """Append a ``Binary`` bytes column for each configured source column."""

    config = ByteEncodingConfig

    def __init__(self, config: ByteEncodingConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        schema = lf.collect_schema()
        exprs: list[pl.Expr] = []
        for col in self.config.cols:
            dtype = schema[col]
            if dtype == pl.Binary:
                expr = pl.col(col)
            elif dtype == pl.String:
                # Polars' ``str.encode`` only does hex/base64; a Binary cast
                # is the native UTF-8 bytes reinterpretation.
                expr = pl.col(col).cast(pl.Binary)
            else:
                # Canonical text bytes for every other scalar dtype. Nested
                # types have no native String cast and surface a Polars error.
                expr = pl.col(col).cast(pl.String).cast(pl.Binary)
            exprs.append(
                expr.alias(f"{col}{self.config.suffix or BYTES_SUFFIX}")
            )
        return lf.with_columns(exprs)
