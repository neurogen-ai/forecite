"""Drop-null rows op over the named columns."""

import polars as pl
from pydantic import BaseModel, ConfigDict

from neurogen.data.preprocess.ops import preprocess_op
from neurogen.data.preprocess.steps import StepContext

__all__ = ["DropNaConfig", "DropNaOp"]


class DropNaConfig(BaseModel):
    """Configuration for the dropna op."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]


@preprocess_op("dropna")
class DropNaOp:
    """Drop rows holding a null in any of the configured columns."""

    config = DropNaConfig

    def __init__(self, config: DropNaConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        return lf.drop_nulls(subset=list(self.config.cols))
