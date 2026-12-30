#!/usr/bin/env python3
# pyright: standard
# pyright: reportAttributeAccessIssue=false, reportPrivateImportUsage=false, reportMissingTypeStubs=false

import json
from typing import Any

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator

from neurogen.data.preprocess.ops import preprocess_op
from neurogen.data.preprocess.steps import TOKEN_SUFFIX, StepContext
from neurogen.data.tokenisers import load_tokenizer

__all__ = [
    "TOKEN_DTYPE",
    "TokeniseConfig",
    "TokeniseOp",
    "main",
]

# Large Hugging Face vocabularies exceed 16 bits, so token ids need UInt32.
# It halves the on-disk and in-memory cost of Int64 token columns while
# covering every current tokenizer; datasets cast back to long at load time.
TOKEN_DTYPE = pl.List(pl.UInt32)

# Cache keyed by (tokeniser ref, kwargs) so a run that passes constructor
# kwargs does not reuse a tokeniser built without them.
_tokenisers: dict[tuple[str, str], Any] = {}


def _cache_key(tokeniser_path: str, tokeniser_kwargs: dict[str, Any]) -> tuple[str, str]:
    return tokeniser_path, json.dumps(tokeniser_kwargs, sort_keys=True, default=str)


class TokeniseConfig(BaseModel):
    """Configuration for the tokenise op."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]
    tokeniser: str = "hf:whitespace"
    suffix: str | None = None  # None -> TOKEN_SUFFIX
    tokeniser_kwargs: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tokeniser")
    @classmethod
    def _canonical_tokeniser(cls, value: str) -> str:
        # Imported lazily: the tokeniser package pulls transformers at import
        # time and this module must stay import-light for discovery.
        from neurogen.data.tokenisers import canonical_tokeniser_ref

        try:
            return canonical_tokeniser_ref(value)
        except ValueError as exc:
            raise ValueError(
                f"invalid tokeniser reference {value!r}: {exc}"
            ) from None


@preprocess_op("tokenise")
class TokeniseOp:
    """Tokenise text columns into ``List(UInt32)`` token id columns."""

    config = TokeniseConfig

    def __init__(self, config: TokeniseConfig) -> None:
        self.config = config

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame:
        del ctx
        return main(
            lf=lf,
            tokeniser_path=self.config.tokeniser,
            columns=list(self.config.cols),
            suffix=self.config.suffix or TOKEN_SUFFIX,
            tokeniser_kwargs=self.config.tokeniser_kwargs,
        )


def main(
    lf: pl.LazyFrame,
    tokeniser_path: str,
    columns: list[str],
    suffix: str = TOKEN_SUFFIX,
    tokeniser_kwargs: dict[str, Any] | None = None,
):
    tokeniser_kwargs = tokeniser_kwargs or {}
    key = _cache_key(tokeniser_path, tokeniser_kwargs)

    def tokenise_partition(text: pl.Series):
        if key not in _tokenisers:
            _tokenisers[key] = load_tokenizer(tokeniser_path, **tokeniser_kwargs)
        tokeniser = _tokenisers[key]
        tokens = tokeniser(
            text.to_list(),
            add_special_tokens=True,
            return_tensors=None,
            truncation=False,
            padding=False,
        )["input_ids"]

        return pl.Series(
            name=text.name + suffix,
            values=tokens,
            dtype=TOKEN_DTYPE,
        )

    for col in columns:
        lf = lf.with_columns(
            pl.col(col)
            .fill_null("")
            .map_batches(tokenise_partition, return_dtype=TOKEN_DTYPE)
            .alias(f"{col}{suffix}")
        )
        lf = lf.with_columns(
            pl.when(pl.col(col).is_null())
            .then(pl.lit([], dtype=TOKEN_DTYPE))
            .otherwise(pl.col(f"{col}{suffix}"))
            .alias(f"{col}{suffix}")
        )
    return lf
