#!/usr/bin/env python3
# pyright: standard
# pyright: reportAttributeAccessIssue=false, reportPrivateImportUsage=false, reportMissingTypeStubs=false

import json
from typing import Any

import polars as pl

from data.preprocess.steps import TOKEN_SUFFIX
from data.tokenisers import load_tokenizer

# Cache keyed by (tokeniser ref, kwargs) so a run that passes constructor
# kwargs does not reuse a tokeniser built without them.
_tokenisers: dict[tuple[str, str], Any] = {}


def _cache_key(tokeniser_path: str, tokeniser_kwargs: dict[str, Any]) -> tuple[str, str]:
    return tokeniser_path, json.dumps(tokeniser_kwargs, sort_keys=True, default=str)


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
            dtype=pl.List(pl.Int64),
        )

    for col in columns:
        lf = lf.with_columns(
            pl.col(col)
            .fill_null("")
            .map_batches(tokenise_partition, return_dtype=pl.List(pl.Int64))
            .alias(f"{col}{suffix}")
        )
        lf = lf.with_columns(
            pl.when(pl.col(col).is_null())
            .then(pl.lit([], dtype=pl.List(pl.Int64)))
            .otherwise(pl.col(f"{col}{suffix}"))
            .alias(f"{col}{suffix}")
        )
    return lf
