#!/usr/bin/env python3
# pyright: standard
# pyright: reportAttributeAccessIssue=false, reportPrivateImportUsage=false, reportMissingTypeStubs=false

import polars as pl

from data.tokenisers import load_tokenizer

tokeniser = None


def main(
    lf: pl.LazyFrame,
    tokeniser_path: str,
    columns: list[str],
):

    def tokenise_partition(text: pl.Series):
        global tokeniser
        if tokeniser is None:
            tokeniser = load_tokenizer(tokeniser_path)
        tokens = tokeniser(
            text.to_list(),
            add_special_tokens=True,
            return_tensors=None,
            truncation=False,
            padding=False,
        )["input_ids"]

        return pl.Series(
            name=text.name + "_tokens",
            values=tokens,
            dtype=pl.List(pl.Int64),
        )

    for col in columns:
        lf = lf.with_columns(
            pl.col(col)
            .fill_null("")
            .map_batches(tokenise_partition, return_dtype=pl.List(pl.Int64))
            .alias(f"{col}_tokens")
        )
        lf = lf.with_columns(
            pl.when(pl.col(col).is_null())
            .then(pl.lit([], dtype=pl.List(pl.Int64)))
            .otherwise(pl.col(f"{col}_tokens"))
            .alias(f"{col}_tokens")
        )
    return lf
