"""Tests for the Polars-dtype -> tensor extractor helper."""

from __future__ import annotations

import polars as pl
import torch

from neurogen.data.datasets.tensor_extract import tensor_extractor


def test_binary_extractor_decodes_bytes() -> None:
    extract = tensor_extractor(pl.Binary)
    t = extract(b"abc")
    assert t.dtype == torch.uint8
    assert t.tolist() == [97, 98, 99]


def test_binary_extractor_handles_none() -> None:
    extract = tensor_extractor(pl.Binary)
    t = extract(None)
    assert t.dtype == torch.uint8
    assert t.numel() == 0


def test_default_extractor_uses_torch_tensor() -> None:
    extract = tensor_extractor(pl.Int64)
    t = extract([1, 2, 3])
    assert t.tolist() == [1, 2, 3]


def test_non_binary_dtypes_share_default_extractor() -> None:
    assert tensor_extractor(pl.String) is tensor_extractor(pl.Int64)
    assert tensor_extractor(pl.Float64) is tensor_extractor(pl.Boolean)
    assert tensor_extractor(pl.Binary) is not tensor_extractor(pl.String)


def test_list_binary_extractor_joins_bytes() -> None:
    extract = tensor_extractor(pl.List(pl.Binary))
    t = extract([b"ab", b"cd"])
    assert t.dtype == torch.uint8
    assert t.tolist() == [97, 98, 99, 100]


def test_list_binary_extractor_handles_none() -> None:
    extract = tensor_extractor(pl.List(pl.Binary))
    t = extract(None)
    assert t.dtype == torch.uint8
    assert t.numel() == 0


def test_list_binary_extractor_skips_none_elements() -> None:
    extract = tensor_extractor(pl.List(pl.Binary))
    t = extract([b"ab", None, b"cd"])
    assert t.dtype == torch.uint8
    assert t.tolist() == [97, 98, 99, 100]
