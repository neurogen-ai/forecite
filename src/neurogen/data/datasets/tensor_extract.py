"""Map Polars column dtypes to row-value -> ``torch.Tensor`` extractors.

Datasets read row values from memory-mapped IPC frames and wrap them in
tensors. Most columns are numeric or list columns that ``torch.tensor``
handles directly. ``pl.Binary`` columns (e.g. ``{col}_bytes`` produced by
the preprocess ``byte-encoding`` op) arrive as Python ``bytes`` and must go
through ``torch.frombuffer`` to become a 1-D ``uint8`` tensor. Text
datasets build their ``x`` column with ``pl.concat_list``, so one or more
byte-encoded source columns arrive as ``pl.List(pl.Binary)``; those rows are
joined into one ``bytes`` object before the same ``torch.frombuffer`` path.

The extractor is chosen from the column's Polars dtype at dataset
construction time (via the lazy schema), so ``__getitem__`` stays a single
call.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import polars as pl
import torch
from torch import Tensor

__all__ = ["TensorExtractor", "tensor_extractor"]

TensorExtractor = Callable[[Any], Tensor]


def _default_tensor(value: Any) -> Tensor:
    """The existing pure ``torch.tensor`` row extraction."""
    return torch.tensor(value)


def _binary_tensor(value: Any) -> Tensor:
    """Decode a raw-bytes row value into a 1-D ``uint8`` tensor.

    ``None`` is a safety net for a null that escaped the dataset's
    ``drop_nulls`` pass; the preprocess op preserves nulls rather than
    filling them.
    """
    if value is None:
        return torch.empty(0, dtype=torch.uint8)
    return torch.frombuffer(value, dtype=torch.uint8)


def _list_binary_tensor(value: Any) -> Tensor:
    """Decode a ``pl.List(pl.Binary)`` row into a 1-D ``uint8`` tensor.

    Text datasets build their ``x`` column with ``pl.concat_list``, so a
    byte-encoded source column arrives as a list of ``bytes`` elements.
    ``None`` elements (null rows in the original column) are skipped; an
    all-null row yields an empty tensor.
    """
    if value is None:
        return torch.empty(0, dtype=torch.uint8)
    joined = b"".join(part for part in value if part is not None)
    return torch.frombuffer(joined, dtype=torch.uint8)


def tensor_extractor(dtype: pl.DataType) -> TensorExtractor:
    """Return the row-value -> tensor extractor for ``dtype``."""
    if dtype == pl.Binary:
        return _binary_tensor
    if dtype == pl.List(pl.Binary):
        return _list_binary_tensor
    return _default_tensor
