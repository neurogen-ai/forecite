"""Polars dtype construction for embedder output shapes.

Import-light by design (polars only): the preprocess test suite can exercise
shape mapping without importing torch or transformers.
"""

from __future__ import annotations

import polars as pl


def polars_dtype_for_shape(shape: tuple[int, ...]) -> pl.DataType:
    """Build a (possibly nested) fixed-size ``Array`` dtype from a shape.

    ``(H,)`` gives ``Array(Float32, H)``; ``(k, H)`` gives
    ``Array(Array(Float32, H), k)``.
    """
    if not shape:
        raise ValueError("output_shape must be non-empty")
    if any(dim <= 0 for dim in shape):
        raise ValueError(f"output_shape dimensions must be positive, got {shape}")
    if len(shape) == 1:
        return pl.Array(pl.Float32, shape[0])
    return pl.Array(polars_dtype_for_shape(shape[1:]), shape[0])
