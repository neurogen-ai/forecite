"""Explicit truncation policy for list-column datasets (plan 1.4.4).

``truncate_method`` used to be a free-form ``str``, and ``"drop"`` silently
filtered out rows longer than ``max_len`` without a trace. This module makes
the policy an explicit enum and logs affected row counts either way.

Row lengths are measured per column dtype (``length_expr``) so that
byte-encoded columns are compared by byte count, matching the tensor
``__getitem__`` builds.
"""

from __future__ import annotations

import hashlib
import random
from functools import reduce
from logging import getLogger
from typing import Literal, Mapping

import polars as pl

from neurogen.utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)

TruncateMethod = Literal["truncate", "drop", "random"]


def random_truncation_offset(
    *,
    seed: int,
    epoch: int,
    index: int,
    length: int,
    max_len: int,
    offset: int = 0,
    min_len: int = 0,
) -> int:
    """Deterministic random truncation start for one sample.

    Replaces the per-worker global-RNG ``randint`` with a value derived from
    ``(seed, epoch, index)`` so a checkpoint resume reproduces it without
    capturing worker RNG state. ``min_len`` is the floor for the start and
    ``offset`` the target's forward shift, so the start is drawn from
    ``[min_len, length - max_len - offset]``: the target window then fits
    inside the source and borrows right context instead of padding its tail.
    When that interval is empty there is not enough room, and the floor
    ``min_len`` is returned.
    """
    upper = length - max_len - offset
    if upper <= min_len:
        return min_len
    # Python 3.13 ``random.Random`` only accepts int/float/str/bytes/None
    # seeds, so hash the triple to a stable integer first (blake2b is
    # version- and platform-stable, unlike ``hash`` for non-int types).
    mixed = hashlib.blake2b(
        f"{seed}:{epoch}:{index}".encode(), digest_size=8
    ).digest()
    rng = random.Random(int.from_bytes(mixed, "big"))
    return rng.randrange(min_len, upper + 1)


def length_expr(col: str, dtype: pl.DataType) -> pl.Expr:
    """Return the row-length expression for ``col`` given its Polars ``dtype``.

    Mirrors ``tensor_extractor``: the length measured here must match the
    1-D tensor ``__getitem__`` builds. ``pl.Binary`` rows are byte strings, so
    their length is ``bin.size()``. ``pl.List(pl.Binary)`` rows are joined
    into one ``bytes`` object by ``_list_binary_tensor``, so their length is
    the sum of the element sizes; ``list.len()`` would instead count elements
    (the number of concatenated source columns), not bytes. Every other
    column is a list and counts elements. Nulls measure as zero so a null row
    is never counted as over-length.
    """
    if dtype == pl.Binary:
        expr = pl.col(col).bin.size()
    elif dtype == pl.List(pl.Binary):
        expr = pl.col(col).list.eval(pl.element().bin.size()).list.sum()
    else:
        expr = pl.col(col).list.len()
    return expr.fill_null(0)


def apply_min_len(
    lf: pl.LazyFrame,
    *,
    name: str,
    col: str,
    min_len: int,
    silent: bool = False,
) -> pl.LazyFrame:
    """Drop rows whose ``col`` row-length is below ``min_len``.

    Lengths are measured by ``length_expr``, so byte-encoded columns count
    bytes, matching the tensor ``__getitem__`` builds. A row of exactly
    ``min_len`` is kept. ``min_len <= 0`` disables the filter and returns
    ``lf`` unchanged. The dropped count is logged, mirroring
    :func:`apply_truncation_policy`.
    """
    if min_len <= 0:
        return lf

    schema = lf.collect_schema()
    short = length_expr(col, schema[col]) < min_len
    n_short: int | None = lf.select(short.sum()).collect(engine="streaming").item()
    if not silent:
        logger.info(
            f"{name}: dropping {n_short} rows shorter than {min_len} tokens in {col}"
        )
    return lf.filter(~short)


def apply_truncation_policy(
    lf: pl.LazyFrame,
    *,
    name: str,
    limits: Mapping[str, int],
    truncate: bool = True,
    method: TruncateMethod,
    silent: bool = False,
) -> pl.LazyFrame:
    """Apply the truncation policy to ``lf`` and log affected row counts.

    ``limits`` maps column names to their maximum length; a row is
    affected when any listed column exceeds its limit. Lengths are measured
    by ``length_expr``, so byte-encoded columns count bytes. With
    ``method="drop"`` those rows are removed from the frame; with
    ``method="truncate"`` they are kept (per-item truncation happens in the
    dataset's ``__getitem__``). Either way the count is logged.
    ``method="random"` kept and truncated at a random index to fit max_len
    """
    if not truncate:
        return lf

    schema = lf.collect_schema()
    over = reduce(
        lambda acc, expr: acc | expr,
        (length_expr(col, schema[col]) > limit for col, limit in limits.items()),
    )
    n_over: int | None = lf.select(over.sum()).collect(engine="streaming").item()

    if method == "drop":
        if not silent:
            logger.info(f"{name}: dropping {n_over} rows exceeding {dict(limits)}")
        return lf.filter(~over)

    if not silent:
        logger.info(
            f"{name}: {n_over} rows exceed {dict(limits)} and will be truncated per item. Method: {method}"
        )
    return lf
