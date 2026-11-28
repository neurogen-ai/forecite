"""Runtime-agnostic describe pipeline.

Extracted from ``apps.describe`` so the logic can run locally or inside a
Modal container without the app knowing which.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from logging import getLogger

import polars as pl
from rich.markup import escape

from neurogen.data.sources.base import DataSource
from neurogen.utils.logging import setup_logger


logger = getLogger(__name__)
_ = setup_logger(logger)

_ROW_SEPARATOR = "[bold bright_blue]" + "═" * 30 + "[/bold bright_blue]"
_COL_SEPARATOR = "[dim]" + "─" * 30 + "[/dim]"


def _format_sample_value(
    col: str, value: object, dtype: pl.DataType, char_limit: int
) -> str:
    """Render one sampled cell as a single-line rich-markup log message."""
    if value is None:
        text = "null"
        charlength: int | None = None
    else:
        text = str(value)
        charlength = len(value) if dtype == pl.String else None

    # Keep embedded newlines from breaking the row/column separators.
    display = text.replace("\n", "↵").replace("\r", "")
    if char_limit > 0 and len(display) > char_limit:
        display = display[:char_limit] + "…"

    descriptors = f"dtype={dtype}"
    if charlength is not None:
        descriptors += f"  charlength={charlength}"

    return (
        f"[bold]{escape(col)}[/bold]: {escape(display)}"
        f"  [dim]{escape(descriptors)}[/dim]"
    )


def split_columns(raw: str | Iterable[str]) -> list[str]:
    """Split ``--column`` input into column names.

    Accepts either a single comma-separated string or an iterable of them
    (repeated flags). Each entry is comma-split, trimmed, and empties dropped,
    so both ``"text,title"`` and ``["text", "title"]`` work. An empty value
    yields an empty list, which ``DescribeJob`` reads as "all columns".
    """
    chunks = [raw] if isinstance(raw, str) else raw
    return [
        name for chunk in chunks for part in chunk.split(",") if (name := part.strip())
    ]


@dataclass(frozen=True, kw_only=True)
class DescribeJob:
    """Fully serialisable description of a describe job.

    The job contains no runtime state; it is passed to
    ``Runtime.run_describe`` (step 3 of plan 1.3) which decides whether to
    execute locally or dispatch to a remote container.
    """

    source: DataSource
    start_time: datetime | None = None
    end_time: datetime | None = None
    time_col: str = "publication_date"
    describe_cols: list[str] = field(default_factory=list)
    buckets: list[float] = field(default_factory=list)
    filter_expr: str | None = None
    sample: int = 10
    char_limit: int = 500
    # ``neurogen.__version__`` of the dispatching client; the container refuses
    # a mismatch (runtime.modal_env.assert_container_version).
    neurogen_version: str = ""


def run_describe_pipeline(job: DescribeJob) -> None:
    """Log bucket counts/proportions/weights, column descriptives, and a
    random row sample."""
    source_path = job.source.resolve()
    logger.info(f"Describing dataset at {source_path}")

    # Sorted for a stable scan order across runs (glob order is not guaranteed).
    lf = pl.scan_parquet(sorted(source_path.glob("*.par*")))

    schema = lf.collect_schema()
    column_table = pl.DataFrame(
        {
            "column": schema.names(),
            "dtype": [str(dtype) for dtype in schema.dtypes()],
        }
    )
    logger.info(f"Columns ({len(schema)}):")
    logger.info(column_table)

    if job.start_time is not None:
        lf = lf.filter(pl.col(job.time_col) >= job.start_time)
    if job.end_time is not None:
        lf = lf.filter(pl.col(job.time_col) < job.end_time)

    if job.filter_expr:
        lf = lf.filter(eval(job.filter_expr))

    buckets = job.buckets
    n_buckets = len(buckets)
    for col in job.describe_cols:
        bucket_counts: dict[str, int | float] = {
            f"{buckets[i]}-{buckets[i + 1]}": None for i in range(n_buckets - 1)
        }
        weights = {k: v for k, v in bucket_counts.items()}
        for i in range(n_buckets - 1):
            bucket_counts[f"{buckets[i]}-{buckets[i + 1]}"] = (
                lf.filter(
                    (pl.col(col) >= buckets[i]) & (pl.col(col) < buckets[i + 1])
                )
                .select(pl.len())
                .collect(engine="streaming")
                .item()
            )
        total = sum([v for v in bucket_counts.values()])

        for k in weights.keys():
            if bucket_counts[k] == 0:
                weights[k] = float("nan")
                continue
            weights[k] = total / ((n_buckets - 1) * bucket_counts[k])

        proportions = {k: round((v / total) * 100, 1) for k, v in bucket_counts.items()}

        print()
        logger.info(f"Describing {col}")
        logger.info("counts: ")

        logger.info([f"{k}:" + f"{v:,}" for k, v in bucket_counts.items()])

        logger.info("proportions: ")
        logger.info([f"{k}:" + f"{v:,}" for k, v in proportions.items()])

        logger.info("weights: ")
        logger.info(weights)

        description = lf.select(pl.col(col)).describe()
        logger.info(description)

    if job.sample > 0:
        cols = job.describe_cols or schema.names()
        height = lf.select(pl.len()).collect(engine="streaming").item()
        n = min(job.sample, height)
        if n > 0:
            # Pick the rows ourselves and collect only those, so the full frame
            # is never materialised just to take a sample.
            row_indices = random.sample(range(height), n)
            sampled = (
                lf.select(cols)
                .with_row_index("__describe_row_index")
                .filter(pl.col("__describe_row_index").is_in(row_indices))
                .drop("__describe_row_index")
                .collect()
            )
            logger.info(f"[bold bright_blue]Random sample ({n} rows)[/bold bright_blue]")
            for i, row in enumerate(sampled.iter_rows(named=True)):
                logger.info(_ROW_SEPARATOR)
                logger.info(
                    f"[bold bright_blue]Sample {i + 1}/{n}[/bold bright_blue]"
                )
                for j, col in enumerate(cols):
                    logger.info(
                        _format_sample_value(
                            col, row[col], schema.get(col), job.char_limit
                        )
                    )
                    if j < len(cols) - 1:
                        logger.info(_COL_SEPARATOR)
        else:
            logger.info("[dim]Random sample: dataset has no rows[/dim]")

    logger.info("Finished Describe")
