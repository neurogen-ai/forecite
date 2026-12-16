"""Runtime-agnostic preprocessing pipeline."""

from __future__ import annotations

import json
import uuid
import math
import os
from dataclasses import dataclass, field, fields
from datetime import datetime
from logging import getLogger
from typing import Any, TYPE_CHECKING

import polars as pl
from rich.progress import (
    BarColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from neurogen.data.preprocess.ops import load_op
from neurogen.data.preprocess.steps import (
    OpStep,
    StepContext,
    legacy_step_to_op_step,
    step_from_dict,
    step_to_dict,
)
from neurogen.data.sources.base import DataSource
from neurogen.utils.logging import setup_logger
if TYPE_CHECKING:
    from neurogen.runtime.base import Runtime

logger = getLogger(__name__)
_ = setup_logger(logger)

@dataclass(frozen=True, kw_only=True)
class PreprocessJob:
    """Fully serialisable description of a preprocessing job.

    The job contains no runtime state; it is passed to
    ``Runtime.run_preprocess`` which decides whether to execute locally or
    dispatch to a remote container. All per-column operations are described
    declaratively via ``steps`` (see :mod:`data.preprocess.steps`).
    """

    origin: DataSource
    destination: DataSource
    steps: tuple[OpStep, ...] = ()
    n_partitions: int = 0
    rows_per_part: int = 0
    compression_level: int = 1
    start_date: datetime | None = None
    end_date: datetime | None = None
    field_id: list[int] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    types: list[str] = field(default_factory=list)
    filt_license: bool = False
    replace_non_permissive_cols: list[str] = field(default_factory=list)
    assign_id: bool = False
    dry_run: bool = False
    max_threads: int = 8
    runtime_name: str = "local"
    params: dict[str, Any] = field(default_factory=dict)
    # ``neurogen.__version__`` of the dispatching client; the container refuses
    # a mismatch (runtime.modal_env.assert_container_version).
    neurogen_version: str = ""

    def __post_init__(self) -> None:
        """Normalise legacy step dataclasses to op steps.

        Keeps direct Python callers and old serialised jobs working; the
        ``steps`` tuple is always ``OpStep`` after construction.
        """
        normalised = tuple(
            step if isinstance(step, OpStep) else legacy_step_to_op_step(step)
            for step in self.steps
        )
        object.__setattr__(self, "steps", normalised)

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible dict; DataSource fields stay as objects."""
        out: dict[str, Any] = {
            f.name: getattr(self, f.name) for f in fields(self)
        }
        out["steps"] = [step_to_dict(s) for s in self.steps]
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PreprocessJob:
        """Reconstruct a job; steps are rebuilt via ``step_from_dict``."""
        kwargs = {k: v for k, v in d.items() if k != "steps"}
        steps = tuple(step_from_dict(s) for s in d.get("steps", ()))
        return cls(steps=steps, **kwargs)


def _measure_lf(lf: pl.LazyFrame, run: bool = False) -> float:
    if run:
        return lf.select(pl.len()).collect(engine="streaming").item()
    return float("nan")


def run_preprocess_pipeline(job: PreprocessJob, runtime: Runtime) -> DataSource:
    """Execute the full preprocessing job using the supplied runtime."""
    os.environ["POLARS_MAX_THREADS"] = f"{job.max_threads}"

    source_path = job.origin.resolve()
    destination_path = job.destination.resolve_output()
    os.makedirs(destination_path, exist_ok=True)
    logger.info(f"Preprocessing {source_path} -> {destination_path}")
    # Sorted for a stable scan order across runs (glob order is not guaranteed).
    files = sorted(source_path.glob("*.par*"))
    lf_whole: pl.LazyFrame = pl.scan_parquet(
        files, extra_columns="ignore"
    )
    files_finished = sorted(destination_path.glob("*.par*"))
    if len(files_finished) > 0:
        lf_finished: pl.LazyFrame = pl.scan_parquet(
                files_finished, extra_columns="ignore"
        )
        n_finished: int = _measure_lf(lf_finished, True)
        if job.assign_id:
            # The destination ids are assigned row numbers, so they do not
            # identify the source rows they came from and cannot key a join.
            logger.warning(
                f"assign_id=True: skipping de-duplication against "
                f"{n_finished:,} finished rows; assigned ids continue from "
                f"{int(n_finished):,} and re-applying a source dataset already "
                f"in this destination will duplicate those rows"
            )
        else:
            logger.info(f'Skipping {n_finished:,} finished rows')
            lf_whole = lf_whole.join(lf_finished, on='id', how='anti')
    else:
        n_finished = 0

    if job.filt_license:
        lf_whole = lf_whole.filter(pl.col("is_license_safe"))
    else:
        logger.warning("Including non-permissive licenses")

    if job.start_date is not None:
        lf_whole = lf_whole.filter(pl.col("publication_date") >= job.start_date)
    else:
        logger.warning("No start date set")

    if job.end_date is not None:
        lf_whole = lf_whole.filter(pl.col("publication_date") < job.end_date)
    else:
        logger.warning("No end date set")

    if job.field_id:
        lf_whole = lf_whole.filter(pl.col("field_id").is_in(job.field_id))
    else:
        logger.warning("No field id filter set")

    if job.languages:
        lf_whole = lf_whole.filter(pl.col("language").is_in(job.languages))
    else:
        logger.warning("No Language filters set")

    if job.types:
        lf_whole = lf_whole.filter(pl.col("type").is_in(job.types))
    else:
        logger.warning("No document type filters set")

    n_rows: float = _measure_lf(lf_whole, True)
    rows_per_part = job.rows_per_part
    n_partitions = job.n_partitions
    if n_partitions:
        rows_per_part = math.ceil(n_rows / n_partitions)
    elif rows_per_part:
        n_partitions = math.ceil(n_rows / rows_per_part)
    else:
        n_partitions = len(files)
        rows_per_part = max(1, math.ceil(n_rows / n_partitions))

    # ``id`` is the row number over the filtered stream, offset by the rows the
    # destination already holds so every run continues one id space for that
    # dataset; aliasing ``idx`` overwrites an ``id`` the source carried.
    # ``n_finished`` is a float from ``_measure_lf``, so cast it back to keep
    # the id column an unsigned integer like ``with_row_index``.
    id_exprs: list[pl.Expr] = []
    if job.assign_id:
        if "id" in lf_whole.collect_schema().names():
            logger.warning(
                "assign_id=True: the source already carries an 'id' column, "
                "which is overwritten with the assigned row numbers and the "
                "original values are dropped from the output"
            )
        id_exprs = [(pl.col("idx") + int(n_finished)).alias("id")]
    lf_whole = lf_whole.with_row_index("idx").with_columns(
        (pl.col("idx") // rows_per_part).clip(0, n_partitions - 1).alias("part"),
        *id_exprs,
    )

    progress_bar = Progress(
        TextColumn("[bold blue] {task.description}", justify="left"),
        BarColumn(bar_width=40),
        TextColumn("[task.completed]{task.completed}/{task.total}"),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        TextColumn("<"),
        TimeRemainingColumn(),
        speed_estimate_period=60.0 * 10,
    )
    progress_bar.start()
    progress = progress_bar.add_task("Rows", total=int(n_rows))

    if job.dry_run:
        lf_whole = lf_whole.slice(0, 500)

    embed_steps = [s for s in job.steps if s.op == "embed"]
    embedder_cache: dict[tuple[str, str], Any] = {}

    for i in range(n_partitions):
        logger.debug(f'Beggining part {i}')
        lf = lf_whole.filter(pl.col("part") == i).drop(["idx", "part"])

        for col in job.replace_non_permissive_cols:
            logger.info(f"Replacing non-permissive {col} with None")
            lf = lf.with_columns(
                pl.when(pl.col("is_license_safe") == False)
                .then(pl.lit(None, dtype=lf.schema[col]))
                .otherwise(pl.col(col))
                .alias(col)
            )

        ctx = StepContext(
            runtime=runtime,
            partition_index=i,
            logger=logger,
            embedder_cache=embedder_cache,
        )
        for step in job.steps:
            lf = load_op(step).process(lf, ctx)

        if job.dry_run:
            print(lf.collect())
            break

        output_fname = destination_path / f"{uuid.uuid4()}.parquet"
        logger.info(f'Writing {output_fname}')
        lf.sink_parquet(
            output_fname,
            statistics=True,
            compression="zstd",
            compression_level=job.compression_level,
        )
        n_written = _measure_lf(pl.scan_parquet(output_fname), True)
        progress_bar.update(progress, advance=n_written)

    metadata: dict[str, Any] = {k: str(v) for k, v in job.params.items()}
    metadata["runtime"] = job.runtime_name
    if embed_steps:
        first_embed = embed_steps[0]
        embedder = first_embed.config.get("embedder")
        if embedder is not None:
            metadata["embedder"] = embedder
            metadata["embedder_kwargs"] = first_embed.config.get(
                "embedder_kwargs", {}
            )
    with open(destination_path / "metadata.json", "w") as f:
        json.dump(metadata, f)

    return job.destination
