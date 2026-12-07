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

from collections.abc import Callable

from neurogen.data.preprocess.clean import run_clean
from neurogen.data.preprocess.embed_dtype import polars_dtype_for_shape
from neurogen.data.preprocess.embed_registry import embedder_config
from neurogen.data.preprocess.model_ref import parse_model_ref
from neurogen.data.preprocess.steps import (
    BYTES_SUFFIX,
    EMBED_SUFFIX,
    TOKEN_SUFFIX,
    ByteEncodingStep,
    CleanStep,
    DropNaStep,
    EmbedStep,
    PipelineStep,
    StepContext,
    TokeniseStep,
    step_from_dict,
    step_to_dict,
)
from neurogen.data.preprocess.tokenise import main as tokenise_step
from neurogen.data.sources.base import DataSource
from neurogen.utils.logging import setup_logger
if TYPE_CHECKING:
    from neurogen.runtime.base import Runtime, TextEmbedder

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
    steps: tuple[PipelineStep, ...] = ()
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


def _run_drop_na(
    lf: pl.LazyFrame,
    step: DropNaStep,
    ctx: StepContext | None = None,  # noqa: ARG001 — uniform handler signature
) -> pl.LazyFrame:
    del ctx
    return lf.drop_nulls(subset=list(step.cols))


def _run_tokenise(
    lf: pl.LazyFrame,
    step: TokeniseStep,
    ctx: StepContext | None = None,  # noqa: ARG001 — uniform handler signature
) -> pl.LazyFrame:
    del ctx
    return tokenise_step(
        lf=lf,
        tokeniser_path=step.tokeniser,
        columns=list(step.cols),
        suffix=step.suffix or TOKEN_SUFFIX,
        tokeniser_kwargs=step.tokeniser_kwargs,
    )


def _run_embed(
    lf: pl.LazyFrame,
    step: EmbedStep,
    ctx: StepContext,
) -> pl.LazyFrame:
    ref = parse_model_ref(step.embedder_key)
    embedder = ctx.embedder
    assert embedder is not None  # guaranteed by StepContext construction

    # BOS/EOS wrapping is an HF preprocessing convention carried by the
    # metadata registry; other schemes tokenise inside their own embedder.
    if ref.scheme == "hf":
        spec = embedder_config(step.embedder_key)
        bos_token, eos_token = spec.bos_token, spec.eos_token
    else:
        bos_token, eos_token = "", ""

    dtype = polars_dtype_for_shape(embedder.output_shape)

    def embed_batch(series: pl.Series) -> pl.Series:
        texts = [t if isinstance(t, str) else "" for t in series.to_list()]
        vectors = embedder.encode(texts)
        return pl.Series(vectors, dtype=dtype)

    frame = lf.drop_nulls(step.cols)
    if bos_token or eos_token:
        frame = frame.with_columns(
            [
                (
                    pl.lit(bos_token) + pl.col(col) + pl.lit(eos_token)
                ).alias(col)
                for col in step.cols
            ]
        )
    return frame.with_columns([
        pl.col(col)
        .map_batches(embed_batch, return_dtype=dtype)
        .alias(f"{col}{step.suffix or EMBED_SUFFIX}") for col in step.cols
    ])


def _run_byte_encoding(
    lf: pl.LazyFrame,
    step: ByteEncodingStep,
    ctx: StepContext | None = None,  # noqa: ARG001 — uniform handler signature
) -> pl.LazyFrame:
    del ctx
    schema = lf.collect_schema()
    exprs: list[pl.Expr] = []
    for col in step.cols:
        dtype = schema[col]
        if dtype == pl.Binary:
            expr = pl.col(col)
        elif dtype == pl.String:
            # Polars' ``str.encode`` only does hex/base64; a Binary cast is
            # the native UTF-8 bytes reinterpretation.
            expr = pl.col(col).cast(pl.Binary)
        else:
            # Canonical text bytes for every other scalar dtype. Nested
            # types have no native String cast and surface a Polars error.
            expr = pl.col(col).cast(pl.String).cast(pl.Binary)
        exprs.append(expr.alias(f"{col}{step.suffix or BYTES_SUFFIX}"))
    return lf.with_columns(exprs)


HANDLERS: dict[type[PipelineStep], Callable[..., pl.LazyFrame]] = {
    CleanStep: run_clean,
    DropNaStep: _run_drop_na,
    TokeniseStep: _run_tokenise,
    EmbedStep: _run_embed,
    ByteEncodingStep: _run_byte_encoding,
}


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

    embed_step = next((s for s in job.steps if isinstance(s, EmbedStep)), None)
    embedder_instance: TextEmbedder | None = None
    if embed_step is not None:
        embedder_instance = runtime.get_embedder(
            key=embed_step.embedder_key, **embed_step.embedder_kwargs
        )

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
            embedder=embedder_instance,
            partition_index=i,
            logger=logger,
        )
        for step in job.steps:
            if isinstance(step, (CleanStep, DropNaStep)):
                rows_before = _measure_lf(lf, True)
                lf = HANDLERS[type(step)](lf, step, ctx)
                rows_after = _measure_lf(lf, True)
                delta = f"{type(step).__name__} row delta {rows_after - rows_before:,.0f}"
                logger.info(delta)
            else:
                lf = HANDLERS[type(step)](lf, step, ctx)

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
        n_written = (
            pl.scan_parquet(output_fname)
            .select(pl.len())
            .collect(engine="streaming")
            .item()
        )
        progress_bar.update(progress, advance=n_written)

    metadata: dict[str, Any] = {k: str(v) for k, v in job.params.items()}
    metadata["runtime"] = job.runtime_name
    if embed_step is not None:
        metadata["embedder"] = embed_step.embedder_key
        metadata["embedder_kwargs"] = embed_step.embedder_kwargs
    with open(destination_path / "metadata.json", "w") as f:
        json.dump(metadata, f)

    return job.destination
