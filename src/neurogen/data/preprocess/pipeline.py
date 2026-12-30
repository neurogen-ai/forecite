"""Runtime-agnostic preprocessing pipeline."""

from __future__ import annotations

import json
import uuid
import math
import os
from dataclasses import dataclass, field, fields
from logging import getLogger
from pathlib import Path
from typing import Any, TYPE_CHECKING

import polars as pl

from neurogen.data.preprocess.cache import (
    cache_partition_files,
    create_run_cache_dir,
    directory_size,
    human_bytes,
    parquet_row_count,
    remove_run_cache_dir,
)
from neurogen.data.preprocess.ops import PreprocessOp, load_op
from neurogen.data.preprocess.steps import (
    OpStep,
    StepContext,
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
    assign_id: bool = False
    dry_run: bool = False
    cache: bool = True
    clear_temp: bool = True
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


def _measure_lf(lf: pl.LazyFrame) -> int:
    return int(lf.select(pl.len()).collect(engine="streaming").item())


def _unique_column_name(base: str, existing: set[str]) -> str:
    """Return a column name that cannot collide with the source schema."""
    name = base
    while name in existing:
        name += "_"
    return name


def _load_scoped_ops(
    steps: tuple[OpStep, ...],
) -> tuple[list[PreprocessOp], list[PreprocessOp]]:
    """Load every step once and split it by scope.

    Dataset-scope ops must precede partition-scope ops: a dataset op after a
    partition op cannot see the whole dataset without undoing the partition
    split, so reject that ordering rather than silently reordering steps.
    """
    dataset_ops: list[PreprocessOp] = []
    partition_ops: list[PreprocessOp] = []
    seen_partition = False
    for index, step in enumerate(steps):
        op = load_op(step)
        if op.scope == "dataset":
            if seen_partition:
                raise ValueError(
                    f"dataset-scope op {step.op!r} (step {index}) appears "
                    "after a partition-scope op; dataset-scope ops must all "
                    "come before partition-scope ops"
                )
            dataset_ops.append(op)
        else:
            seen_partition = True
            partition_ops.append(op)
    return dataset_ops, partition_ops


def run_preprocess_pipeline(job: PreprocessJob, runtime: Runtime) -> DataSource:
    """Execute the full preprocessing job using the supplied runtime."""
    os.environ["POLARS_MAX_THREADS"] = f"{job.max_threads}"

    source_path = job.origin.resolve()
    destination_path = job.destination.resolve_output()
    os.makedirs(destination_path, exist_ok=True)
    logger.info(f"Preprocessing {source_path} -> {destination_path}")

    dataset_ops, partition_ops = _load_scoped_ops(job.steps)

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
        n_finished: int = _measure_lf(lf_finished)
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

    embed_steps = [s for s in job.steps if s.op == "embed"]
    embedder_cache: dict[tuple[str, str], Any] = {}
    dataset_ctx = StepContext(
        runtime=runtime,
        partition_index=-1,
        logger=logger,
        embedder_cache=embedder_cache,
    )
    for op in dataset_ops:
        lf_whole = op.process(lf_whole, dataset_ctx)

    n_rows: int = _measure_lf(lf_whole)
    rows_per_part = job.rows_per_part
    n_partitions = job.n_partitions
    if n_partitions:
        rows_per_part = max(1, math.ceil(n_rows / n_partitions))
    elif rows_per_part:
        n_partitions = math.ceil(n_rows / rows_per_part)
    else:
        n_partitions = max(1, len(files))
        rows_per_part = max(1, math.ceil(n_rows / n_partitions))
    n_partitions = max(1, min(n_partitions, math.ceil(n_rows / rows_per_part)))

    # Partition and row identity are assigned only after dataset-scope ops so
    # those ops see the complete, unpartitioned dataset. Use collision-safe
    # names so a source column called idx or part is preserved.
    schema_names = set(lf_whole.collect_schema().names())
    if job.assign_id and "id" in schema_names:
        logger.warning(
            "assign_id=True: the source already carries an 'id' column, "
            "which is overwritten with the assigned row numbers and the "
            "original values are dropped from the output"
        )
    idx_col = _unique_column_name("__preprocess_idx", schema_names)
    schema_names.add(idx_col)
    part_col = _unique_column_name("__preprocess_part", schema_names)
    lf_whole = lf_whole.with_row_index(idx_col).with_columns(
        (pl.col(idx_col) // rows_per_part)
        .clip(0, n_partitions - 1)
        .alias(part_col),
    )

    cache_dir: Path | None = None
    try:
        if job.dry_run:
            lf_base = lf_whole.slice(0, 500)
        elif job.cache:
            cache_dir = create_run_cache_dir()
            cache_lf = lf_whole.drop(idx_col)
            # Partition while writing instead of sorting the whole frame by
            # partition. The sort was a blocking whole-dataset operation, so a
            # small partition size did not bound cache-write memory. Polars
            # streams the partitioned sink and writes one file per partition.
            target = pl.PartitionBy(
                cache_dir,
                key=pl.col(part_col),
                include_key=False,
                approximate_bytes_per_file=None,
            )
            # Small partitions should still produce readable row groups without
            # exploding metadata on very large ones.
            row_group_size = max(1, min(rows_per_part, 1_000_000))
            cache_lf.sink_parquet(
                target,
                engine="streaming",
                statistics=True,
                compression="zstd",
                compression_level=job.compression_level,
                row_group_size=row_group_size,
                mkdir=True,
            )
            cache_files = sorted(cache_dir.rglob("*.parquet"))
            cache_size = directory_size(cache_dir)
            cache_columns = len(cache_lf.drop(part_col).collect_schema().names())
            logger.info(
                f"Wrote preprocess cache {cache_dir.resolve()} "
                f"rows={n_rows:,} columns={cache_columns} "
                f"partitions={len(cache_files)} "
                f"size={human_bytes(cache_size)}"
            )
            lf_base = None
            cache_schema = cache_lf.drop(part_col).collect_schema()
        else:
            lf_base = lf_whole

        written_total = int(n_finished)
        run_total = 0
        for i in range(n_partitions):
            logger.debug(f'Beggining part {i}')
            if cache_dir is not None:
                cache_files = cache_partition_files(cache_dir, part_col, i)
                if cache_files:
                    lf = pl.scan_parquet(
                        cache_files, extra_columns="ignore"
                    )
                else:
                    lf = pl.LazyFrame(schema=cache_schema)
            else:
                lf = lf_base.filter(pl.col(part_col) == i).drop(
                    [idx_col, part_col]
                )

            ctx = StepContext(
                runtime=runtime,
                partition_index=i,
                logger=logger,
                embedder_cache=embedder_cache,
            )
            for op in partition_ops:
                lf = op.process(lf, ctx)

            if job.assign_id:
                # Assign after every filtering step and continue the id space
                # from the rows already written, so partitions never leave gaps.
                lf = lf.with_row_index("__assign_id_row").with_columns(
                    (pl.col("__assign_id_row") + written_total).alias("id")
                ).drop("__assign_id_row")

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
            n_written = parquet_row_count(output_fname)
            written_total += n_written
            run_total += n_written
            logger.info(
                f"Part {i + 1}/{n_partitions}: wrote {n_written:,} rows "
                f"(run total {run_total:,}, destination total "
                f"{written_total:,})"
            )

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
    finally:
        if cache_dir is not None and job.clear_temp:
            freed = remove_run_cache_dir(cache_dir)
            logger.info(
                f"Removed preprocess cache {cache_dir.resolve()} "
                f"(freed {human_bytes(freed)})"
            )

    return job.destination
