from __future__ import annotations

from datetime import datetime
from logging import getLogger
from pathlib import Path

import typer

from neurogen.apps.source_options import (
    source_backend_arg,
    source_base_dir_arg,
    source_opt_arg,
    source_volume_arg,
)
from neurogen.config.env import load_env_for_ctx
from neurogen.utils.logging import setup_logger


logger = getLogger(__name__)
_ = setup_logger(logger)

app = typer.Typer(pretty_exceptions_enable=False)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    dataset: str = typer.Option("", "--dataset", "-d", help="Dataset name"),
    start_time: datetime | None = typer.Option(
        None, "--start-time", "-s", help="Start date/time to filter by, inclusive"
    ),
    end_time: datetime | None = typer.Option(
        None, "--end-time", "-e", help="End date/time to filter by, exclusive"
    ),
    time_col: str = typer.Option(
        "publication_date", "--time-col", "-tc", help="Date/Time col in dataset."
    ),
    describe_cols: list[str] = typer.Option(
        [],
        "--column",
        "-c",
        help="Columns to describe; comma-separated and/or repeated (default: all)",
    ),
    buckets: list[float] = typer.Option(
        [],
        "--bucket",
        "-b",
        help="Borders of buckets to describe count by, creates list of inclusive upper limits",
    ),
    filter_expr: str = typer.Option(
        "",
        "--filter-expr",
        help="Raw Polars expression string applied to the dataset",
    ),
    sample: int = typer.Option(
        10, "--sample", "-n", help="Number of random rows to print"
    ),
    char_limit: int = typer.Option(
        500,
        "--char-limit",
        "-cl",
        help="Max characters printed per value before truncation",
    ),
    runtime_name: str | None = typer.Option(
        None,
        "--runtime",
        "-r",
        help="Execution backend (local or modal)",
    ),
    source_backend: str | None = source_backend_arg(),
    source_opts: list[str] = source_opt_arg(),
    source_base_dir: Path | None = source_base_dir_arg(),
    source_volume: str | None = source_volume_arg(),
    tracking_uri: str | None = typer.Option(
        None, "--tracking-uri", help="Override MLflow tracking URI"
    ),
    artifact_uri: str | None = typer.Option(
        None, "--artifact-uri", help="Override artifact URI (mlflow:// or an s3://bucket/prefix URL)"
    ),
) -> None:
    from neurogen.data.pipeline.describe import DescribeJob, split_columns
    from neurogen.runtime.factory import build_runtime

    env = load_env_for_ctx(
        ctx.find_root().obj,
        overrides={
            k: v
            for k, v in {
                "tracking_uri": tracking_uri,
                "artifact_uri": artifact_uri,
            }.items()
            if v is not None
        },
    )

    from neurogen.data.sources import SourceConfigError, build_source_from_cli

    try:
        source = build_source_from_cli(
            env,
            loc=dataset,
            source_backend=source_backend,
            source_opts=source_opts,
            source_base_dir=source_base_dir,
            source_volume=source_volume,
            purpose="input",
        )
    except SourceConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if runtime_name is None:
        runtime_name = env.runtime.get("default", "local")
    runtime = build_runtime(runtime_name, env)

    supported = getattr(runtime, "supported_source_backends", {"local"})
    if source.backend not in supported:
        raise typer.BadParameter(
            f"Runtime {runtime_name!r} does not support source backend "
            f"{source.backend!r}"
        )

    job = DescribeJob(
        source=source,
        start_time=start_time,
        end_time=end_time,
        time_col=time_col,
        describe_cols=split_columns(describe_cols),
        buckets=list(buckets),
        filter_expr=filter_expr if filter_expr else None,
        sample=sample,
        char_limit=char_limit,
    )
    runtime.run_describe(job)
