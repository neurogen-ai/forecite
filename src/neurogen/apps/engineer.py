from __future__ import annotations

from logging import getLogger
from pathlib import Path

from typing import TYPE_CHECKING

import typer

from neurogen.apps.source_options import (
    source_backend_arg,
    source_base_dir_arg,
    source_opt_arg,
    source_volume_arg,
)
from neurogen.config.env import load_env_for_ctx
from neurogen.utils.logging import setup_logger

if TYPE_CHECKING:
    from neurogen.data.sources import SourceHandler

logger = getLogger(__name__)
_ = setup_logger(logger)
app = typer.Typer(pretty_exceptions_enable=False)


def _build_source(
    *,
    env,
    loc: str,
    source_backend: str | None,
    source_opts: list[str],
    source_base_dir: Path | None,
    source_volume: str | None,
    purpose: str,
) -> SourceHandler:
    from neurogen.data.sources import SourceConfigError, build_source_from_cli

    try:
        return build_source_from_cli(
            env,
            loc=loc,
            source_backend=source_backend,
            source_opts=source_opts,
            source_base_dir=source_base_dir,
            source_volume=source_volume,
            purpose=purpose,
        )
    except SourceConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _resolve_output_source(
    output_value: str,
    input_path: Path | None,
    input_dataset: str | None,
    *,
    env,
    source_backend: str | None,
    source_opts: list[str],
    source_base_dir: Path | None,
    source_volume: str | None,
) -> SourceHandler:
    """Resolve --output as an explicit path or a dataset name."""
    from neurogen.data.sources import LocalDataSource

    if not output_value:
        if input_path is not None:
            return LocalDataSource(
                base_dir=input_path.parent,
                name=f"{input_path.name}-engineered",
            )
        if input_dataset:
            return _build_source(
                env=env,
                loc=f"{input_dataset}-engineered",
                source_backend=source_backend,
                source_opts=source_opts,
                source_base_dir=source_base_dir,
                source_volume=source_volume,
                purpose="output",
            )
        raise ValueError("Cannot derive output without input_path or input_dataset")

    candidate = Path(output_value)
    if candidate.is_absolute() or "/" in output_value:
        return LocalDataSource(base_dir=candidate.parent, name=candidate.name)
    return _build_source(
        env=env,
        loc=output_value,
        source_backend=source_backend,
        source_opts=source_opts,
        source_base_dir=source_base_dir,
        source_volume=source_volume,
        purpose="output",
    )


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    input_path: Path | None = typer.Option(
        None,
        "--input-path",
        "-i",
        help="Path to input data (local filesystem only)",
    ),
    input_dataset: str = typer.Option(
        "", "--input-dataset", "-d", help="Dataset name to use as input"
    ),
    output_path: str = typer.Option(
        "",
        "--output",
        "-o",
        help='Explicit output path or dataset name; defaults to "<input>-engineered"',
    ),
    len_cols: list[str] = typer.Option(
        [],
        "--calc-len",
        "-l",
        help='Columns to calculate the len of, placed in "colname_len"',
    ),
    years_to_first: bool = typer.Option(
        True,
        "--years-to-first",
        help="Calulate years to first citation -> colname: years_to_first_citation",
    ),
    n_partitions: int = typer.Option(
        64,
        help="No. of partitions to slice data into",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Test/Dry run with 500 sample slice of data",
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
    assert input_path or input_dataset, "Provide path to or name of an input dataset"

    from neurogen.data.pipeline.engineer import EngineerJob
    from neurogen.data.sources import LocalDataSource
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

    source_backend_obj = _build_source(
        env=env,
        loc=".",
        source_backend=source_backend,
        source_opts=source_opts,
        source_base_dir=source_base_dir,
        source_volume=source_volume,
        purpose="output",
    )

    if runtime_name is None:
        runtime_name = str(env.runtime.get("default", "local"))
    runtime = build_runtime(runtime_name, env)

    supported = getattr(runtime, "supported_source_backends", {"local"})
    if source_backend_obj.backend not in supported:
        raise typer.BadParameter(
            f"Runtime {runtime_name!r} does not support source backend "
            f"{source_backend_obj.backend!r}"
        )

    if input_path:
        origin: SourceHandler = LocalDataSource(
            base_dir=input_path.parent, name=input_path.name, require_exists=True
        )
    else:
        origin = _build_source(
            env=env,
            loc=input_dataset,
            source_backend=source_backend,
            source_opts=source_opts,
            source_base_dir=source_base_dir,
            source_volume=source_volume,
            purpose="input",
        )

    output = _resolve_output_source(
        output_value=output_path,
        input_path=input_path or None,
        input_dataset=input_dataset or None,
        env=env,
        source_backend=source_backend,
        source_opts=source_opts,
        source_base_dir=source_base_dir,
        source_volume=source_volume,
    )

    job = EngineerJob(
        origin=origin,
        output=output,
        len_cols=list(len_cols),
        years_to_first=years_to_first,
        n_partitions=n_partitions,
        dry_run=dry_run,
        runtime_name=runtime_name,
    )
    runtime.run_engineer(job)
