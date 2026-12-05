from __future__ import annotations

from datetime import datetime
from logging import getLogger
from pathlib import Path

import typer

from neurogen.config.env import load_env_for_ctx
from neurogen.config.loader import experiment_ref, read_config_bytes
from neurogen.utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)

app = typer.Typer(pretty_exceptions_enable=False)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    prefix: str = typer.Option("", "--prefix", help="Prefix to mlflow run name"),
    run_id: str = typer.Option(
        "", "--run-id", "-id", help="MLflow run ID to load model checkpoint from"
    ),
    epoch: int | None = typer.Option(
        None, "--epoch", "-e", help="Epoch to load checkpoint from"
    ),
    start_date: datetime | None = typer.Option(
        None,
        "--start-date",
        "-s",
        help=(
            "Datetime to start eval from; omit to evaluate the whole "
            "validation set once"
        ),
    ),
    end_date: datetime | None = typer.Option(
        None,
        "--end-date",
        help="Datetime to end eval at (requires --start-date)",
    ),
    interval: int | None = typer.Option(
        None,
        "--interval",
        "-i",
        help="Interval to loop over successive time segments (requires --start-date)",
    ),
    interval_unit: str = typer.Option(
        "y", "--interval-unit", help="Unit of interval quantity"
    ),
    experiment: str | None = typer.Option(
        None, "--experiment", help="Eval MLflow experiment name override"
    ),
    runtime_name: str | None = typer.Option(
        None,
        "--runtime",
        help="Execution backend (local or modal); overrides [runtime].default",
    ),
    tracking_uri: str | None = typer.Option(
        None, "--tracking-uri", help="Override MLflow tracking URI"
    ),
    artifact_uri: str | None = typer.Option(
        None,
        "--artifact-uri",
        help=(
            "Artifact URI override (mlflow:// or s3://bucket/prefix) for the "
            "experiment file and checkpoint; omit to use the URI the run's "
            "config artifact records"
        ),
    ),
    temp_dir: Path = typer.Option(
        "./.temp/", "--temp-dir", help="Folder to store temp data in"
    ),
    clean_up: bool = typer.Option(
        False, "--clean-up", help="Delete temporary files after run completes"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Dry run with subset of dataset"
    ),
    config: str | None = typer.Option(
        None,
        "--config",
        help="Instance config source for the training experiment: a path, "
        "file://, http(s)://, s3://, mlflow://<run_id>/<artifact_path>, "
        "or - for stdin; omit to use the base config",
    ),
    gpu: bool = typer.Option(True, "--gpu/--no-gpu", help="Use GPU as device"),
) -> None:
    """Evaluate a run over time windows, or once when no dates are given."""
    assert run_id, "Provide a run id"
    assert epoch is not None, "Provide an epoch to load checkpoint from"
    if start_date is None:
        assert interval is None and end_date is None, (
            "--interval/--end-date require a start date"
        )
    else:
        assert interval is not None, "Provide an interval"

    from neurogen.runtime.factory import build_runtime
    from neurogen.training.pipeline.eval import EvalJob

    root_obj = ctx.find_root().obj
    env = load_env_for_ctx(
        root_obj,
        overrides={
            k: v
            for k, v in {
                "tracking_uri": tracking_uri,
                "artifact_uri": artifact_uri,
            }.items()
            if v is not None
        },
    )

    runtime = build_runtime(runtime_name, env)
    ref = experiment_ref(root_obj)
    if ref is None:
        raise typer.BadParameter(
            "No experiment selected. Use --experiment/-e or set 'experiment' "
            "in the project config.toml"
        )
    module_name: str = ref.name

    if config is not None and ref.config_module is None:
        raise typer.BadParameter(
            f"--config needs an experiment that imports a config module; "
            f"{ref.module!r} has inline config"
        )

    from neurogen.config.source import resolve_config_source, base_config_source

    # The Modal image no longer bakes instance configs, so the trigger carries
    # the training experiment's base config in the job payload. Eval resolves
    # the downloaded experiment artifact's config-module import against it in
    # the container. An inline-config experiment carries none.
    config_override: bytes | None = None
    config_source = ""
    config_sha256 = ""
    if config is not None:
        try:
            resolved = resolve_config_source(config, env=env)
        except (ValueError, OSError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        config_override = resolved.data
        config_source = resolved.location
        config_sha256 = resolved.sha256
    else:
        try:
            base_bytes = read_config_bytes(ref)
        except (ValueError, OSError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        if base_bytes is not None:
            base = base_config_source(base_bytes, ref.config_module)
            config_override = base.data
            config_source = base.location
            config_sha256 = base.sha256

    job = EvalJob(
        run_id=run_id,
        epoch=epoch,
        start_date=start_date,
        end_date=end_date,
        interval=interval,
        interval_unit=interval_unit,
        prefix=prefix,
        module_name=module_name,
        experiment_module=ref.module,
        config_module=ref.config_module,
        builtin=ref.builtin,
        experiment_name=experiment,
        dry_run=dry_run,
        artifact_uri=artifact_uri or "",
        gpu=gpu,
        temp_dir=str(temp_dir),
        clean_up=clean_up,
        env=env,
        config_override=config_override,
        config_source=config_source,
        config_sha256=config_sha256,
    )

    result = runtime.run_eval(job)
    logger.info(f"Eval run {result.run_id} {result.status}")


if __name__ == "__main__":
    app()
