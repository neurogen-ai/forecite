from __future__ import annotations

import warnings
from logging import getLogger

import typer

from neurogen.config.env import load_env_for_ctx
from neurogen.config.loader import experiment_ref_from_ctx, read_config_bytes
from neurogen.utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)
warnings.filterwarnings("ignore")

app = typer.Typer(pretty_exceptions_enable=False)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    experiment: str | None = typer.Option(
        None,
        "--experiment",
        "-e",
        help="Experiment to train: a project name, a dotted module, "
        "neurogen:builtin, or a path to a .py file",
    ),
    run_name: str = typer.Option(
        "",
        "--name",
        "-n",
        help="MLflow run name",
    ),
    run_suffix: str = typer.Option(
        "",
        "--suffix",
        "-s",
        help="MLflow run suffix (to model name)",
    ),
    compile: str = typer.Option(
        "max-autotune",
        "--compile",
        "-c",
        help="Compile mode for torch.compile",
    ),
    fullgraph: bool = typer.Option(
        False,
        "--fullgraph",
        help="Require fullgraph during compilation",
    ),
    diagnose_nan: bool = typer.Option(
        False,
        "--diagnose-nan",
        help="Capture per-module activations on a non-finite loss "
        "(installs forward hooks) and disable torch.compile for the run",
    ),
    load_id: str = typer.Option(
        "",
        "--load-id",
        help="MLflow run id to load checkpoint from",
    ),
    load_epoch: int | None = typer.Option(
        None,
        "--load-epoch",
        help="Epoch to load checkpoint from",
    ),
    parent_id: str | None = typer.Option(
        None,
        "--parent-id",
        help="MLflow run id to set as parent",
    ),
    start_epoch: int | None = typer.Option(
        None,
        "--start-epoch",
        help="Epoch to start training from",
    ),
    progress: bool = typer.Option(
        True,
        "--progress/--no-progress",
        help="Show Epoch/Example progress bars",
    ),
    gpu: bool = typer.Option(
        True,
        "--gpu/--no-gpu",
        help="Use GPU as device",
    ),
    model_only: bool = typer.Option(
        False,
        "--model-only",
        help="Load only model weights on resume (skip optimizer/scheduler)",
    ),
    runtime_name: str | None = typer.Option(
        None,
        "--runtime",
        help="Execution backend (local or modal); overrides [runtime].default",
    ),
    tracking_uri: str | None = typer.Option(
        None,
        "--tracking-uri",
        help="Override MLflow tracking URI",
    ),
    artifact_uri: str | None = typer.Option(
        None,
        "--artifact-uri",
        help="Override artifact URI (mlflow:// or an s3://bucket/prefix URL)",
    ),
    config: str | None = typer.Option(
        None,
        "--config",
        help="Instance config source to run against instead of the base "
        "config: a path, file://, http(s)://, s3://, "
        "mlflow://<run_id>/<artifact_path>, or - for stdin (exec-and-pinned "
        "for this run; logged as config_override.py)",
    ),
    early_stop: list[str] = typer.Option(
        [],
        "--early-stop",
        help="Enable early stopping and watch this metric as "
        "name[:t=threshold[,p=patience][,m=mode[:selector]]]; repeatable",
    ),
    early_stop_threshold: float = typer.Option(
        0.05,
        "--early-stop-threshold",
        help="Default relative threshold for specs without t=",
    ),
    early_stop_patience: int = typer.Option(
        5,
        "--early-stop-patience",
        min=1,
        help="Default patience for specs without p=",
    ),
    early_stop_mode: str = typer.Option(
        "all_any_epoch",
        "--early-stop-mode",
        help="Default reference baseline mode for specs without m=: "
        "all_any_epoch | all_to_epoch | all_at_epoch | "
        "align_to_best:<metric> | align_to_best_at_epoch:<metric> "
        "(all_*=across reference runs; align_to_best*=follow the single "
        "reference run with the best selector metric)",
    ),
    early_stop_auto_parent: bool = typer.Option(
        True,
        "--early-stop-auto-parent/--no-early-stop-auto-parent",
        help="Include the current run's MLflow parent id in the reference set",
    ),
    early_stop_parent_id: list[str] = typer.Option(
        [],
        "--early-stop-parent-id",
        help="Reference parent run id; repeatable; OR-combined with run names",
    ),
    early_stop_run_name: list[str] = typer.Option(
        [],
        "--early-stop-run-name",
        help="Reference run name; repeatable; OR-combined with parent ids",
    ),
) -> None:
    """Train an experiment using dependency-injected configuration."""
    assert not (run_name and run_suffix), (
        "Either 'run-name' or 'run-suffix' must be specified"
    )
    assert run_name or run_suffix, (
        "One of 'run-name' or 'run-suffix' must be specified"
    )
    assert (load_id and load_epoch is not None) or (
        load_epoch is None and not load_id
    ), "load id/epoch only work together"

    from neurogen.runtime.factory import build_runtime
    from neurogen.training.pipeline.train import TrainJob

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

    logger.info(
        "Train: environment loaded; building %s runtime",
        runtime_name or env.runtime.get("default", "local"),
    )
    runtime = build_runtime(runtime_name, env)
    try:
        ref = experiment_ref_from_ctx(root_obj, experiment)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    experiment_name: str = ref.name
    logger.info("Train: resolved experiment %s", experiment_name)

    if config is not None and ref.config_module is None:
        # An explicit override needs a module to pin; an inline-config
        # experiment has none, so fail loudly rather than ignore the flag.
        raise typer.BadParameter(
            f"--config needs an experiment that imports a config "
            f"module; {ref.module!r} has inline config"
        )

    from neurogen.config.source import resolve_config_source, base_config_source

    config_override: bytes | None = None
    config_source = ""
    config_sha256 = ""
    if config is not None:
        logger.info("Train: resolving --config override")
        try:
            resolved = resolve_config_source(config, env=env)
        except (ValueError, OSError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        config_override = resolved.data
        config_source = resolved.location
        config_sha256 = resolved.sha256
        logger.info(
            "Train: resolved --config override from %s (%d bytes)",
            config_source,
            len(config_override),
        )
    else:
        # The Modal image no longer bakes instance configs, so the trigger
        # always carries them in the job payload: an explicit --config when
        # given, otherwise the experiment's base config read from the
        # checkout. An experiment with inline config carries none.
        try:
            base_bytes = read_config_bytes(ref)
        except (ValueError, OSError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        if base_bytes is not None:
            base = base_config_source(base_bytes, ref.config_module)
            config_override = base.data
            config_source = base.location
            config_sha256 = base.sha256
            logger.info(
                "Train: using base config from %s (%d bytes)",
                config_source,
                len(base.data),
            )

    early_stop_config = None
    if early_stop:
        from neurogen.training.callbacks.early_stop import (
            build_early_stop_config,
            extract_top_directions,
            parse_mode_token,
        )

        try:
            mode, selector_metric = parse_mode_token(early_stop_mode)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        try:
            early_stop_config = build_early_stop_config(
                specs=early_stop,
                threshold=early_stop_threshold,
                patience=early_stop_patience,
                parent_ids=early_stop_parent_id,
                run_names=early_stop_run_name,
                directions=extract_top_directions(config_override),
                default_mode=mode,
                default_selector_metric=selector_metric,
                auto_parent=early_stop_auto_parent,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    elif (
        early_stop_mode != "all_any_epoch"
        or early_stop_parent_id
        or early_stop_run_name
        or not early_stop_auto_parent
    ):
        raise typer.BadParameter(
            "--early-stop-mode/--early-stop-parent-id/--early-stop-run-name/"
            "--no-early-stop-auto-parent require --early-stop"
        )

    job = TrainJob(
        experiment_name=experiment_name,
        experiment_module=ref.module,
        experiment_source=ref.source.read_bytes(),
        config_module=ref.config_module,
        builtin=ref.builtin,
        run_name=run_name,
        run_suffix=run_suffix,
        parent_id=parent_id,
        start_epoch=start_epoch,
        compile_mode=compile,
        fullgraph=fullgraph,
        diagnose_nan=diagnose_nan,
        load_id=load_id,
        load_epoch=load_epoch,
        model_only=model_only,
        gpu=gpu,
        progress=progress,
        env=env,
        config_override=config_override,
        config_source=config_source,
        config_sha256=config_sha256,
        early_stop=early_stop_config,
    )

    logger.info(
        "Train: dispatching job for %s via %s",
        experiment_name,
        type(runtime).__name__,
    )
    result = runtime.run_train(job)
    logger.info(
        f"Run {result.run_id} {result.status}"
        f" | checkpoints: {len(result.checkpoints)}"
    )


if __name__ == "__main__":
    app()
