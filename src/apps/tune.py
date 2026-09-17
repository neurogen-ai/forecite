"""The tune app: grid sweeps over experiment config values (v2.6a).

Module scope stays import-light per the lazy-import boundary
(``docs/design/lazy-import-boundary.md``): the sweep-spec library and the
MLflow run machinery are deferred into the command body.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import typer

app = typer.Typer(pretty_exceptions_enable=False)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    name: str = typer.Option(
        "",
        "--name",
        help="Tune parent run name (default: tune-<experiment>)",
    ),
    parent_id: str | None = typer.Option(
        None,
        "--parent-id",
        help="MLflow run id to attach the whole sweep under",
    ),
    subsample: int | None = typer.Option(
        None,
        "--subsample",
        help="Forwarded to train: sub sample of dataset for testing",
    ),
    progress: bool = typer.Option(
        True,
        "--progress/--no-progress",
        help="Forwarded to train: show Epoch/Example progress bars",
    ),
    gpu: bool = typer.Option(
        True,
        "--gpu/--no-gpu",
        help="Forwarded to train: use GPU as device",
    ),
    tracking_uri: str | None = typer.Option(
        None,
        "--tracking-uri",
        help="Forwarded to train: override MLflow tracking URI",
    ),
    artifact_loc: Path | None = typer.Option(
        None,
        "--artifact-loc",
        help="Forwarded to train: override artifact storage location",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the resolved grid (run count and every run name) and launch nothing",
    ),
) -> None:
    """Sweep a hyperparameter grid over the experiment's config values."""
    from config.env import load_env
    from config.loader import read_experiment_name
    from config.tune_spec import (
        combination_name,
        default_base_config,
        grid,
        load_sweep,
        render_config,
        validate_sweep,
    )
    from runtime.run_lifecycle import create_run

    experiment: str = ctx.find_root().obj["experiment_name"]

    spec = load_sweep(experiment)
    validate_sweep(spec)
    combos = grid(spec)
    names = [combination_name(combo) for combo in combos]

    mlflow_experiment = read_experiment_name(experiment)
    parent_name = name or f"tune-{experiment}"

    if dry_run:
        typer.echo(f"Sweep over {experiment!r} ({mlflow_experiment}):")
        typer.echo(f"Run count: {len(combos)}")
        for run_name in names:
            typer.echo(run_name)
        return

    env = load_env(
        overrides={
            k: v
            for k, v in {
                "tracking_uri": tracking_uri,
                "artifact_loc": artifact_loc,
            }.items()
            if v is not None
        }
    )
    parent_run = (
        parent_id
        if parent_id
        else create_run(
            env=env,
            experiment_name=mlflow_experiment,
            run_name=parent_name,
        )
    )

    base = default_base_config(experiment)
    for combo in combos:
        run_name = combination_name(combo)
        config_bytes = render_config(experiment, combo, base_config=base)
        fd, tmp_path = tempfile.mkstemp(suffix=".py", prefix="tune-config-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(config_bytes)
            cmd = [
                sys.executable,
                "-m",
                "main",
                "train",
                "-e",
                experiment,
                "--parent-id",
                parent_run,
                "--config-file",
                tmp_path,
            ]
            cmd += _passthrough(subsample, progress, gpu, tracking_uri, artifact_loc)
            completed = subprocess.run(cmd, cwd=_repo_root())
            if completed.returncode != 0:
                raise RuntimeError(
                    f"train launch for {run_name!r} failed with exit code "
                    f"{completed.returncode}; sweep aborted"
                )
        finally:
            os.unlink(tmp_path)


def _passthrough(
    subsample: int | None,
    progress: bool,
    gpu: bool,
    tracking_uri: str | None,
    artifact_loc: Path | None,
) -> list[str]:
    """The AD7 whitelist: exactly these train flags, nothing else.

    ``--runtime``, ``--dtype``, and ``--compile`` are deliberately cut
    (plan v2.6a / proposal AD7).
    """
    args: list[str] = []
    if subsample is not None:
        args += ["--subsample", str(subsample)]
    args.append("--progress" if progress else "--no-progress")
    args.append("--gpu" if gpu else "--no-gpu")
    if tracking_uri is not None:
        args += ["--tracking-uri", tracking_uri]
    if artifact_loc is not None:
        args += ["--artifact-loc", str(artifact_loc)]
    return args


def _repo_root() -> Path:
    from utils.get_root_dir import get_root_dir

    return get_root_dir(markers=("pyproject.toml",))
