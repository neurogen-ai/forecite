#!/usr/bin/env python3
from pathlib import Path

import typer

from neurogen.apps import (
    cache,
    deploy,
    describe,
    engineer,
    eval,
    image,
    init,
    source,
    train,
    tune,
)
from neurogen.apps.preprocess import main as preprocess_main
from neurogen.config.loader import resolve_experiment, resolve_experiment_name
from neurogen.project import ensure_importable, resolve_project, set_project_override

app = typer.Typer(pretty_exceptions_enable=False)
app.add_typer(describe, name="describe")
app.add_typer(source, name="source")
# Register the preprocess command directly: a single-command sub-Typer would
# otherwise become a click Group that swallows the positional ORIGIN argument
# (pre-existing bug with the callback-only pattern).
app.command(name="preprocess")(preprocess_main)
app.command(name="init")(init.main)
app.command(name="deploy")(deploy.main)
app.add_typer(engineer, name="engineer")
app.add_typer(eval, name="eval")
app.add_typer(cache, name="cache")
app.add_typer(image, name="image")
# app.add_typer(chat, name="chat")
app.add_typer(train, name="train")
app.add_typer(tune, name="tune")


@app.callback()
def main(
    ctx: typer.Context,
    experiment: str | None = typer.Option(
        None,
        "--experiment",
        "-e",
        help="Experiment: a project name, a dotted module, neurogen:builtin, "
        "or a path to a .py file (overrides the project config.toml)",
    ),
    project: Path | None = typer.Option(
        None,
        "--project",
        help="Path to a neurogen project root (overrides upward discovery)",
    ),
    settings: str | None = typer.Option(
        None,
        "--settings",
        help="Machine settings document: a local path, file://, http(s)://, "
        "s3://, or mlflow://<run_id>/<artifact_path>; replaces the project "
        "config.toml. mlflow:// also needs --tracking-uri or "
        "MLFLOW_TRACKING_URI",
    ),
) -> None:
    """Root callback: resolve the project and experiment for subcommands."""
    try:
        resolved_project = resolve_project(project)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if resolved_project is not None:
        set_project_override(resolved_project)
        # Section 7.4: prepend the project root so project code imports
        # directly, with no editable install.
        ensure_importable(resolved_project)

    spec = experiment
    if spec is None:
        try:
            spec = resolve_experiment_name(None, project=resolved_project)
        except ValueError:
            spec = None

    ref = None
    if spec is not None:
        try:
            ref = resolve_experiment(spec, project=resolved_project)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

    ctx.obj = {
        "experiment_name": ref.name if ref is not None else None,
        "experiment": ref,
        "experiment_spec": spec,
        "project": resolved_project,
        # Stored raw: commands that do not need machine settings never fetch
        # this source, so root/subcommand --help stays offline and SDK-free.
        "settings": settings,
    }


if __name__ == "__main__":
    app()
