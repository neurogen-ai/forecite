"""The tune app: grid sweeps over experiment config values (v2.6a).

Module scope stays import-light per the lazy-import boundary
(``docs/design/lazy-import-boundary.md``): the sweep-spec library and the
MLflow run machinery are deferred into the command body.
"""

from __future__ import annotations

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
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the resolved grid (run count and every run name) and launch nothing",
    ),
) -> None:
    """Sweep a hyperparameter grid over the experiment's config values."""
    from config.loader import read_experiment_name
    from config.tune_spec import combination_name, grid, load_sweep, validate_sweep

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

    raise NotImplementedError("tune launches arrive in the next commit")
