#!/usr/bin/env python3
import tomllib
import typer

from neurogen.apps import cache, describe, engineer, eval, train, tune
from neurogen.apps.preprocess import main as preprocess_main
from neurogen.config.loader import available_experiments, resolve_experiment_name
from neurogen.utils.get_root_dir import get_root_dir

app = typer.Typer(pretty_exceptions_enable=False)
app.add_typer(describe, name="describe")
# Register the preprocess command directly: a single-command sub-Typer would
# otherwise become a click Group that swallows the positional ORIGIN argument
# (pre-existing bug with the callback-only pattern).
app.command(name="preprocess")(preprocess_main)
app.add_typer(engineer, name="engineer")
app.add_typer(eval, name="eval")
app.add_typer(cache, name="cache")
# app.add_typer(chat, name="chat")
app.add_typer(train, name="train")
app.add_typer(tune, name="tune")


def _toml_experiment() -> str | None:
    try:
        path = get_root_dir(markers=("pyproject.toml",)) / "config" / "config.toml"
        with open(path, "rb") as f:
            data = tomllib.load(f)
        return data.get("experiment")
    except Exception:
        return None


@app.callback()
def main(
    ctx: typer.Context,
    experiment: str | None = typer.Option(
        None,
        "--experiment",
        "-e",
        help="Experiment module name (overrides config/config.toml)",
    ),
) -> None:
    """Root callback: resolve the experiment name and stash it for subcommands."""
    name = resolve_experiment_name(experiment or _toml_experiment())
    if name not in available_experiments():
        raise typer.BadParameter(
            f"Unknown experiment {name!r}. Available: {available_experiments()}"
        )
    ctx.obj = {"experiment_name": name}


if __name__ == "__main__":
    app()
