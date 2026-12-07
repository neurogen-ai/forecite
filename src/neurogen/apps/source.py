"""Source discovery and diagnostics.

The source app is read-only. ``source list`` shows what the machine settings
define without validating each section; ``source check`` resolves exactly one
loc through the same lazy resolver used by train, eval, and the data apps.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import typer

from neurogen.config.env import Env, load_env_for_ctx
from neurogen.data.sources import (
    Purpose,
    SourceConfigError,
    SourceHandler,
    SourceNotFoundError,
    resolve_source,
)

app = typer.Typer(
    pretty_exceptions_enable=False,
    no_args_is_help=True,
)


def _env(ctx: typer.Context) -> Env:
    """Load machine settings without resolving or validating a source."""
    return load_env_for_ctx(ctx.find_root().obj)


def _section_summary(name: str, section: object) -> str:
    """One-line, non-validating summary of a configured source section."""
    if not isinstance(section, dict):
        return f"not a table: {type(section).__name__}"
    if name == "local":
        base_dir = section.get("base_dir")
        return f"base_dir={base_dir!r}" if base_dir is not None else "base_dir=<unset>"
    if name == "modal":
        volume = section.get("volume")
        return f"volume={volume!r}" if volume is not None else "volume=<unset>"
    if name == "s3":
        endpoint = section.get("endpoint_url")
        region = section.get("region", "auto")
        path_style = section.get("path_style", True)
        staging = section.get("staging_dir")
        return (
            f"endpoint_url={endpoint!r} region={region!r} "
            f"path_style={path_style!r} staging_dir={staging!r}"
        )
    keys = ", ".join(sorted(str(key) for key in section))
    return f"keys={keys}" if keys else "empty"


def _list_payload(env: Env) -> dict[str, Any]:
    """Build the JSON-ready section listing without touching a handler."""
    source = env.source
    sections: dict[str, dict[str, Any]] = {}
    for name, section in sorted(source.items()):
        if name == "default" or not isinstance(section, dict):
            continue
        sections[name] = {
            "summary": _section_summary(name, section),
            "keys": sorted(str(key) for key in section),
        }
    return {
        "default": str(source.get("default", "local")),
        "sections": sections,
    }


def _print_list(payload: dict[str, Any]) -> None:
    typer.echo(f"default: {payload['default']}")
    sections = payload["sections"]
    if not sections:
        typer.echo("configured source sections: none")
        return
    for name, info in sections.items():
        typer.echo(f"[source.{name}]: {info['summary']}")


def _check_payload(handler: SourceHandler, path: Path) -> dict[str, Any]:
    """Source metadata plus the resolved path facts."""
    files = sorted(path.glob("*.par*")) if path.is_dir() else []
    payload = handler.describe()
    payload.update(
        {
            "resolved_path": str(path),
            "exists": path.exists(),
            "is_dir": path.is_dir(),
            "parquet_files": len(files),
        }
    )
    return payload


def _print_check(payload: dict[str, Any]) -> None:
    labels = (
        ("loc", "loc"),
        ("backend", "backend"),
        ("name", "name"),
        ("dataset", "dataset"),
        ("config_section", "config"),
        ("purpose", "purpose"),
        ("resolved_path", "resolved path"),
        ("exists", "exists"),
        ("is_dir", "directory"),
        ("parquet_files", "parquet files"),
    )
    for key, label in labels:
        value = payload.get(key)
        if value is None:
            continue
        typer.echo(f"{label}: {value}")


@app.command("list")
def list_sources(
    ctx: typer.Context,
    as_json: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON"
    ),
) -> None:
    """Show the default source and configured source sections."""
    payload = _list_payload(_env(ctx))
    if as_json:
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
        return
    _print_list(payload)


@app.command("check")
def check_source(
    ctx: typer.Context,
    loc: str = typer.Argument(
        ...,
        help="Dataset loc: a bare name, local:<name>, modal:<name>, "
        "modal://<volume>/<name>, or s3://<bucket>[/<prefix>]",
    ),
    dataset: str | None = typer.Option(
        None,
        "--dataset",
        "-d",
        help="Optional split label such as train or val",
    ),
    purpose: str = typer.Option(
        "input",
        "--purpose",
        help="input checks that the dataset exists; output allows a new path",
    ),
    backend: str | None = typer.Option(
        None,
        "--backend",
        help="Force a backend for a bare loc (local, modal, or s3)",
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON"
    ),
) -> None:
    """Resolve one source loc and report where its data lands."""
    if purpose not in {"input", "output"}:
        raise typer.BadParameter("--purpose must be input or output")
    env = _env(ctx)
    try:
        handler = resolve_source(
            loc,
            env,
            purpose=cast(Purpose, purpose),
            dataset=dataset,
            backend=backend,
        )
        path = handler.resolve()
    except (SourceConfigError, SourceNotFoundError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    payload = _check_payload(handler, path)
    if as_json:
        typer.echo(json.dumps(payload, indent=2, sort_keys=True))
        return
    _print_check(payload)
