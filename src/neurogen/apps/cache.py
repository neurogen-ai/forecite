"""Disk-cache management for the shared dataset IPC cache.

Fully nouned: every action is a subcommand (``cache list``, ``cache build``,
``cache remove``), and a bare ``cache`` prints help. The hot cache is shared
across experiments, so each manifest records the requesting experiment and
``remove`` selects by cache dir name or by manifest experiment.
"""

from __future__ import annotations

import json
import os
import shutil
from logging import getLogger
from pathlib import Path

import typer

from neurogen.utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)

# Noun-only app: no callback, so every action is a subcommand. Bare `cache`
# shows help rather than a "missing command" error.
app = typer.Typer(
    pretty_exceptions_enable=False,
    no_args_is_help=True,
)


def _experiment_stem(ctx: typer.Context) -> str:
    """The root callback's resolved experiment stem."""
    obj = ctx.find_root().obj
    stem = obj.get("experiment_name") if isinstance(obj, dict) else None
    if not stem:
        raise typer.BadParameter(
            "No experiment resolved; run through the root command with "
            "--experiment/-e or set 'experiment' in the project config.toml"
        )
    return stem


def _source_label(entry: dict[str, object]) -> str:
    """Table label for a remote source, ``-`` for a local-only cache."""
    source = entry.get("remote_source")
    if not isinstance(source, dict):
        return "-"
    bucket = str(source.get("bucket") or "")
    prefix = str(source.get("prefix") or "").strip("/")
    return f"s3://{bucket}/{prefix}" if prefix else f"s3://{bucket}"


def _row(entry: dict[str, object]) -> tuple[str, ...]:
    """Render one ``describe_cache`` entry as table cells."""
    remote = "remote_source" in entry
    return (
        str(entry["name"]),
        str(entry["experiment"] or "-"),
        str(entry["rows"]),
        str(entry["size"]),
        _source_label(entry),
        str(entry["staged_size"]) if remote else "-",
        str(entry["object_count"]) if remote else "-",
        str(entry["written_at"]),
        str(entry["last_read"]),
    )


def _entry_json(entry: dict[str, object]) -> dict[str, object]:
    """JSON form of one cache entry, keeping local-only keys unchanged."""
    payload: dict[str, object] = {
        "name": entry["name"],
        "path": str(entry["path"]),
        "experiment": entry["experiment"],
        "rows": entry["rows"],
        "size": entry["size"],
        "written_at": entry["written_at"],
        "last_read": entry["last_read"],
    }
    if "remote_source" in entry:
        payload["remote_source"] = entry["remote_source"]
        payload["staged_size"] = entry["staged_size"]
        payload["object_count"] = entry["object_count"]
    return payload


@app.command("list")
def list_caches(
    experiment: str | None = typer.Option(
        None,
        "--experiment",
        help="Only list caches whose manifest experiment matches",
    ),
    as_json: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON"
    ),
) -> None:
    """List the hot dataset caches."""
    from neurogen.data.datasets.ipc_cache import (
        cache_root,
        describe_cache,
        list_cache_dirs,
    )

    root = cache_root().resolve()
    entries = [describe_cache(path) for path in list_cache_dirs()]
    if experiment is not None:
        entries = [
            entry for entry in entries if entry["experiment"] == experiment
        ]

    if as_json:
        typer.echo(
            json.dumps(
                {
                    "cache_root": str(root),
                    "caches": [_entry_json(entry) for entry in entries],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    typer.echo(f"cache root: {root}")
    if not entries:
        typer.echo("no caches")
        return

    headers = (
        "NAME",
        "EXPERIMENT",
        "ROWS",
        "SIZE",
        "SOURCE",
        "STAGED",
        "OBJECTS",
        "WRITTEN",
        "LAST READ",
    )
    cells = [_row(entry) for entry in entries]
    widths = [
        max(len(header), *(len(cell[index]) for cell in cells))
        for index, header in enumerate(headers)
    ]
    typer.echo(
        "  ".join(
            header.ljust(width)
            for header, width in zip(headers, widths, strict=True)
        )
    )
    for cell in cells:
        typer.echo(
            "  ".join(
                value.ljust(width)
                for value, width in zip(cell, widths, strict=True)
            )
        )


@app.command("build")
def build_cache(ctx: typer.Context) -> None:
    """Warm the hot caches for the configured experiment.

    A remote dataset location is staged while the experiment's datasets are
    constructed; a staging failure aborts the command before that dataset's
    IPC cache is written.
    """
    from neurogen.config.env import load_env_for_ctx
    from neurogen.config.loader import (
        experiment_ref,
        load_experiment,
        load_experiment_from_path,
    )
    from neurogen.data.datasets.ipc_cache import EXPERIMENT_ENV_VAR, cache_root
    from neurogen.training.pipeline._common import build_run_context

    ref = experiment_ref(ctx.find_root().obj)
    if ref is None:
        raise typer.BadParameter(
            "No experiment resolved; run through the root command with "
            "--experiment/-e"
        )
    # Scope every manifest written during construction to this experiment.
    os.environ[EXPERIMENT_ENV_VAR] = ref.name
    env = load_env_for_ctx(ctx.find_root().obj)
    runtime = build_run_context(gpu=False)
    # The build side effect is the point: experiment construction warms every
    # dataset cache and the ipc_cache INFO logs report what was written.
    if ref.builtin:
        load_experiment(ref.name, runtime, env=env)
    else:
        load_experiment_from_path(ref.source, runtime, env=env)
    typer.echo(f"cache root: {cache_root().resolve()}")


@app.command("remove")
def remove_caches(
    all_caches: bool = typer.Option(
        False, "--all", help="Remove every cache"
    ),
    names: list[str] = typer.Option(
        [], "--name", help="Cache dir name to remove; repeatable"
    ),
    experiments: list[str] = typer.Option(
        [], "--experiment", help="Manifest experiment to remove; repeatable"
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip the confirmation prompt"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show what would be removed"
    ),
) -> None:
    """Remove hot dataset caches selected by name or experiment.

    Staged source files are removed only when no remaining cache references
    the same staging directory. Remote objects are never touched.
    """
    from neurogen.data.datasets.ipc_cache import (
        describe_cache,
        list_cache_dirs,
        staging_dirs,
    )

    if not (all_caches or names or experiments):
        raise typer.BadParameter(
            "Provide a selector: --all, --name, or --experiment"
        )

    wanted_names = set(names)
    wanted_experiments = set(experiments)
    entries = [describe_cache(path) for path in list_cache_dirs()]
    selected = [
        entry
        for entry in entries
        if all_caches
        or entry["name"] in wanted_names
        or entry["experiment"] in wanted_experiments
    ]
    if not selected:
        typer.echo("no caches matched")
        return

    selected_paths = {entry["path"] for entry in selected}
    staging_by_cache = {
        entry["path"]: staging_dirs(entry["path"]) for entry in entries
    }
    kept_staging = {
        staging
        for entry in entries
        if entry["path"] not in selected_paths
        for staging in staging_by_cache[entry["path"]]
    }
    staged_dirs: list[Path] = []
    for entry in selected:
        for staging in staging_by_cache[entry["path"]]:
            if staging not in kept_staging and staging not in staged_dirs:
                staged_dirs.append(staging)

    for entry in selected:
        typer.echo(
            f"  {entry['name']} (experiment={entry['experiment'] or '-'}) "
            f"rows={entry['rows']} size={entry['size']}"
        )
    if dry_run:
        suffix = (
            f" and {len(staged_dirs)} staged source(s)" if staged_dirs else ""
        )
        typer.echo(
            f"dry run: would remove {len(selected)} cache(s){suffix}"
        )
        return

    typer.echo(
        "warning: deleting a cache that a running job has memory-mapped can "
        "crash that job"
    )
    if not yes:
        typer.confirm(f"Remove {len(selected)} cache(s)?", abort=True)
    for entry in selected:
        shutil.rmtree(entry["path"])
    for staging in staged_dirs:
        if staging.exists():
            shutil.rmtree(staging)
    removed = f"removed {len(selected)} cache(s)"
    if staged_dirs:
        removed += f" and {len(staged_dirs)} staged source(s)"
    typer.echo(removed)


if __name__ == "__main__":
    app()
