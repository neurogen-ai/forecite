from __future__ import annotations

import os
from datetime import datetime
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
from neurogen.apps.preprocess_ops import _parse_ops
from neurogen.utils.logging import setup_logger

if TYPE_CHECKING:
    from neurogen.data.sources import SourceHandler

logger = getLogger(__name__)
_ = setup_logger(logger)

os.environ["TOKENIZERS_PARALLELISM"] = "true"

app = typer.Typer(pretty_exceptions_enable=False)


def _list_ops_callback(
    ctx: typer.Context,
    param: typer.CallbackParam,
    value: bool,
) -> bool:
    """Eagerly list available ops, then exit before origin validation."""
    del param
    if not value:
        return value

    from neurogen.apps.preprocess_listing import render_op_listing
    from neurogen.data.preprocess.discovery import build_op_registry

    root_obj = ctx.find_root().obj
    project = root_obj.get("project") if isinstance(root_obj, dict) else None
    try:
        registry = build_op_registry(project)
        render_op_listing(registry)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    raise typer.Exit()


def _source_handler(
    *,
    env,
    loc: str,
    source_backend: str | None,
    source_opts: list[str],
    source_base_dir: Path | None,
    source_volume: str | None,
):
    from neurogen.data.sources import SourceConfigError, build_source_from_cli

    try:
        return build_source_from_cli(
            env,
            loc=loc,
            source_backend=source_backend,
            source_opts=source_opts,
            source_base_dir=source_base_dir,
            source_volume=source_volume,
        )
    except SourceConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _resolve_origin(
    origin: str,
    *,
    env,
    source_backend: str | None,
    source_opts: list[str],
    source_base_dir: Path | None,
    source_volume: str | None,
) -> tuple[SourceHandler, str]:
    """Map a CLI origin (path or dataset name) to a source handler."""
    from neurogen.data.sources import LocalSourceHandler

    origin_path = Path(origin)
    selected = source_backend or (
        "local"
        if source_base_dir is not None
        else "modal"
        if source_volume is not None
        else str(env.source.get("default", "local"))
    )
    if origin_path.exists() and selected == "local":
        probe = _source_handler(
            env=env,
            loc=".",
            source_backend="local",
            source_opts=source_opts,
            source_base_dir=source_base_dir,
            source_volume=None,
        )
        assert isinstance(probe, LocalSourceHandler)
        try:
            name = str(origin_path.resolve().relative_to(probe.base_dir.resolve()))
        except ValueError as exc:
            raise typer.BadParameter(
                f"Path {origin} is not under the local source base_dir "
                f"{probe.base_dir}"
            ) from exc
        return (
            _source_handler(
                env=env,
                loc=name,
                source_backend="local",
                source_opts=source_opts,
                source_base_dir=source_base_dir,
                source_volume=None,
            ),
            origin_path.stem,
        )
    return (
        _source_handler(
            env=env,
            loc=origin,
            source_backend=source_backend,
            source_opts=source_opts,
            source_base_dir=source_base_dir,
            source_volume=source_volume,
        ),
        origin,
    )


@app.command()
def main(
    ctx: typer.Context,
    origin: str = typer.Argument(
        help="Dataset name or local path under the source base_dir",
    ),
    list_ops: bool = typer.Option(
        False,
        "--list-ops",
        is_eager=True,
        callback=_list_ops_callback,
        help=(
            "List builtin and project preprocess ops grouped by origin and "
            "stage, with their config arguments and descriptions, then exit."
        ),
    ),
    name: str = typer.Option(
        "",
        "--name",
        "-n",
        help='Name of exported dataset; defaults to "<origin>-preprocessed"',
    ),
    ops: list[str] = typer.Option(
        [],
        "--op",
        help=(
            'Pipeline op as "<op>:<token>[,<token>...]", where a token is a '
            "key=value pair. Columns are repeatable col=<name> tokens; the "
            "legacy bare-column alias is removed. Builtin ops: filter-eq, "
            "filter-in, filter-ge, filter-lt, lowercase, trim, "
            "require-terminal-period, filter-language, filter-html-error, "
            "filter-content, mark-language, dropna, tokenise, embed, "
            "byte-encoding. Project ops are discovered under "
            '<package>/preprocess from @preprocess_op("name") decorators. '
            "Keys: col plus any field of the op's config, e.g. suffix (output "
            "becomes <col><suffix>), tokeniser (tokenise), embedder (embed), "
            "val (filter-eq), vals (filter-in), val/value_type "
            "(filter-ge/filter-lt), min_chars/max_sigma (trim). Inline values "
            "are JSON scalars only; lists and objects belong in --kwargs. "
            "Sequence fields take comma shorthand: --op "
            '"filter-in:col=lang,vals=en,de" (a bare token only follows a '
            "sequence key). Repeatable; steps run in the order given, and "
            "dataset-scope ops must come before partition-scope ops. E.g. "
            '--op "lowercase:col=title" --op "trim:col=title,min_chars=20" '
            '--op "tokenise:col=text,suffix=_tok,tokeniser=whitespace".'
        ),
    ),
    op_kwargs: list[str] = typer.Option(
        [],
        "--kwargs",
        help=(
            "Per-op config overrides as '<op>:<body>'. The body is one JSON "
            "object or comma-separated key=value pairs with JSON values, "
            "e.g. --kwargs 'filter-in:{\"vals\": [\"en\", \"de\"]}' or "
            "--kwargs 'filter-in:vals=[\"en\", \"de\"],value_type=\"auto\"'. "
            "The op name must appear exactly once in the pipeline. Repeatable "
            "for different keys on that op; duplicate keys are rejected, "
            "including col/cols aliases and keys already given in --op."
        ),
    ),
    tokeniser_kwargs: list[str] = typer.Option(
        [],
        "--tokeniser-kwargs",
        help=(
            "Constructor kwargs for every tokenise op, as comma-separated "
            "key=value pairs. Repeated keys within this flag use later-wins, "
            "but keys already present in an op's tokeniser_kwargs via --op or "
            "--kwargs are rejected rather than overridden. Values are "
            "JSON-decoded when possible, so batch_size=16 is an int and "
            "device=cpu stays a string; quote a value to force a string, e.g. "
            "--tokeniser-kwargs 'revision=\"20240101\",use_fast=false'."
        ),
    ),
    embedder_kwargs: list[str] = typer.Option(
        [],
        "--embedder-kwargs",
        help=(
            "Constructor kwargs for every embed op, as comma-separated "
            "key=value pairs. Repeated keys within this flag use later-wins, "
            "but keys already present in an op's embedder_kwargs via --op or "
            "--kwargs are rejected rather than overridden. Values are "
            "JSON-decoded when possible, so batch_size=16 is an int and "
            "device=cpu stays a string; quote a value to force a string, e.g. "
            "--embedder-kwargs 'device=cpu,batch_size=16'."
        ),
    ),
    n_partitions: int = typer.Option(
        0,
        "--partitions",
        "-p",
        help="Number of partitions to split the dataset into",
    ),
    rows_per_part: int = typer.Option(
        0,
        "--rows-per-part",
        "-rp",
        help="Rows per partition",
    ),
    compression_level: int = typer.Option(
        1,
        "--compression-level",
        help="zstd compression level",
    ),
    time_col: str = typer.Option(
        "publication_date",
        "--time-col",
        help="Datetime column used by --start-date/--end-date",
    ),
    start_date: datetime | None = typer.Option(
        None,
        "--start-date",
        "-sd",
        help="Start date to filter by, inclusive",
    ),
    end_date: datetime | None = typer.Option(
        None,
        "--end-date",
        "-ed",
        help="End date to filter by, exclusive",
    ),
    assign_id: bool = typer.Option(
        False,
        "--assign-id",
        help="Assign an id column from the row number (default: off)",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Test/Dry run with 500 sample slice of data",
    ),
    max_threads: int = typer.Option(
        8,
        "--max-threads",
        help="Max threads to use, e.g. polars env variable",
    ),
    cache: bool = typer.Option(
        True,
        "--cache/--no-cache",
        help="Cache the filtered dataset before staged ops (default: on)",
    ),
    clear_temp: bool = typer.Option(
        True,
        "--clear-temp",
        help="Delete temp files, whether successful or not",
    ),
    runtime_name: str | None = typer.Option(
        None,
        "--runtime",
        "-r",
        help="Execution backend (local or modal; defaults to [runtime].default)",
    ),
    source_backend: str | None = source_backend_arg(),
    source_opts: list[str] = source_opt_arg(),
    source_base_dir: Path | None = source_base_dir_arg(),
    source_volume: str | None = source_volume_arg(),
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
) -> None:
    """Run the preprocessing pipeline on a dataset.

    Worked example:

        neurogen preprocess <origin> \
            --op "lowercase:col=title" \
            --op "trim:col=title,min_chars=20" \
            --op "dropna:col=title" \
            --op "embed:col=text,col=abstract,embedder=modernbert-base" \
            --kwargs 'embed:embedder_kwargs={"device": "cpu"}'

    Op specs are "<kind>:<token>[,<token>...]", where each token is a
    key=value pair and columns use col=<name>. A bare token is only valid
    after a sequence-valued key, where it adds another list value, e.g.
    --op "filter-in:col=lang,vals=en,de". Inline lists and objects are
    rejected in --op; put them in --kwargs. Filtering, text cleanup,
    tokenising and embedding are all ops; tokeniser= and embedder= live
    inside the op.
    Dataset-scope ops (filters, lowercase, trim, word filters) must come
    before partition-scope ops (dropna, tokenise, embed). Derived column
    names default to <col>_tokens / <col>_embedding / <col>_bytes and can be
    changed with suffix=, e.g. --op "tokenise:col=text,suffix=_tok".
    --start-date/--end-date build filter-ge/filter-lt ops on --time-col and
    run before the user ops.
    """
    if bool(rows_per_part) and bool(n_partitions):
        raise typer.BadParameter(
            "Define partition split with one or the other "
            "(--partitions or --rows-per-part), not both"
        )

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

    source_backend_obj = _source_handler(
        env=env,
        loc=".",
        source_backend=source_backend,
        source_opts=source_opts,
        source_base_dir=source_base_dir,
        source_volume=source_volume,
    )

    if runtime_name is None:
        runtime_name = env.runtime.get("default", "local")

    from neurogen.data.preprocess.pipeline import PreprocessJob
    from neurogen.runtime.factory import build_runtime

    if runtime_name == "modal":
        if "modal" not in env.runtime:
            raise typer.BadParameter(
                "--runtime modal requires a [runtime.modal] section in "
                "config.toml at the project root. See config/config.example.toml."
            )

    runtime = build_runtime(runtime_name, env)

    supported = getattr(runtime, "supported_source_backends", {"local"})
    if source_backend_obj.backend not in supported:
        raise typer.BadParameter(
            f"Runtime {runtime_name!r} does not support source backend "
            f"{source_backend_obj.backend!r}"
        )

    origin_source, base_name = _resolve_origin(
        origin,
        env=env,
        source_backend=source_backend,
        source_opts=source_opts,
        source_base_dir=source_base_dir,
        source_volume=source_volume,
    )

    dest_name = name if name else f"{base_name}-preprocessed"
    destination = _source_handler(
        env=env,
        loc=dest_name,
        source_backend=origin_source.backend,
        source_opts=source_opts,
        source_base_dir=source_base_dir,
        source_volume=source_volume,
    )

    from neurogen.data.preprocess.discovery import build_op_registry

    root_obj = ctx.find_root().obj
    project = root_obj.get("project") if isinstance(root_obj, dict) else None
    try:
        registry = build_op_registry(project)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    steps = _parse_ops(
        ops,
        registry=registry,
        op_kwargs=op_kwargs,
        tokeniser_kwargs=tokeniser_kwargs,
        embedder_kwargs=embedder_kwargs,
    )

    if start_date is not None or end_date is not None:
        from neurogen.data.preprocess import filters
        from neurogen.data.preprocess.steps import OpStep

        prefix: list[OpStep] = []
        if start_date is not None:
            ge_config = filters.FilterGeConfig(
                cols=(time_col,),
                val=start_date.isoformat(),
                value_type="datetime",
            )
            prefix.append(
                OpStep(
                    op="filter-ge",
                    module=filters.__name__,
                    cls="FilterGeOp",
                    config=ge_config.model_dump(mode="json"),
                )
            )
        if end_date is not None:
            lt_config = filters.FilterLtConfig(
                cols=(time_col,),
                val=end_date.isoformat(),
                value_type="datetime",
            )
            prefix.append(
                OpStep(
                    op="filter-lt",
                    module=filters.__name__,
                    cls="FilterLtOp",
                    config=lt_config.model_dump(mode="json"),
                )
            )
        steps = (*prefix, *steps)

    job = PreprocessJob(
        origin=origin_source,
        destination=destination,
        steps=steps,
        n_partitions=n_partitions,
        rows_per_part=rows_per_part,
        compression_level=compression_level,
        assign_id=assign_id,
        dry_run=dry_run,
        cache=cache,
        clear_temp=clear_temp,
        max_threads=max_threads,
        runtime_name=runtime_name,
        params=dict(ctx.params),
    )

    result = runtime.run_preprocess(job)
    logger.info(f"Preprocessed dataset written to {result.resolve()}")


if __name__ == "__main__":
    app()
