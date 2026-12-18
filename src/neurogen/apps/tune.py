"""The tune app: grid sweeps over experiment config values (v2.6a).

A sweep is declared in the project's ``<package>/config/tune.py`` as either a
dict of lists (one cartesian product) or a list of dicts of lists (each dict's
cartesian product, concatenated in list order; stages never cross-multiply).

Module scope stays import-light per the lazy-import boundary
(``docs/design/lazy-import-boundary.md``): the sweep-spec library and the
MLflow run machinery are deferred into the command body.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from logging import getLogger
from pathlib import Path

import typer

from neurogen.utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)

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
    samples: int = typer.Option(
        1,
        "--samples",
        min=1,
        help="Seed-offset replicates per combination; > 1 needs a seeded base config",
    ),
    config: str | None = typer.Option(
        None,
        "--config",
        help="Base instance config source the sweep reads: a path, file://, "
        "http(s)://, s3://, mlflow://<run_id>/<artifact_path>, or - for "
        "stdin; omit to use the experiment's base config",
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
    artifact_uri: str | None = typer.Option(
        None,
        "--artifact-uri",
        help="Forwarded to train: override artifact URI (mlflow:// or an s3://bucket/prefix URL)",
    ),
    runtime_name: str | None = typer.Option(
        None,
        "--runtime",
        help="Forwarded to train: execution backend (local or modal)",
    ),
    early_stop: list[str] = typer.Option(
        [],
        "--early-stop",
        help="Forwarded to train: enable early stopping and watch this "
        "metric spec as "
        "name[:t=threshold[,p=patience][,m=mode[:selector]]]; repeatable",
    ),
    early_stop_threshold: float = typer.Option(
        0.05,
        "--early-stop-threshold",
        help="Forwarded to train: default relative threshold",
    ),
    early_stop_patience: int = typer.Option(
        5,
        "--early-stop-patience",
        min=1,
        help="Forwarded to train: default patience (evaluations)",
    ),
    early_stop_mode: str = typer.Option(
        "all_any_epoch",
        "--early-stop-mode",
        help="Forwarded to train: default reference baseline mode for "
        "specs without m=: all_any_epoch | all_to_epoch | all_at_epoch | "
        "align_to_best:<metric> | align_to_best_at_epoch:<metric>",
    ),
    early_stop_auto_parent: bool = typer.Option(
        True,
        "--early-stop-auto-parent/--no-early-stop-auto-parent",
        help="Forwarded to train: include the current run's parent id",
    ),
    early_stop_parent_id: list[str] = typer.Option(
        [],
        "--early-stop-parent-id",
        help="Forwarded to train: reference parent run id; repeatable",
    ),
    early_stop_run_name: list[str] = typer.Option(
        [],
        "--early-stop-run-name",
        help="Forwarded to train: reference run name; repeatable",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print the resolved grid (run count and every run name) and launch nothing",
    ),
) -> None:
    """Sweep hyperparameter overrides over the experiment's config values."""
    from neurogen.config.env import load_env_for_ctx
    from neurogen.config.loader import (
        experiment_ref,
        read_config_bytes,
        read_experiment_name_from_source,
        resolve_experiment,
    )
    from neurogen.config.source import (
        base_config_source,
        resolve_config_source,
        run_provenance_tags,
    )
    from neurogen.config.tune_spec import (
        combination_name,
        grid,
        load_sweep,
        render_config,
        validate_sweep,
    )
    from neurogen.runtime.run_lifecycle import create_run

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
    experiment: str = root_obj["experiment_name"]
    # ``ctx.obj["project"]`` is a resolved ``neurogen.project.Project``; the
    # child's ``--project`` flag takes a path, so pass its ``root``.
    project = root_obj.get("project")
    project_root = project.root if project is not None else None
    experiment_spec = root_obj.get("experiment_spec") or experiment
    # The root callback stores ``--settings`` raw. Children run from
    # ``_launch_root()``, so a plain local path must be absolute before it is
    # forwarded; URI forms keep their original spelling.
    child_settings = _child_settings_source(root_obj.get("settings"))

    ref = experiment_ref(root_obj)
    if ref is None:
        ref = resolve_experiment(experiment_spec, project=project)

    if config is not None:
        if ref.config_module is None:
            raise typer.BadParameter(
                f"--config needs an experiment that imports a config module; "
                f"{ref.module!r} has inline config"
            )
        try:
            base = resolve_config_source(config, env=env)
        except (ValueError, OSError) as exc:
            raise typer.BadParameter(str(exc)) from exc
    else:
        try:
            base_bytes = read_config_bytes(ref)
        except (ValueError, OSError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        if base_bytes is None:
            raise typer.BadParameter(
                f"Experiment {experiment!r} has inline config; tune needs a "
                "module-level instance config to splice sweep values into"
            )
        base = base_config_source(base_bytes, ref.config_module)
    base_bytes = base.data

    spec = load_sweep(experiment, project=project)
    validate_sweep(spec, base_config=base_bytes)
    combos = grid(spec)
    names = [combination_name(combo) for combo in combos]

    mlflow_experiment = read_experiment_name_from_source(
        ref.source.read_bytes(), base_bytes
    )
    parent_name = name or f"tune-{experiment}"

    base_seed = _base_seed(base_bytes)
    if base_seed is None:
        raise typer.BadParameter(
            f"{experiment}'s base config declares seed = None (unseeded); "
            "a sweep needs a seeded config because replicates that differ "
            "only by runtime nondeterminism are statistically useless"
        )

    # Validate the early-stop metric names against the base config's
    # directions before any run (parent or child) is spawned.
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
            build_early_stop_config(
                specs=early_stop,
                threshold=early_stop_threshold,
                patience=early_stop_patience,
                parent_ids=early_stop_parent_id,
                run_names=early_stop_run_name,
                directions=extract_top_directions(base_bytes),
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

    run_count = len(combos) * samples
    if dry_run:
        typer.echo(f"Sweep over {experiment!r} ({mlflow_experiment}):")
        typer.echo(f"Run count: {run_count}")
        for comb_name in names:
            if samples == 1:
                typer.echo(comb_name)
            else:
                typer.echo(f"{comb_name} (sub-parent)")
                for i in range(1, samples + 1):
                    typer.echo(f"  {comb_name}-sample-{i}")
        return

    base_tags = run_provenance_tags("tune", base.location, base.sha256)
    parent_run = (
        parent_id
        if parent_id
        else create_run(
            env=env,
            experiment_name=mlflow_experiment,
            run_name=parent_name,
            tags=base_tags,
        )
    )

    failures: list[tuple[str, int]] = []
    for combo in combos:
        run_name = combination_name(combo)
        launch_parent = parent_run
        if samples > 1:
            # A sub-parent per combination; the N sample runs nest under it.
            launch_parent = create_run(
                env=env,
                experiment_name=mlflow_experiment,
                run_name=run_name,
                parent_id=parent_run,
                tags=base_tags,
            )
        for sample in range(1, samples + 1):
            overrides = dict(combo)
            if samples > 1:
                # The base config's seed belongs to sample 1 (no offset);
                # subsequent replicates offset from it.
                overrides["seed"] = base_seed + sample - 1
            config_bytes = render_config(
                experiment, overrides, base_config=base_bytes
            )
            fd, tmp_path = tempfile.mkstemp(suffix=".py", prefix="tune-config-")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(config_bytes)
                cmd = [
                    sys.executable,
                    "-m",
                    "neurogen",
                ]
                # The project flag precedes the experiment flag, and the
                # experiment flag precedes the `train` subcommand, or Click
                # rejects the options as belonging to the subcommand.
                if project_root is not None:
                    cmd += ["--project", str(project_root)]
                if child_settings is not None:
                    cmd += ["--settings", child_settings]
                cmd += [
                    # Re-resolve the same experiment form in the child so the
                    # config_override identity matches the parent's run.
                    "-e",
                    experiment_spec,
                    "train",
                    "--parent-id",
                    launch_parent,
                ]
                if samples > 1:
                    # Same naming scheme as the 1-sample runs: the sub-parent
                    # carries the combination name and each replicate appends
                    # -sample-N.
                    cmd += ["--name", f"{run_name}-sample-{sample}"]
                else:
                    # The run itself carries the combination name (train's
                    # CLI requires a run name; the proposal's auto-naming).
                    cmd += ["--name", run_name]
                cmd += ["--config", tmp_path]
                cmd += _passthrough(
                    progress,
                    gpu,
                    tracking_uri,
                    artifact_uri,
                    runtime_name,
                    early_stop,
                    early_stop_threshold,
                    early_stop_patience,
                    early_stop_parent_id,
                    early_stop_run_name,
                    early_stop_mode,
                    early_stop_auto_parent,
                )
                # `python -m neurogen` cannot resolve this checkout's package
                # from the repo root alone; without PYTHONPATH it would import
                # an installed (stale) copy from site-packages. Pin the launch
                # root and, for a source checkout, its src/ dir.
                child_env = os.environ.copy()
                child_env["PYTHONPATH"] = _child_pythonpath(_launch_root())
                completed = subprocess.run(cmd, cwd=_launch_root(), env=child_env)
                if completed.returncode != 0:
                    label = (
                        run_name
                        if samples == 1
                        else f"{run_name}-sample-{sample}"
                    )
                    logger.error(
                        "tune: train launch %r failed with exit code %d; "
                        "continuing",
                        label,
                        completed.returncode,
                    )
                    failures.append((label, completed.returncode))
            finally:
                os.unlink(tmp_path)

    if failures:
        logger.error(
            "tune: %d of %d train launches failed; sweep completed",
            len(failures),
            run_count,
        )
        raise typer.Exit(code=1)


def _base_seed(base_config: bytes | Path) -> int | None:
    """The literal module-level ``seed`` of the base config (None = unseeded)."""
    if isinstance(base_config, bytes):
        source, label = base_config.decode("utf-8"), "<config source>"
    else:
        source, label = base_config.read_text(encoding="utf-8"), str(base_config)
    tree = ast.parse(source)
    for node in tree.body:
        target = value = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        if isinstance(target, ast.Name) and target.id == "seed" and value is not None:
            if isinstance(value, ast.Constant) and (value.value is None or isinstance(value.value, int)):
                return value.value
            if (
                isinstance(value, ast.UnaryOp)
                and isinstance(value.op, (ast.USub, ast.UAdd))
                and isinstance(value.operand, ast.Constant)
                and isinstance(value.operand.value, int)
            ):
                return -value.operand.value if isinstance(value.op, ast.USub) else value.operand.value
            raise ValueError(
                f"{label} does not declare a literal module-level ``seed``"
            )
    raise ValueError(f"{label} does not declare a literal module-level ``seed``")


def _passthrough(
    progress: bool,
    gpu: bool,
    tracking_uri: str | None,
    artifact_uri: str | None,
    runtime_name: str | None,
    early_stop: list[str],
    early_stop_threshold: float,
    early_stop_patience: int,
    early_stop_parent_id: list[str],
    early_stop_run_name: list[str],
    early_stop_mode: str = "all_any_epoch",
    early_stop_auto_parent: bool = True,
) -> list[str]:
    """The AD7 whitelist: exactly these train flags, nothing else.

    ``--runtime`` is forwarded when given so a sweep can dispatch its train
    runs to Modal; ``--compile`` stays cut (plan v2.6a / proposal AD7).
    Numerics are experiment-level now, so there is no ``--dtype`` to forward.
    """
    args: list[str] = []
    args.append("--progress" if progress else "--no-progress")
    args.append("--gpu" if gpu else "--no-gpu")
    if tracking_uri is not None:
        args += ["--tracking-uri", tracking_uri]
    if artifact_uri is not None:
        args += ["--artifact-uri", artifact_uri]
    if runtime_name is not None:
        args += ["--runtime", runtime_name]
    if early_stop:
        for spec in early_stop:
            args += ["--early-stop", spec]
        args += ["--early-stop-threshold", str(early_stop_threshold)]
        args += ["--early-stop-patience", str(early_stop_patience)]
        for parent_id_value in early_stop_parent_id:
            args += ["--early-stop-parent-id", parent_id_value]
        for run_name_value in early_stop_run_name:
            args += ["--early-stop-run-name", run_name_value]
        from neurogen.training.callbacks.early_stop import (
            EarlyStopMode,
            parse_mode_token,
        )

        try:
            forwarded_mode, _ = parse_mode_token(early_stop_mode)
        except ValueError:
            # Let train surface the invalid mode with its own error message.
            args += ["--early-stop-mode", early_stop_mode]
        else:
            if forwarded_mode is not EarlyStopMode.all_any_epoch:
                args += ["--early-stop-mode", early_stop_mode]
        if not early_stop_auto_parent:
            args.append("--no-early-stop-auto-parent")
    return args


def _child_settings_source(settings: object) -> str | None:
    """Forward the root ``--settings`` value in a child-safe form.

    A plain local path is resolved against the parent invocation's working
    directory because children run from ``_launch_root()``; ``file://``,
    ``http(s)://``, ``s3://`` and ``mlflow://`` specs are already absolute and
    are forwarded verbatim.
    """
    if not isinstance(settings, str) or not settings:
        return None
    if "://" in settings:
        return settings
    return str(Path(settings).expanduser().resolve())


def _launch_root() -> Path:
    """The directory a sweep's child train process runs from.

    The resolved project root, or the working directory when there is none.
    """
    from neurogen.project import resolve_project

    project = resolve_project()
    return project.root if project is not None else Path.cwd()


def _child_pythonpath(root: Path) -> str:
    """PYTHONPATH for a sweep child: the launch root plus any ``src/`` tree."""
    parts = [str(root)]
    src = root / "src"
    if src.is_dir():
        parts.append(str(src))
    existing = os.environ.get("PYTHONPATH")
    if existing:
        parts.append(existing)
    return os.pathsep.join(parts)
