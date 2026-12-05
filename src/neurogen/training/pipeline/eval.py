"""Eval job spec and venue-independent execution."""

from __future__ import annotations

import os
import shutil
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import date, datetime
from logging import getLogger
from pathlib import Path
from typing import NamedTuple

import mlflow
import torch
from mlflow.tracking import MlflowClient
from torch.utils.data import DataLoader

from neurogen.config.env import Env, canonical_artifact_uri
from neurogen.config.loader import (
    _EXPERIMENT_CONFIGS_DIR,
    _EXPERIMENTS_DIR,
    load_experiment_from_path,
)
from neurogen.config.override import config_override
from neurogen.data.datasets.ipc_cache import EXPERIMENT_ENV_VAR
from neurogen.data.datasets.types import WindowedDataset
from neurogen.runtime.base import RunResult
from neurogen.runtime.mlflow_auth import check_tracking_access
from neurogen.runtime.run_lifecycle import set_run_name
from neurogen.config.loader import read_experiment_name
from neurogen.training.checkpointing import (
    ArtifactNotFoundError,
    ArtifactProcessor,
    CheckpointRef,
    CompositeArtifactProcessor,
    S3ArtifactProcessor,
)
from neurogen.training.checkpointing.mlflow_store import MLflowArtifactProcessor
from neurogen.training.engine import Engine, ProgressBars
from neurogen.training.pipeline._common import build_run_context
from neurogen.training.pipeline.train import (
    ARTIFACT_URI_VAR,
    CONFIG_ARTIFACT_NAME,
)


logger = getLogger(__name__)


class _DateTimeVals(NamedTuple):
    year: int
    month: int
    day: int


_T_DELTA_MAP = {
    "y": lambda interval: _DateTimeVals(year=interval, month=0, day=0),
}

# Dataset slice for ``eval --dry-run``. Subsample is config-owned, so the dry
# run pins this through the config-override seam rather than ``RunContext``.
_DRY_RUN_SUBSAMPLE = 512


def _dry_run_config(source: bytes) -> bytes:
    """Append a small ``SUBSAMPLE`` override for ``eval --dry-run``.

    The experiment's config module is exec-and-pinned from these bytes, so a
    trailing assignment wins over the module's own ``SUBSAMPLE`` with no
    import-machinery change.
    """
    return source + f"\nSUBSAMPLE = {_DRY_RUN_SUBSAMPLE}\n".encode()


@dataclass(frozen=True, kw_only=True)
class EvalJob:
    """Everything needed to evaluate one training run.

    With ``start_date``/``interval`` (and optional ``end_date``) the run slides
    over time windows; with all of them absent it evaluates the whole
    validation split once.

    ``experiment_name`` is the *training* run's MLflow experiment (needed to
    locate its artifacts); the eval run lands in
    ``<experiment_name>-EVAL`` unless ``eval_experiment_name`` overrides it.
    The eval run itself is created client-side by the runtime wrapper and its
    id passed as ``eval_run_id``.
    """

    run_id: str                 # training run to evaluate
    epoch: int
    start_date: datetime | None = None
    end_date: datetime | None = None
    interval: int | None = None
    interval_unit: str = "y"
    prefix: str = ""
    module_name: str = ""      # experiment stem, for cache and -EVAL naming
    # Real dotted module name for a project experiment (for example
    # ``demo.experiments.foo``). The downloaded artifact bytes still execute;
    # this supplies module identity so relative imports resolve against the
    # installed project package. Empty for builtin and path-based experiments.
    experiment_module: str = ""
    experiment_name: str | None = None  # override for the eval MLflow experiment
    eval_run_id: str = ""
    dry_run: bool = False
    # Explicit ``--artifact-uri`` override for both the experiment file and the
    # checkpoint. Empty means "use the URI the run's config artifact records";
    # eval fails when neither is available instead of defaulting to MLflow.
    artifact_uri: str = ""
    gpu: bool = True
    progress: bool = True
    temp_dir: str = "./.temp/"
    clean_up: bool = False
    config_override: bytes | None = None  # instance-config bytes; None = no override
    # Fully-qualified name of the experiment's instance-config module; the
    # ``config_override`` seam pins it. ``None`` for an inline-config experiment.
    config_module: str | None = None
    # Normalised, redacted config source location and the SHA-256 of the
    # bytes in ``config_override``. Strings only: the Modal wire guard rejects
    # pathlib objects in the payload. Empty when the run carries no config.
    config_source: str = ""
    config_sha256: str = ""
    env: Env
    # ``neurogen.__version__`` of the dispatching client; the container refuses
    # a mismatch (runtime.modal_env.assert_container_version).
    neurogen_version: str = ""
    # ``config.loader.ExperimentRef.builtin``: True means the experiment ships
    # with neurogen; False means project code carried by the project wheel.
    builtin: bool = False
    # Deployed project identity the job expects. Train is strict about a
    # mismatch; eval logs a warning and continues.
    project_name: str = ""
    project_version: str = ""
    # ``project_sha256`` is kept as the short alias used by run tags and the
    # wire helpers; ``project_wheel_sha256`` is the record's field name.
    project_sha256: str = ""
    project_wheel_sha256: str = ""


def _validate(job: EvalJob) -> _DateTimeVals | None:
    """Return the window step, or None for a single full-dataset pass.

    Date arguments are optional as a group: omitting ``start_date`` (and with
    it ``interval``/``end_date``) runs one evaluation epoch over the whole
    validation split instead of sliding time windows.
    """
    if job.start_date is None:
        assert job.interval is None, "Provide a start date with interval"
        assert job.end_date is None, "Provide a start date with end_date"
        return None
    assert job.interval is not None, "Provide an interval"
    assert job.interval_unit in _T_DELTA_MAP, (
        f"Interval unit must be one of: {list(_T_DELTA_MAP.keys())}"
    )
    return _T_DELTA_MAP[job.interval_unit](job.interval)


def _parse_store_bounds(path: Path) -> tuple[date | None, date | None]:
    import ast

    values: dict[str, date] = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        else:
            continue
        if value is None or len(targets) != 1 or not isinstance(targets[0], ast.Name):
            continue
        name = targets[0].id
        if name not in ("_STORE_T_START", "_STORE_T_END"):
            continue
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "date"
            and len(value.args) == 3
        ):
            year, month, day = (ast.literal_eval(a) for a in value.args)
            values[name] = date(year, month, day)
    _start, _end = values.get("_STORE_T_START"), values.get("_STORE_T_END")
    return _start, _end


def _read_local_store_bounds(module_name: str) -> tuple[date | None, date | None]:
    """HOTFIX (one-off data pull): AST-read the vector-store t bounds without
    executing anything (same pattern as ``read_experiment_name``). Returns
    ``(t_start, t_end)``; either may be None when the module doesn't pin it.

    Since the per-experiment config-file refactor, ``_STORE_T_START``/
    ``_STORE_T_END`` live in ``neurogen/config/experiment_configs/<stem>.py``; that
    file is the source of truth and is read first. Experiment files without
    a config file (external/path-loaded modules) fall back to the experiment
    module itself, preserving the pre-refactor behaviour.
    """
    config_path = _EXPERIMENT_CONFIGS_DIR / f"{module_name}.py"
    if config_path.exists():
        start, end = _parse_store_bounds(config_path)
        if start is not None or end is not None:
            return start, end
    module_path = _EXPERIMENTS_DIR / f"{module_name}.py"
    if not module_path.exists():
        return None, None
    return _parse_store_bounds(module_path)


def _apply_store_bounds(
    model: torch.nn.Module,
    t_start: date | None,
    t_end: date | None,
) -> None:
    """HOTFIX: trim every db/dates_buf buffer pair on ``model`` to the given
    corpus range.

    The forward pass scores against the retriever's own ``db``/``dates_buf``
    buffers (epoch days, same unit as ``VectorStoreDataset.dates``), so the
    masked-matmul path honours the trimmed range with no store rebuild. The
    FAISS closure (``_store_search``) searches the untrimmed index and is
    dropped, so a hypothetical no-dates path falls back to the trimmed
    matmul instead of stale rows.
    """
    epoch = date(1970, 1, 1)
    start_ep = float((t_start - epoch).days) if t_start else float("-inf")
    end_ep = float((t_end - epoch).days) if t_end else float("inf")
    for module in model.modules():
        db = getattr(module, "db", None)
        dates = getattr(module, "dates_buf", None)
        if not (
            isinstance(db, torch.Tensor) and isinstance(dates, torch.Tensor)
        ):
            continue
        if db.size(0) != dates.size(0):
            raise ValueError(
                f"{type(module).__name__}: db rows {db.size(0)} != dates rows "
                f"{dates.size(0)}; cannot trim corpus"
            )
        keep = (dates >= start_ep) & (dates < end_ep)
        n_after = int(keep.sum())
        if n_after == 0:
            raise ValueError(
                f"Store bounds [{t_start}, {t_end}) empty the corpus "
                f"({db.size(0)} rows loaded); widen the range"
            )
        module.db = db[keep]
        module.dates_buf = dates[keep]
        if getattr(module, "_store_search", None) is not None:
            module._store_search = None
        logger.info(
            "store-bounds hotfix: trimmed %s db %d -> %d rows to [%s, %s)",
            type(module).__name__,
            db.size(0),
            n_after,
            t_start,
            t_end,
        )


def read_artifact_uri(path: Path) -> str | None:
    """Recover the artifact URI an uploaded config artifact records.

    The artifact is parsed, never executed: it carries the run's instance
    config, and resolving a storage location must not run that code. The last
    module-level ``ARTIFACT_URI`` assignment wins, matching module-execution
    order and the trailing line train appends when it writes the artifact.
    Returns ``None`` when the file declares no recoverable string.
    """
    import ast

    value: ast.expr | None = None
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            targets, assigned = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            # A bare annotation declares a name without updating it, so it must
            # not erase an earlier module-level assignment.
            if node.value is None:
                continue
            targets, assigned = [node.target], node.value
        else:
            continue
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            continue
        if targets[0].id != ARTIFACT_URI_VAR:
            continue
        value = assigned
    if value is None:
        return None
    try:
        literal = ast.literal_eval(value)
    except (TypeError, ValueError):
        return None
    return literal if isinstance(literal, str) and literal else None


def resolve_artifact_uri(
    *,
    explicit: str,
    run_id: str,
    experiment_id: str,
    config_reader: ArtifactProcessor,
    dest: Path,
) -> str:
    """Resolve where a run's artifacts live: explicit, then recorded, else fail.

    ``config_reader`` is the MLflow reader addressed by the configured
    tracking URI. Reading the run's config artifact through MLflow is metadata
    bootstrap: the value it yields, not MLflow, decides the artifact backend.
    A run with no config artifact or no recorded URI fails here rather than
    silently falling back to MLflow.
    """
    if explicit:
        return canonical_artifact_uri(explicit)
    missing = (
        f"No artifact URI recorded for run {run_id} and none supplied. Pass "
        "--artifact-uri (mlflow:// or s3://<bucket>[/<prefix>]) to name where "
        "the run's artifacts live."
    )
    try:
        config_path = config_reader.download_artifact(
            name=CONFIG_ARTIFACT_NAME,
            run_id=run_id,
            experiment_id=experiment_id,
            dest=dest,
        )
    except ArtifactNotFoundError:
        raise ValueError(
            f"Run {run_id} has no {CONFIG_ARTIFACT_NAME!r} artifact (a run "
            f"written before 0.12.0). {missing}"
        ) from None
    artifact_uri = read_artifact_uri(config_path)
    if artifact_uri is None:
        raise ValueError(
            f"The {CONFIG_ARTIFACT_NAME!r} artifact of run {run_id} records no "
            f"{ARTIFACT_URI_VAR} assignment. {missing}"
        )
    return canonical_artifact_uri(artifact_uri)


def build_read_processor(
    *, artifact_uri: str, env: Env, mlflow_reader: ArtifactProcessor
) -> ArtifactProcessor:
    """Build the read stack for a resolved artifact URI.

    An ``s3://`` run reads S3 first and falls back to its MLflow mirror for
    objects written before this release; ``mlflow://`` reads MLflow alone.
    ``mlflow_reader`` is the reader already addressed by the tracking URI, so
    both stacks share one client.
    """
    if artifact_uri == "mlflow://":
        return mlflow_reader
    if not artifact_uri.startswith("s3://"):
        raise ValueError(
            f"Unsupported artifact URI {artifact_uri!r}; use mlflow:// or "
            "s3://<bucket>[/<prefix>]"
        )
    source = env.source.get("s3", {})
    if not isinstance(source, dict) or not source.get("endpoint_url"):
        raise ValueError(
            f"Artifact URI {artifact_uri!r} requires [source.s3].endpoint_url "
            "in machine settings"
        )
    return CompositeArtifactProcessor(
        processors=(
            S3ArtifactProcessor(
                artifact_uri=artifact_uri,
                endpoint_url=source["endpoint_url"],
                region=source.get("region", "auto"),
                path_style=source.get("path_style", True),
            ),
            mlflow_reader,
        )
    )


def run_eval_pipeline(
    job: EvalJob,
    *,
    progress: ProgressBars | None = None,
) -> RunResult:
    """Evaluate a checkpoint over sliding time windows.

    With no date arguments (``start_date is None``) the checkpoint is evaluated
    once over the experiment's full validation split instead.

    Identical on local and Modal.  Prediction exports are written to a local
    temp dir per window and logged to the eval run as ``exports/<year>``
    MLflow artifacts — the export channel on every venue.
    """
    if not job.eval_run_id:
        raise ValueError(
            "EvalJob.eval_run_id is empty: create the eval MLflow run "
            "client-side and replace() it onto the job before dispatching"
        )

    # Record the requesting experiment module in every manifest written while
    # this run builds its datasets (the cache is shared across experiments).
    # EvalJob.experiment_name is the MLflow experiment override, not the
    # module stem, so use module_name to match train and cache build.
    if job.module_name:
        os.environ[EXPERIMENT_ENV_VAR] = job.module_name

    t_delta = _validate(job)

    # "<training-experiment>-EVAL" when the training module is known;
    # otherwise fall back to a run-derived name. ``read_experiment_name`` only
    # reads the builtin experiments directory, so a project experiment's stem
    # (``job.builtin`` False) must not be looked up there.
    training_experiment = (
        read_experiment_name(
            job.module_name, config_source=job.config_override
        )
        if job.module_name and job.builtin
        else None
    )
    mlflow_experiment = job.experiment_name or (
        f"{training_experiment}-EVAL"
        if training_experiment is not None
        else f"eval-{job.run_id}"
    )

    temp_root = Path(job.temp_dir)
    checkpoint_dir = temp_root / job.run_id / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    processor = MLflowArtifactProcessor(
        tracking_uri=job.env.tracking_uri,
        experiment_name=training_experiment or mlflow_experiment,
        staging_dir=checkpoint_dir,
    )
    # The explicit experiment id keys the artifact layout. Construction above
    # installed the tracking URI and Cloudflare Access auth, so this client
    # call uses the run's own server.
    experiment_id = MlflowClient().get_run(job.run_id).info.experiment_id

    artifact_uri = resolve_artifact_uri(
        explicit=job.artifact_uri,
        run_id=job.run_id,
        experiment_id=experiment_id,
        config_reader=processor,
        dest=checkpoint_dir,
    )
    # The downloaded experiment file builds its own processors from ``env``,
    # so the resolved location is the one its graph sees too.
    env = replace(job.env, artifact_uri=artifact_uri)
    processor = build_read_processor(
        artifact_uri=artifact_uri, env=env, mlflow_reader=processor
    )

    if not processor.artifact_exists(
        name="experiment.py",
        run_id=job.run_id,
        experiment_id=experiment_id,
    ):
        raise ValueError(f"No experiment file found for run {job.run_id}")

    runtime = build_run_context(gpu=job.gpu)

    experiment_file_path = processor.download_artifact(
        name="experiment.py",
        run_id=job.run_id,
        experiment_id=experiment_id,
        dest=checkpoint_dir,
    )
    # Install the trigger-carried instance config so the downloaded experiment
    # file's hardcoded config-module import resolves in-container (the image
    # bakes only the public default configs). The dry
    # run appends a SUBSAMPLE override to those same bytes; subsample is
    # config-owned, not a runtime concern.
    override_source = (
        _dry_run_config(job.config_override)
        if job.dry_run and job.config_override is not None
        else job.config_override
    )
    if job.dry_run and override_source is None:
        logger.warning(
            "eval --dry-run requested but no instance config is available; "
            "evaluating the experiment's configured dataset slice"
        )
    override = (
        config_override(job.config_module, override_source)
        if override_source is not None and job.config_module is not None
        else nullcontext()
    )
    with override:
        project_module = job.experiment_module if not job.builtin else ""
        exp = load_experiment_from_path(
            experiment_file_path,
            runtime,
            env=env,
            module_name=project_module or None,
        )

    checkpoint = processor.load(
        ref=CheckpointRef(run_id=job.run_id, epoch=job.epoch),
        map_location=runtime.device,
    )
    exp.model.load_state_dict(checkpoint.model)
    exp.model.eval()
    if runtime.device.type == "cuda":
        logger.info(
            "Compiling model with torch.compile(mode=%s)",
            "max-autotune",
        )
        exp.model.compile(mode="max-autotune")

    engine = Engine(experiment=exp, runtime=runtime, progress=progress)

    export_root = checkpoint_dir.parent / "exports"
    export_root.mkdir(parents=True, exist_ok=True)

    base_dataset = exp.val_loader.dataset

    last_metrics: dict[str, float] = {}

    mlflow.set_tracking_uri(job.env.tracking_uri)
    check_tracking_access(job.env.tracking_uri)

    with mlflow.start_run(run_id=job.eval_run_id):
        set_run_name(
            job.eval_run_id,
            f"{job.prefix}-{type(exp.model).__name__}-{job.run_id}",
        )
        mlflow.log_params(
            {
                "eval.source_run_id": job.run_id,
                "eval.epoch": job.epoch,
                "eval.prefix": job.prefix,
                "eval.start_date": (
                    job.start_date.isoformat() if job.start_date else ""
                ),
                "eval.end_date": (
                    job.end_date.isoformat() if job.end_date else ""
                ),
                "eval.interval": (
                    job.interval if job.interval is not None else ""
                ),
                "eval.dry_run": job.dry_run,
            }
        )

        if t_delta is None:
            # No date args: one pass over the whole validation split. The
            # experiment's own ``val_loader`` carries the configured batch
            # size and collate_fn, so reuse it unchanged.
            export_dir = export_root / "full"
            # A no-op tracker (e.g. TextAutoencoderTracker) gathers no stores
            # and so never creates the export dir; log_artifacts requires it.
            export_dir.mkdir(parents=True, exist_ok=True)
            exp.tracker.export = True
            exp.tracker.export_loc = export_dir

            engine.eval_epoch(epoch=0, loader=exp.val_loader)
            metrics = exp.tracker.report(
                progress_bar=(
                    progress[0] if progress is not None else None
                ),
                epoch=0,
            )
            if metrics:
                mlflow.log_metrics(
                    metrics,
                    step=0,
                    synchronous=False,
                    run_id=job.eval_run_id,
                )
            mlflow.log_metric(
                "examples",
                len(base_dataset),
                step=0,
                run_id=job.eval_run_id,
            )
            mlflow.log_artifacts(str(export_dir), artifact_path="exports/full")
            exp.tracker.clear()
            last_metrics = dict(metrics) if metrics else {}
        else:
            if not isinstance(base_dataset, WindowedDataset):
                raise TypeError(
                    f"Eval windows require a re-windowable dataset: "
                    f"{type(base_dataset).__name__} does not provide with_window"
                )

            current_t_start = job.start_date
            assert current_t_start is not None
            while True:
                next_t = datetime(
                    current_t_start.year + t_delta.year,
                    current_t_start.month + t_delta.month,
                    current_t_start.day + t_delta.day,
                )
                t_end = (
                    min(next_t, job.end_date)
                    if job.end_date is not None
                    else next_t
                )

                windowed = base_dataset.with_window(
                    t_start=current_t_start.date(),
                    t_end=t_end.date(),
                )
                window_loader = DataLoader(
                    dataset=windowed,
                    batch_size=16,  # HOTFIX: fixed windowed batch (was exp.val_loader.batch_size)
                    num_workers=exp.val_loader.num_workers,
                    prefetch_factor=exp.val_loader.prefetch_factor,
                    persistent_workers=exp.val_loader.persistent_workers,
                    pin_memory=exp.val_loader.pin_memory,
                    shuffle=False,
                    drop_last=exp.val_loader.drop_last,
                    collate_fn=exp.val_loader.collate_fn,
                )

                export_dir = export_root / f"{current_t_start.year}"
                # A no-op tracker (e.g. TextAutoencoderTracker) gathers no stores
                # and so never creates the per-year export dir; log_artifacts
                # requires it to exist.
                export_dir.mkdir(parents=True, exist_ok=True)
                exp.tracker.export = True
                exp.tracker.export_loc = export_dir

                engine.eval_epoch(
                    epoch=current_t_start.year, loader=window_loader
                )
                metrics = exp.tracker.report(
                    progress_bar=(
                        progress[0] if progress is not None else None
                    ),
                    epoch=current_t_start.year,
                )
                if metrics:
                    mlflow.log_metrics(
                        metrics,
                        step=current_t_start.year,
                        timestamp=current_t_start.year,
                        synchronous=False,
                        run_id=job.eval_run_id,
                    )
                mlflow.log_metric(
                    "examples",
                    len(windowed),
                    step=current_t_start.year,
                    run_id=job.eval_run_id,
                )
                mlflow.log_artifacts(
                    str(export_dir),
                    artifact_path=f"exports/{current_t_start.year}",
                )
                exp.tracker.clear()
                last_metrics = dict(metrics) if metrics else {}

                current_t_start = t_end
                if (
                    job.end_date is not None
                    and current_t_start >= job.end_date
                ):
                    break

        # Flush any strategy-owned artifacts and release resources. The text
        # showcase now renders per window inside ``showcase``, so ``close`` is a
        # defensive flush. The eval path never calls ``engine.fit``, so
        # ``close`` must happen here or the strategy is leaked.
        exp.strategy.close()

    if job.clean_up:
        shutil.rmtree(temp_root / job.run_id, ignore_errors=True)

    return RunResult(
        run_id=job.eval_run_id,
        status="completed",
        metrics=last_metrics,
    )
