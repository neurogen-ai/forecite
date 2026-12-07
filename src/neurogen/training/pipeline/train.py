"""Train job spec and venue-independent execution."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from logging import getLogger

import mlflow
import torch
from mlflow.tracking import MlflowClient

from neurogen.config.env import Env
from neurogen.config.loader import load_experiment_from_path
from neurogen.data.datasets.ipc_cache import EXPERIMENT_ENV_VAR
from neurogen.runtime.base import RunResult
from neurogen.runtime.mlflow_auth import check_tracking_access
from neurogen.runtime.run_lifecycle import set_run_name
from neurogen.training.callbacks.early_stop import EarlyStopConfig, EarlyStopper
from neurogen.training.checkpointing import (
    Checkpoint,
    CheckpointRef,
    restore_rng_state,
)
from neurogen.training.engine import Engine, ProgressBars
from neurogen.training.tracking.best_metrics import seed_best_from_history
from neurogen.training.pipeline._common import (
    build_run_context,
    experiment_file,
    model_source_file,
)
from neurogen.training.tracking import (
    collect_scalars,
    log_params_guarded,
    log_resolved_batch_sizes,
    resolve_keys,
)
from neurogen.utils.logging import setup_logger

from dataclasses import dataclass, is_dataclass, replace
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from neurogen.config.override import config_override

logger = getLogger(__name__)
_ = setup_logger(logger)

#: Stable artifact name of the per-run config artifact. It carries the
#: instance-config bytes that produced the run (nothing when the run has no
#: override) plus the run's recorded artifact URI.
CONFIG_ARTIFACT_NAME = "config_override.py"

#: Module-level constant the config artifact records. It is deliberately not
#: part of the executed config bytes: eval parses it out of the uploaded copy,
#: and a constant in the live config module would be harvested into the
#: hyperparameter log.
ARTIFACT_URI_VAR = "ARTIFACT_URI"


def config_artifact_bytes(
    override: bytes | None, artifact_uri: str
) -> bytes:
    """Build the uploaded config artifact for one run.

    The instance-config bytes (``None`` for a run without an override) are
    preserved verbatim, followed by exactly one module-level
    ``ARTIFACT_URI = "<uri>"`` assignment. The line is always last, so a
    reader that takes the last module-level assignment agrees with module
    execution order even if the override bytes happened to assign the name.
    The bytes executed by the run are untouched; only this copy is uploaded.
    """
    source = override or b""
    separator = b"" if not source or source.endswith(b"\n") else b"\n"
    line = f"{ARTIFACT_URI_VAR} = {json.dumps(artifact_uri)}\n".encode()
    return source + separator + line


@dataclass(frozen=True, kw_only=True)
class TrainJob:
    """Everything needed to run one training schedule.

    ``run_id`` is filled in by the runtime wrapper (which owns the client-side
    run lifecycle) via ``dataclasses.replace``; the pipeline resumes that run.
    """

    experiment_name: str       # experiment stem (root CLI/toml resolution)
    experiment_source: bytes   # raw experiment file bytes
    # Real dotted module name for a project experiment (for example
    # ``demo.experiments.foo``). The artifact bytes still load from
    # ``experiment_source``; this only supplies module identity so relative
    # imports resolve against the installed project package. Empty for builtin
    # and path-based experiments, which keep the artifact loader behaviour.
    experiment_module: str = ""
    run_name: str = ""
    run_suffix: str = ""      # composed with the model class name in-pipeline
    parent_id: str | None = None
    start_epoch: int | None = None
    compile_mode: str = ""
    fullgraph: bool = False
    # Debug aid: install forward hooks that capture per-module activations on
    # a non-finite loss. Forward hooks force graph breaks, so such a run is
    # also executed uncompiled (see ``effective_compile_mode``).
    diagnose_nan: bool = False
    # Transitional runtime fallback for experiments that still read
    # ``runtime.dtype``; migrated experiments take dtype from their
    # ``NumericsConfig``. Defaults to the previous ``--dtype`` default (bf16).
    dtype: str = "bf16"
    load_id: str = ""
    load_epoch: int | None = None
    model_only: bool = False   # skip optimizer/scheduler restore on resume
    gpu: bool = True
    progress: bool = True
    env: Env
    config_override: bytes | None = None  # instance-config bytes; None = no override
    # Fully-qualified name of the module the experiment imports its instance
    # config from; the ``config_override`` seam pins it in ``sys.modules``.
    # ``None`` for an experiment with inline config (nothing to override).
    config_module: str | None = None
    # Normalised, redacted config source location and the SHA-256 of the
    # bytes in ``config_override``. Strings only: the Modal wire guard rejects
    # pathlib objects in the payload. Empty when the run carries no config.
    config_source: str = ""
    config_sha256: str = ""
    run_id: str = ""
    early_stop: EarlyStopConfig | None = None  # reference-run early stopping
    # ``neurogen.__version__`` of the dispatching client; the container refuses
    # a mismatch (runtime.modal_env.assert_container_version).
    neurogen_version: str = ""
    # ``config.loader.ExperimentRef.builtin``: True means the experiment ships
    # with neurogen; False means project code carried by the project wheel.
    builtin: bool = False
    # Deployed project identity the job expects. The client fills these from
    # the canonical project wheel; the container compares them with the
    # installed project metadata and baked wheel digest.
    project_name: str = ""
    project_version: str = ""
    # ``project_sha256`` is kept as the short alias used by run tags and the
    # wire helpers; ``project_wheel_sha256`` is the record's field name.
    project_sha256: str = ""
    project_wheel_sha256: str = ""


def _load_experiment_with_override(
    job: TrainJob, path: Path, runtime: Any, *, env: Env
) -> tuple[Any, dict[str, str] | None]:
    """Load the experiment module, installing the job's config override
    (if any) so its hardcoded config-module import resolves to the carried
    bytes. Also harvests the config module's ``_TOP_DIRECTIONS`` mapping
    (v2.6b, AD3) inside the override window, since the pinned module is popped
    from ``sys.modules`` on exit; returns ``(experiment, top_directions)``
    where the second element is ``None`` when the instance config declares no
    mapping.
    """
    import sys

    override = (
        config_override(job.config_module, job.config_override)
        if job.config_override is not None and job.config_module is not None
        else nullcontext()
    )
    with override:
        project_module = job.experiment_module if not job.builtin else ""
        exp = load_experiment_from_path(
            path,
            runtime,
            env=env,
            module_name=project_module or None,
        )
        module = (
            sys.modules.get(job.config_module)
            if job.config_module is not None
            else None
        )
        declared = getattr(module, "_TOP_DIRECTIONS", None)
        top_directions = (
            dict(declared) if isinstance(declared, dict) else None
        )
    return exp, top_directions


def _install_rng_isolation(exp: Any) -> None:
    """Keep multiprocessing worker seeding out of the process-global RNG.

    ``DataLoader`` draws ``_base_seed`` from the global torch RNG when a
    multiprocessing iterator is built. A resumed run builds a new iterator,
    so that draw would shift the sampler stream by one RNG step. Giving each
    loader a dedicated generator keeps the main-process RNG purely sampler +
    model, matching the checkpointed state.
    """
    seed = getattr(exp, "seed", None)
    if seed is None:
        return
    for loader in (exp.train_loader, exp.val_loader):
        loader.generator = torch.Generator().manual_seed(seed)
        dataset = getattr(loader, "dataset", None)
        if dataset is not None and hasattr(dataset, "trunc_seed"):
            dataset.trunc_seed = seed


def _resolve_start_epoch(job: TrainJob) -> int:
    if job.start_epoch is not None:
        return job.start_epoch
    if job.load_epoch is not None:
        return job.load_epoch + 1
    return 1


def _log_resume_context(
    *,
    job: TrainJob,
    exp: Any,
    checkpoint: Checkpoint,
    start_epoch: int,
) -> None:
    """Log the seed/epoch context of a checkpoint resume.

    A resume only reproduces the original run when the experiment seed and
    the checkpointed RNG state line up; this line makes both discoverable so
    a silent divergence (edited experiment, different seed) can be spotted in
    the run log. A checkpoint without the optional RNG payload logs a warning
    because sampling restarts from the base seed.
    """
    seed = getattr(exp, "seed", None)
    logger.info(
        "Resume: run_id=%s checkpoint_epoch=%d start_epoch=%d seed=%s "
        "model_only=%s rng_state=%s",
        job.load_id,
        job.load_epoch,
        start_epoch,
        seed,
        job.model_only,
        "restored" if checkpoint.rng is not None else "absent",
    )
    if checkpoint.rng is None:
        logger.warning(
            "Resume: checkpoint run_id=%s epoch=%d has no RNG state; "
            "sampling restarts from seed %s",
            job.load_id,
            job.load_epoch,
            seed,
        )


def _effective_early_stop_config(
    config: EarlyStopConfig, run_tags: dict[str, str]
) -> EarlyStopConfig:
    """Append the run's MLflow parent id when auto_parent is on."""
    if not config.auto_parent:
        return config
    parent_id = run_tags.get("mlflow.parentRunId")
    if not parent_id or parent_id in config.parent_ids:
        return config
    return replace(config, parent_ids=config.parent_ids + (parent_id,))


def _log_early_stop_params(config: EarlyStopConfig) -> None:
    """Log the early-stop policy as MLflow params for later auditing."""
    params: dict[str, str] = {}
    for rule in config.rules:
        params[f"early_stop.{rule.metric}.threshold"] = str(rule.threshold)
        params[f"early_stop.{rule.metric}.patience"] = str(rule.patience)
        params[f"early_stop.{rule.metric}.direction"] = rule.direction
        params[f"early_stop.{rule.metric}.mode"] = rule.mode.value
    if config.parent_ids:
        params["early_stop.parent_ids"] = ",".join(config.parent_ids)
    if config.run_names:
        params["early_stop.run_names"] = ",".join(config.run_names)
    params["early_stop.default_mode"] = str(config.default_mode)
    params["early_stop.auto_parent"] = str(config.auto_parent)
    params["early_stop.reference_scope"] = config.reference_scope
    log_params_guarded(params)


def _is_config_instance(cfg: object) -> bool:
    """True for a dataclass or pydantic instance, false for classes/None.

    Models that keep their constructor config as a class attribute
    (graph_recurrent's ``config = ModelConfig``) fail this check and ride
    ``model_class`` only, per AD8 - no special case.
    """
    if cfg is None or isinstance(cfg, type):
        return False
    if is_dataclass(cfg):
        return True
    try:
        from pydantic import BaseModel
    except ImportError:  # pragma: no cover - pydantic is a hard dependency
        return False
    return isinstance(cfg, BaseModel)


def _loader_settings(loader: object) -> dict[str, object]:
    """The explicit DataLoader mapping root (AD8). ``shuffle`` is not an
    attribute on a real DataLoader; it reads back off the sampler."""
    sampler = getattr(loader, "sampler", None)
    return {
        "num_workers": getattr(loader, "num_workers", None),
        "drop_last": getattr(loader, "drop_last", None),
        "shuffle": (
            isinstance(sampler, torch.utils.data.RandomSampler)
            if sampler is not None
            else None
        ),
        "prefetch_factor": getattr(loader, "prefetch_factor", None),
        "pin_memory": getattr(loader, "pin_memory", None),
    }


def _dataset_config(loader: object) -> object:
    """The dataset config riding the loader's dataset, or None."""
    dataset = getattr(loader, "dataset", None)
    return getattr(dataset, "config", None) if dataset is not None else None


def _experiment_module_constants(exp: Any) -> dict[str, object] | None:
    """Harvest the experiment module's UPPERCASE constants (AD8).

    The module object is not stored on the Experiment, so resolve it at
    run start by matching ``experiment_name`` against loaded modules. The
    harvest is experiment-module-only and admits non-callable values; the
    walker absorbs scalars, dates, filter expressions, and tensors.
    """
    import sys
    from types import ModuleType

    matches = [
        module
        for module in sys.modules.values()
        if getattr(module, "experiment_name", None) == exp.experiment_name
    ]
    if not matches:
        return None
    # Config modules carry the same experiment_name as the experiment module
    # they feed; under a config override their values are stale, so prefer
    # the actual experiment module (neurogen.experiments.*) when present.
    # Take the most recently loaded match: the run's path-loaded module is
    # registered after any earlier import of the same-named builtin.
    experiment_modules = [
        module
        for module in matches
        if getattr(module, "__name__", "").startswith("neurogen.experiments.")
    ]
    module = (experiment_modules or matches)[-1]
    return {
        key: value
        for key, value in vars(module).items()
        if key.isupper()
        and not callable(value)
        and not isinstance(value, ModuleType)
    }


def compose_train_params(
    exp: Any, runtime: Any
) -> list[tuple[str, object]]:
    """Assemble the walker roots for a train run's hyperparameter log.

    Reads only: experiment_name, model, tracker, train_loader, val_loader,
    checkpoints, epochs, eval_interval, checkpoint_interval, seed,
    param_counts, strategy.config, and the runtime passed in. New param
    sources are new roots here; the walker and rename table absorb
    everything else.
    """
    checkpoints = getattr(exp, "checkpoints", None)
    tracker = getattr(exp, "tracker", None)
    roots: list[tuple[str, object]] = [
        (
            "experiment",
            {
                "experiment_name": exp.experiment_name,
                "model_class": type(exp.model).__name__,
                "strategy_class": type(exp.strategy).__name__,
                "tracker_class": (
                    type(tracker).__name__ if tracker is not None else "None"
                ),
                "checkpoints_class": (
                    type(checkpoints).__name__
                    if checkpoints is not None
                    else "None"
                ),
            },
        ),
        (
            "train",
            {
                "examples": len(exp.train_loader.dataset),
                "batch_size": exp.train_loader.batch_size,
            },
        ),
        (
            "val",
            {
                "examples": len(exp.val_loader.dataset),
                "batch_size": exp.val_loader.batch_size,
            },
        ),
        (
            "experiment_scalars",
            {
                "seed": getattr(exp, "seed", None),
                # Cadence scalars log when the Experiment declares them.
                **{
                    name: value
                    for name in (
                        "epochs",
                        "eval_interval",
                        "checkpoint_interval",
                    )
                    if (value := getattr(exp, name, None)) is not None
                },
            },
        ),
        ("runtime", runtime),
        ("strategy", exp.strategy.config),
    ]
    for name, loader in (
        ("train", exp.train_loader),
        ("val", exp.val_loader),
    ):
        config = _dataset_config(loader)
        if config is not None:
            roots.append((f"{name}.dataset", config))
        roots.append((f"{name}.loader", _loader_settings(loader)))
    if tracker is not None:
        roots.append(
            (
                "tracker",
                {
                    "class": type(tracker).__name__,
                    "device": getattr(tracker, "device", None),
                    "dtype": getattr(tracker, "dtype", None),
                    "export": getattr(tracker, "export", None),
                    "export_loc": getattr(tracker, "export_loc", None),
                },
            )
        )
    if checkpoints is not None:
        # tracking_uri and artifact_uri are machine-level values the walker
        # never logs (AD9); only the run-wiring scalars land here.
        # experiment_name is logged from the experiment root. A composite
        # processor has no single experiment_name (and may have no MLflow
        # child at all), so looking it up here would log None and collide
        # with the experiment's value. The same holds for processor knobs a
        # composite does not expose: omit them rather than logging None.
        checkpoint_params: dict[str, object] = {}
        for name in ("include_optimizer", "include_scheduler"):
            value = getattr(checkpoints, name, None)
            if value is not None:
                checkpoint_params[name] = value
        roots.append(("checkpoints", checkpoint_params))
    if param_counts := getattr(exp, "param_counts", None):
        # Counts captured at experiment build (utils.param_count), logged
        # as params so they match what the experiment printed.
        roots.append(("param_count", param_counts))
    if (module_constants := _experiment_module_constants(exp)) is not None:
        roots.append(("module", module_constants))
    model_config = getattr(exp.model, "config", None)
    if _is_config_instance(model_config):
        roots.append(("model", model_config))
    return roots


def _model_weight_checksum(model: torch.nn.Module) -> str:
    """Deterministic fingerprint of the model's starting weights.

    Cross-venue debugging helper: the same seed does not imply identical
    parameters, because modules constructed with ``device=cuda`` draw from the
    CUDA generator rather than the CPU one. Hashing the starting weights
    separates an initialisation difference from training-loop/backend drift.
    Parameters are cast to float32 so bf16/fp16 values hash exactly and
    portably across venues.
    """
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if not isinstance(tensor, torch.Tensor):
            continue
        digest.update(name.encode())
        digest.update(
            tensor.detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
            .numpy()
            .tobytes()
        )
    return digest.hexdigest()[:16]


def effective_compile_mode(*, diagnose_nan: bool, compile_mode: str) -> str:
    """Return the ``torch.compile`` mode a run should execute with.

    ``--diagnose-nan`` installs forward hooks on every module to capture
    activations; under ``torch.compile`` those hooks force graph breaks, so a
    diagnostics run is forced uncompiled.
    """
    if diagnose_nan:
        return ""
    return compile_mode


def run_train_pipeline(
    job: TrainJob,
    *,
    progress: ProgressBars | None = None,
) -> RunResult:
    """Execute a training schedule against a pre-created MLflow run.

    Identical on local and Modal.  The caller (a ``Runtime`` wrapper) has
    already created the run client-side and stamped its id onto the job.
    """
    if not job.run_id:
        raise ValueError(
            "TrainJob.run_id is empty: create the MLflow run client-side "
            "and replace() it onto the job before dispatching"
        )

    # Record the requesting experiment in every manifest written while this
    # run builds its datasets (the cache is shared across experiments).
    os.environ[EXPERIMENT_ENV_VAR] = job.experiment_name

    with experiment_file(job.experiment_source) as path:
        if job.diagnose_nan and job.compile_mode:
            logger.warning(
                "--diagnose-nan disables torch.compile for this run"
            )
        logger.info("Train pipeline: building run context")
        runtime = build_run_context(
            gpu=job.gpu,
            compile_mode=effective_compile_mode(
                diagnose_nan=job.diagnose_nan,
                compile_mode=job.compile_mode,
            ),
            fullgraph=job.fullgraph,
            dtype=job.dtype,
        )
        logger.info(
            "Train pipeline: building experiment %s", job.experiment_name
        )
        exp, top_directions = _load_experiment_with_override(
            job, path, runtime, env=job.env
        )
        logger.info("Train pipeline: experiment built")
        _install_rng_isolation(exp)

        if runtime.compile_mode:
            logger.info(
                "Compiling model with torch.compile(mode=%s, fullgraph=%s)",
                runtime.compile_mode,
                runtime.fullgraph,
            )
            exp.model.compile(
                mode=runtime.compile_mode, fullgraph=runtime.fullgraph
            )

        # Activation capture is opt-in per run. Only opt in here, so an
        # experiment that already enabled ``StrategyConfig.nan_diagnostics``
        # is not switched back off; weights and accumulated gradients are
        # probed on every non-finite loss regardless.
        if job.diagnose_nan:
            exp.strategy.set_nan_diagnostics(True)

        if job.load_id and job.load_epoch is not None:
            checkpoint = exp.checkpoints.load(
                ref=CheckpointRef(run_id=job.load_id, epoch=job.load_epoch),
                map_location=runtime.device,
            )
            exp.model.load_state_dict(checkpoint.model)
            if not job.model_only:
                exp.strategy.load_optimizer_state(
                    optimizer=checkpoint.optimizer,
                    scheduler=checkpoint.scheduler,
                )
            restore_rng_state(checkpoint.rng)
            _log_resume_context(
                job=job,
                exp=exp,
                checkpoint=checkpoint,
                start_epoch=_resolve_start_epoch(job),
            )

        mlflow.set_tracking_uri(job.env.tracking_uri)
        check_tracking_access(job.env.tracking_uri)

        with mlflow.start_run(run_id=job.run_id):
            model_name = type(exp.model).__name__
            if job.run_name:
                final_name = job.run_name
            else:
                final_name = f"{model_name}-{job.run_suffix}"
            set_run_name(job.run_id, final_name)

            # Resolve the run identity once: checkpoint and small-artifact
            # writes carry the explicit experiment id so every processor in a
            # composite can key its layout without a second server lookup.
            client = MlflowClient()
            run = client.get_run(job.run_id)
            experiment_id = run.info.experiment_id

            # Small resume-critical artifacts mirror through every accepting
            # processor: S3 keeps the ground truth, MLflow receives the same
            # objects when they are under its byte limit.
            _ = exp.checkpoints.save_artifact(
                path=path,
                name="experiment.py",
                run_id=job.run_id,
                experiment_id=experiment_id,
            )

            model_file = model_source_file(exp.model)
            if model_file is not None and model_file.exists():
                _ = exp.checkpoints.save_artifact(
                    path=model_file,
                    name=model_file.name,
                    run_id=job.run_id,
                    experiment_id=experiment_id,
                )

            # The config artifact is uploaded on every run, with an override
            # or without one: it is where the run records the artifact URI
            # eval reads back. The processor wants a path, so stage the bytes
            # in a temp file.
            config_bytes = config_artifact_bytes(
                job.config_override, job.env.artifact_uri
            )
            with tempfile.TemporaryDirectory() as config_dir:
                config_path = Path(config_dir) / CONFIG_ARTIFACT_NAME
                config_path.write_bytes(config_bytes)
                _ = exp.checkpoints.save_artifact(
                    path=config_path,
                    name=CONFIG_ARTIFACT_NAME,
                    run_id=job.run_id,
                    experiment_id=experiment_id,
                )

            log_params_guarded(
                resolve_keys(
                    collect_scalars(*compose_train_params(exp, runtime))
                )
            )
            log_resolved_batch_sizes(
                train_loader=exp.train_loader,
                val_loader=exp.val_loader,
            )

            start_checksum = _model_weight_checksum(exp.model)
            mlflow.set_tag("model_init_checksum", start_checksum)
            logger.info(
                "run_train_pipeline: starting-weight checksum=%s", start_checksum
            )

            early_stopper = None
            if job.early_stop is not None and job.early_stop.rules:
                effective = _effective_early_stop_config(
                    job.early_stop, dict(run.data.tags)
                )
                early_stopper = EarlyStopper(
                    config=effective,
                    client=client,
                    experiment_id=experiment_id,
                    current_run_id=job.run_id,
                    current_params=dict(run.data.params),
                )
                _log_early_stop_params(effective)
                mlflow.set_tag(
                    "early_stop.reference_scope", effective.reference_scope
                )

            engine = Engine(
                experiment=exp,
                runtime=runtime,
                progress=progress,
                # Resume seeding (v2.6b, AD4): initialise best-so-far from the
                # prior run's logged history so the best tags do not restart
                # mid-run.
                initial_best=(
                    seed_best_from_history(
                        MlflowClient(), job.load_id, override=top_directions
                    )
                    if job.load_id and job.load_epoch is not None
                    else None
                ),
                top_directions=top_directions,
                early_stopper=early_stopper,
            )
            metrics = engine.fit(
                start_epoch=_resolve_start_epoch(job),
                run_id=job.run_id,
                experiment_id=experiment_id,
            )

            mlflow.set_tag(
                "stopped_early",
                "true" if engine.stopped_early else "false",
            )
            if engine.stopped_early:
                if engine.stop_metric:
                    mlflow.set_tag("early_stop.metric", engine.stop_metric)
                if engine.stop_epoch is not None:
                    mlflow.set_tag(
                        "early_stop.stop_epoch", str(engine.stop_epoch)
                    )
                    mlflow.log_metric(
                        "early_stop.stop_epoch", float(engine.stop_epoch)
                    )
                if engine.stop_reason:
                    mlflow.set_tag("early_stop.reason", engine.stop_reason)

        artifacts = MlflowClient().list_artifacts(job.run_id)
        checkpoints = [
            a.path for a in artifacts if a.path.endswith(".pt")
        ]

    return RunResult(
        run_id=job.run_id,
        status="stopped_early" if engine.stopped_early else "completed",
        checkpoints=checkpoints,
        metrics=dict(metrics) if metrics else {},
    )
