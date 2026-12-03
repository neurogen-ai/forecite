"""Local workstation runtime implementation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from neurogen.builders import build_eval_example_progress, build_progress_bars
from neurogen.data.sources.base import DataSource
from .base import RunResult, Runtime, TextEmbedder
from neurogen.config.loader import read_experiment_name, read_experiment_name_from_source
from neurogen.config.source import run_provenance_tags

if TYPE_CHECKING:
    from neurogen.config.env import Env
    from neurogen.data.pipeline.describe import DescribeJob
    from neurogen.data.pipeline.engineer import EngineerJob
    from neurogen.data.preprocess.pipeline import PreprocessJob
    from neurogen.training.pipeline.eval import EvalJob
    from neurogen.training.pipeline.train import TrainJob


class LocalRuntime:
    """Local runtime: local filesystem sources and HuggingFace embedders."""

    supported_source_backends = {"local"}

    def __init__(self, env: Env | None = None) -> None:
        self._env = env
        # Populate the local model registry from ``[models]`` so
        # ``local:<name>`` embedder references resolve. Deferred import keeps
        # this module light for the Modal client paths.
        models = getattr(env, "models", None)
        if models:
            from neurogen.data.preprocess.models import register_models

            register_models(models)

    def get_source(self, root: str | Path, name: str) -> DataSource:
        # No existence check: output sources do not exist until written.
        from neurogen.data.sources.local import LocalDataSource

        return LocalDataSource(base_dir=Path(root), name=name)

    def get_embedder(self, key: str, **kwargs: Any) -> TextEmbedder:
        """Build an embedder from a ``<scheme>:<name>`` reference."""
        from neurogen.data.preprocess.embed import get_embedder

        return get_embedder(key, **kwargs)

    def run_preprocess(self, job: PreprocessJob) -> DataSource:
        from neurogen.data.preprocess.pipeline import run_preprocess_pipeline

        return run_preprocess_pipeline(job, self)

    def run_describe(self, job: DescribeJob) -> None:
        from neurogen.data.pipeline.describe import run_describe_pipeline

        run_describe_pipeline(job)

    def run_engineer(self, job: EngineerJob) -> DataSource:
        from neurogen.data.pipeline.engineer import run_engineer_pipeline

        return run_engineer_pipeline(job)

    def run_train(self, job: TrainJob) -> RunResult:
        """Create the run client-side (P6), then execute in-process."""
        from neurogen.runtime.run_lifecycle import create_run
        from neurogen.training.pipeline.train import run_train_pipeline

        mlflow_experiment = read_experiment_name_from_source(
            job.experiment_source,
            job.config_override,
            config_module=job.config_module,
        )
        provisional_name = (
            job.run_name or job.run_suffix or "train"
        )
        run_id = create_run(
            env=job.env,
            experiment_name=mlflow_experiment,
            run_name=provisional_name,
            parent_id=job.parent_id,
            tags=run_provenance_tags(
                "train", job.config_source, job.config_sha256
            ),
        )
        job = replace(job, run_id=run_id)

        progress = None
        if job.progress:
            progress = build_progress_bars()
            for pb in progress:
                try:
                    pb.start()
                except RuntimeError:
                    # build_epoch_progress is already started.
                    pass
        return run_train_pipeline(job, progress=progress)

    def run_eval(self, job: EvalJob) -> RunResult:
        """Create the eval run client-side (P6), then execute in-process."""
        from neurogen.runtime.run_lifecycle import create_run
        from neurogen.training.pipeline.eval import run_eval_pipeline

        # ``read_experiment_name`` only reads the builtin experiments directory;
        # a project experiment's stem is not a builtin (D10), so fall back to
        # the run-derived eval name there.
        training_experiment = (
            read_experiment_name(
                job.module_name, config_source=job.config_override
            )
            if job.module_name and job.builtin
            else None
        )
        eval_experiment = job.experiment_name or (
            f"{training_experiment}-EVAL"
            if training_experiment is not None
            else f"eval-{job.run_id}"
        )
        eval_run_id = create_run(
            env=job.env,
            experiment_name=eval_experiment,
            run_name=f"{job.prefix}eval-{job.run_id}",
            tags=run_provenance_tags(
                "eval", job.config_source, job.config_sha256
            ),
        )
        job = replace(job, eval_run_id=eval_run_id)

        progress = None
        if job.progress:
            progress = build_eval_example_progress()
            progress.start()
        return run_eval_pipeline(
            job,
            progress=(progress, progress, progress) if progress else None,
        )


Runtime.register(LocalRuntime)
