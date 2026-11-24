"""Retrieval-forecast experiment, deep-FFN-over-embedding ("F3") baseline.

The BASIC non-transformer ablation: a deep residual FFN applied directly to
each paper's precomputed abstract embedding, delivered by the dataloader
(``EmbeddingDataset`` -> ``EmbeddingBatch``; see
``models.retrieval_forecast_f3``). No vector database, no own-embedding
lookup table, no token columns, no attention of any kind (the head is a
plain linear read-out, not HeadScorer pooling), no retrieval logic in the
model.

Benchmark role: F3 isolates "how far does the paper's own dense vector get
you with feed-forward depth alone". Same task, data windows, example filter,
theta and training schedule as ``retrieval_forecast_f.py`` (and the
retrieval variants) so the runs are directly comparable.

Depth note: ``_N_FFN_LAYERS = 12`` is a deliberately deep stack -- at width
768 -> 2048 -> 768 a residual FFN block is ~3.2M parameters, so 12 blocks
(~38M) sits well below the transformer variants' budgets; the point of the
baseline is depth-without-attention, not parameter matching.

Task: threshold ``citation_normalized_percentile`` at ``_THETA`` (0.90) on
the example's precomputed ``abstract_embedding``.
"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import date

import torch
from torch.utils.data import DataLoader

from config.env import Env
from config.experiment import Experiment
from config.runtime import RunContext
from data.datasets.retrieval_dataset import (
    EmbeddingDataset,
    EmbeddingDatasetConfig,
    embedding_batch_collate,
)
from data.sources import build_default_source_backend
from models.retrieval_forecast_f3 import RetrievalForecastF3
from training.checkpointing import MlflowLocalCheckpointProcessor
from training.losses import BinaryCrossEntropyLoss
from training.strategies import ClassificationStrategy, StrategyConfig
from training.tracking import BinaryClassificationTracker

from config.experiment_configs.retrieval_forecast_f3 import (
    MODEL_CONFIG as _model_config,
    OPTIMIZER_SPEC as _optimizer_spec,
    SCHEDULER_SPEC as _scheduler_spec,
    SUBSAMPLE,
    _ACC_STEPS,
    _BATCH_SIZE_TRAIN,
    _BATCH_SIZE_VAL,
    _CHECKPOINT_INTERVAL,
    _EMBEDDING_COL,
    _EMBEDDING_DIM,
    _EPOCHS,
    _EVAL_INTERVAL,
    _EXAMPLES_FILTER_EXPR,
    _HIDDEN_DIM,
    _NUM_WORKERS,
    _N_FFN_LAYERS,
    _SOURCE_NAME,
    _THETA,
    _TRAIN_T_END,
    _TRAIN_T_START,
    _VAL_T_END,
    _VAL_T_START,
    _WEIGHTS,
    _Y_COL,
    seed,
)

# read_experiment_name (loader) resolves the run's MLflow experiment by AST
# scan for a literal module-level string; an import cannot stand in for it.
experiment_name: str = "RetrievalForecast"

model_config = _model_config
optimizer_spec = _optimizer_spec
scheduler_spec = _scheduler_spec

# Re-exports: the constants live in the config file; binding them here keeps
# the module namespace identical for the param-log UPPERCASE harvest and the
# eval store-bounds reader.
__all__ = [
    "_ACC_STEPS",
    "_BATCH_SIZE_TRAIN",
    "_BATCH_SIZE_VAL",
    "_CHECKPOINT_INTERVAL",
    "_EMBEDDING_COL",
    "_EMBEDDING_DIM",
    "_EPOCHS",
    "_EVAL_INTERVAL",
    "_EXAMPLES_FILTER_EXPR",
    "_HIDDEN_DIM",
    "_NUM_WORKERS",
    "_N_FFN_LAYERS",
    "_SOURCE_NAME",
    "_THETA",
    "_TRAIN_T_END",
    "_TRAIN_T_START",
    "_VAL_T_END",
    "_VAL_T_START",
    "_WEIGHTS",
    "_Y_COL",
    "experiment_name",
    "seed",
]


def build(
    runtime: RunContext,
    env: Env,
) -> Experiment:
    """Build the deep-FFN-over-embedding ("F3") baseline experiment."""
    device = runtime.device
    dtype = runtime.dtype
    subsample = runtime.subsample if runtime.subsample is not None else SUBSAMPLE

    source = build_default_source_backend(env).get_source(_SOURCE_NAME)

    examples_filter_expr = _EXAMPLES_FILTER_EXPR

    base_dataset_kwargs = {
        "loc": _SOURCE_NAME,
        "embedding_col": _EMBEDDING_COL,
        "y": _Y_COL,
        "filter": examples_filter_expr,
        "weights": _WEIGHTS,
        "theta": _THETA,
        "time_col": "publication_date",
        "id_col": "id",
        "name": "embedding-rows",
    }

    train_dataset = EmbeddingDataset(
        config=EmbeddingDatasetConfig(
            **base_dataset_kwargs,
            t_start=_TRAIN_T_START,
            t_end=_TRAIN_T_END,
            subsample=subsample,
        ),
        source=source,
    )
    val_dataset = EmbeddingDataset(
        config=EmbeddingDatasetConfig(
            **base_dataset_kwargs,
            t_start=_VAL_T_START,
            t_end=_VAL_T_END,
            subsample=subsample,
        ),
        source=source,
    )

    model = RetrievalForecastF3(model_config, device=device, dtype=dtype)

    loss_fn = BinaryCrossEntropyLoss(config=None)
    tracker = BinaryClassificationTracker(device=device, dtype=dtype)

    if device.type == "cuda":
        stream = torch.cuda.Stream()
        stream_context = torch.cuda.stream(stream)
    else:
        stream_context = nullcontext()

    strategy = ClassificationStrategy(
        config=StrategyConfig(
            model=model,
            loss_fn=loss_fn,
            tracker=tracker,
            optimizer_spec=optimizer_spec,
            scheduler_spec=scheduler_spec,
            stream=stream_context,
            device=device,
            accumulation_steps=_ACC_STEPS,
            examples_per_epoch=len(train_dataset),
            mat_mul_precision="high",
        )
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=_BATCH_SIZE_TRAIN,
        num_workers=_NUM_WORKERS,
        prefetch_factor=4,
        persistent_workers=True,
        pin_memory=True,
        shuffle=True,
        drop_last=True,
        collate_fn=embedding_batch_collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=_BATCH_SIZE_VAL,
        num_workers=_NUM_WORKERS,
        prefetch_factor=4,
        persistent_workers=True,
        pin_memory=True,
        shuffle=False,
        drop_last=False,
        collate_fn=embedding_batch_collate,
    )

    checkpoints = MlflowLocalCheckpointProcessor(
        artifact_loc=env.artifact_loc,
        tracking_uri=env.tracking_uri,
        experiment_name=experiment_name,
    )

    return Experiment(
        experiment_name=experiment_name,
        seed=seed,
        model=model,
        strategy=strategy,
        tracker=tracker,
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoints=checkpoints,
        epochs=_EPOCHS,
        eval_interval=_EVAL_INTERVAL,
        checkpoint_interval=_CHECKPOINT_INTERVAL,
    )
