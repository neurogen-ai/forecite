"""Embedding-free Transformer classifier experiment.

Inputs: a pre-embedded sequence column (e.g. ``abstract_embedding``).
Target: binary ``citation_percentile > theta``.
Model: ``EmbeddedTransformerClass`` (no embedding table, no vocab size).

This mirrors ``config/experiments/transformer_class.py`` one-for-one except
that the dataset serves an already embedded ``(T, D)`` sequence
(``EmbeddedSequenceDataset`` / ``EmbeddedSequenceBatch``) and the model skips
the ``nn.Embedding`` step, so its config carries ``embed_dim`` instead of
``vocab_size``.
"""

from __future__ import annotations

from contextlib import nullcontext

import polars as pl
import torch
from torch.utils.data import DataLoader

from config.env import Env
from config.experiment import Experiment
from config.experiment_configs.embedded_transformer_class import (
    SUBSAMPLE,
    _ACCUMULATION_STEPS,
    _BATCH_SIZE,
    _CHECKPOINT_INTERVAL,
    _EMBED_DIM,
    _EPOCHS,
    _EVAL_INTERVAL,
    _MAX_LEN,
    _NUM_WORKERS,
    _SOURCE_NAME,
    _THETA,
    _TRAIN_T_END,
    _TRAIN_T_START,
    _VAL_T_END,
    _VAL_T_START,
    _X_COLS,
    _Y_COL,
)
from config.experiment_configs.embedded_transformer_class import (
    MODEL_CONFIG as _model_config,
)
from config.experiment_configs.embedded_transformer_class import (
    OPTIMIZER_SPEC as _optimizer_spec,
)
from config.experiment_configs.embedded_transformer_class import (
    SCHEDULER_SPEC as _scheduler_spec,
)
from config.runtime import RunContext
from data.datasets.embedded_sequence_dataset import (
    EmbeddedSequenceDataset,
    EmbeddedSequenceDatasetConfig,
    embedded_sequence_batch_collate,
)
from data.datasets.types import EmbeddedSequenceBatch
from data.sources import build_default_source_backend
from models import EmbeddedTransformerClass
from training.checkpointing import MlflowCheckpointProcessor
from training.losses import BinaryCrossEntropyLoss
from training.strategies import ClassificationStrategy, StrategyConfig
from training.tracking import BinaryClassificationTracker

experiment_name: str = "rhlm-forecast"

model_config = _model_config
optimizer_spec = _optimizer_spec
scheduler_spec = _scheduler_spec

# Re-exports: the constants live in the config file; binding them here keeps
# the module namespace identical for the param-log UPPERCASE harvest.
__all__ = [
    "_BATCH_SIZE",
    "_CHECKPOINT_INTERVAL",
    "_EMBED_DIM",
    "_EPOCHS",
    "_EVAL_INTERVAL",
    "_MAX_LEN",
    "_NUM_WORKERS",
    "_SOURCE_NAME",
    "_THETA",
    "_TRAIN_T_END",
    "_TRAIN_T_START",
    "_VAL_T_END",
    "_VAL_T_START",
    "_X_COLS",
    "_Y_COL",
    "experiment_name",
]


def build(
    runtime: RunContext,
    env: Env,
) -> Experiment[EmbeddedSequenceBatch]:
    """Build the embedding-free Transformer classifier experiment."""
    device = runtime.device
    dtype = runtime.dtype
    subsample = runtime.subsample if runtime.subsample is not None else SUBSAMPLE

    source = build_default_source_backend(env).get_source(_SOURCE_NAME)

    # Keep only rows with a non-null target score.
    filter_expr = pl.col(_Y_COL[0]) >= 0

    base_dataset_kwargs = {
        "loc": _SOURCE_NAME,
        "x": _X_COLS,
        "y": _Y_COL,
        "meta_cols": [],
        "filter": filter_expr,
        "weights": None,
        "max_len": _MAX_LEN,
        "embed_dim": _EMBED_DIM,
        "pad": False,
        "truncate": False,
        "truncate_method": "drop",
        "auto_remove": True,
        "time_col": "publication_date",
        "id_col": "id",
        "return_id": True,
        "theta": _THETA,  # citation_percentile > theta
    }

    train_config = EmbeddedSequenceDatasetConfig(
        **base_dataset_kwargs,
        name="train",
        t_start=_TRAIN_T_START,
        t_end=_TRAIN_T_END,
        subsample=subsample,
    )
    val_config = EmbeddedSequenceDatasetConfig(
        **base_dataset_kwargs,
        name="val",
        t_start=_VAL_T_START,
        t_end=_VAL_T_END,
        subsample=subsample,
    )

    train_dataset = EmbeddedSequenceDataset(config=train_config, source=source)
    val_dataset = EmbeddedSequenceDataset(config=val_config, source=source)

    model = EmbeddedTransformerClass(config=model_config, device=device, dtype=dtype)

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
            accumulation_steps=_ACCUMULATION_STEPS,
            examples_per_epoch=len(train_dataset),
            mat_mul_precision="high",
        )
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=_BATCH_SIZE,
        num_workers=_NUM_WORKERS,
        prefetch_factor=4,
        persistent_workers=False,
        pin_memory=True,
        shuffle=False,
        drop_last=True,
        collate_fn=embedded_sequence_batch_collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=_BATCH_SIZE,
        num_workers=_NUM_WORKERS,
        prefetch_factor=4,
        persistent_workers=False,
        pin_memory=True,
        shuffle=False,
        drop_last=True,
        collate_fn=embedded_sequence_batch_collate,
    )

    checkpoints = MlflowCheckpointProcessor(
        artifact_loc=env.artifact_loc,
        tracking_uri=env.tracking_uri,
        experiment_name=experiment_name,
    )

    return Experiment(
        experiment_name=experiment_name,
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
