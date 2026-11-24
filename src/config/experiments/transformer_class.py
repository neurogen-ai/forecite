"""Basic Transformer classifier experiment.

Inputs: tokenised title/abstract (``title abstract_tokens``).
Target: binary ``cited_by_count > 0`` (one or more citations).
Model: ``TransformerClass``.

Assumes the staged parquet dataset contains a tokenised list column named
``title abstract_tokens`` (produced by the preprocess tokenise step) and a
scalar target column ``cited_by_count``.
"""

from __future__ import annotations

from contextlib import nullcontext

import polars as pl
import torch
from torch.utils.data import DataLoader

from config.env import Env
from config.experiment import Experiment
from config.runtime import RunContext
from data.datasets.text_token_dataset import (
    TextTokenDataset,
    TextTokenDatasetConfig,
    token_batch_collate,
)
from data.datasets.types import TokenBatch
from data.sources import build_default_source_backend
from models import TransformerClass
from training.checkpointing import MlflowCheckpointProcessor
from training.losses import BinaryCrossEntropyLoss
from training.strategies import ClassificationStrategy, StrategyConfig
from training.tracking import BinaryClassificationTracker

from config.experiment_configs.transformer_class import (
    MODEL_CONFIG as _model_config,
    OPTIMIZER_SPEC as _optimizer_spec,
    SCHEDULER_SPEC as _scheduler_spec,
    SUBSAMPLE,
    _BATCH_SIZE,
    _CHECKPOINT_INTERVAL,
    _EPOCHS,
    _EVAL_INTERVAL,
    _MAX_LEN,
    _NUM_WORKERS,
    _PAD_TOKEN_ID,
    _SOURCE_NAME,
    _THETA,
    _TRAIN_T_END,
    _TRAIN_T_START,
    _VAL_T_END,
    _VAL_T_START,
    _X_COLS,
    _Y_COL,
)

experiment_name: str = "Basic-TransformerClass-cited-gr-1"

model_config = _model_config
optimizer_spec = _optimizer_spec
scheduler_spec = _scheduler_spec

# Re-exports: the constants live in the config file; binding them here keeps
# the module namespace identical for the param-log UPPERCASE harvest.
__all__ = [
    "_BATCH_SIZE",
    "_CHECKPOINT_INTERVAL",
    "_EPOCHS",
    "_EVAL_INTERVAL",
    "_MAX_LEN",
    "_NUM_WORKERS",
    "_PAD_TOKEN_ID",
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
) -> Experiment[TokenBatch]:
    """Build the basic Transformer classifier experiment."""
    device = runtime.device
    dtype = runtime.dtype
    subsample = runtime.subsample if runtime.subsample is not None else SUBSAMPLE

    source = build_default_source_backend(env).get_source(
        _SOURCE_NAME
    )

    # Keep only rows with a non-null citation count.
    filter_expr = pl.col(_Y_COL) >= 0

    base_dataset_kwargs = {
        "loc": _SOURCE_NAME,
        "x": _X_COLS,
        "y": _Y_COL,
        "meta_cols": [],
        "filter": filter_expr,
        "weights": None,
        "max_len": _MAX_LEN,
        "pad_token_id": _PAD_TOKEN_ID,
        "pad": True,
        "truncate": True,
        "truncate_method": "drop",
        "auto_remove": True,
        "time_col": "publication_date",
        "id_col": "id",
        "return_id": True,
        "theta": _THETA,  # cited_by_count > 0
    }

    train_config = TextTokenDatasetConfig(
        **base_dataset_kwargs,
        name="train",
        t_start=_TRAIN_T_START,
        t_end=_TRAIN_T_END,
        subsample=subsample,
    )
    val_config = TextTokenDatasetConfig(
        **base_dataset_kwargs,
        name="val",
        t_start=_VAL_T_START,
        t_end=_VAL_T_END,
        subsample=subsample,
    )

    train_dataset = TextTokenDataset(config=train_config, source=source)
    val_dataset = TextTokenDataset(config=val_config, source=source)

    model = TransformerClass(config=model_config, device=device, dtype=dtype)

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
            accumulation_steps=1,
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
        collate_fn=token_batch_collate,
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
        collate_fn=token_batch_collate,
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
