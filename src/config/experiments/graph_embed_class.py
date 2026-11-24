"""First dependency-injected experiment file.

This is a 1:1 port of the historical defaults from the old singleton config
module (``config/data.py``, ``config/model.py``, ``config/train.py``) into a
single self-contained experiment module per plan 1.0 (v3) phase 4.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader

from config.env import Env
from config.experiment import Experiment
from config.runtime import RunContext
from data.datasets.graph_dataset import GraphDataset, CitationGraphDatasetConfig
from data.datasets.types import CitationGraphDatasetOutput
from data.formaters import GraphFormater
from data.sources import build_default_source_backend
from models import EmbedGraphClass
from training.checkpointing import MlflowCheckpointProcessor
from training.losses import BinaryCrossEntropyLoss
from training.strategies import ClassificationStrategy, StrategyConfig
from training.tracking import BinaryClassificationTracker

from config.experiment_configs.graph_embed_class import (
    MODEL_CONFIG as _model_config,
    OPTIMIZER_SPEC as _optimizer_spec,
    SCHEDULER_SPEC as _scheduler_spec,
    SUBSAMPLE,
    _BATCH_SIZE,
    _CHECKPOINT_INTERVAL,
    _DATASET_MAX_LEN,
    _EPOCHS,
    _EVAL_INTERVAL,
    _EXAMPLES_FILTER_EXPR,
    _GRAPH_MAX_LEN,
    _NUM_WORKERS,
    _PREFETCH_FACTOR,
    _SOURCE_NAME,
    _TOP_K,
    _TRAIN_T_END,
    _TRAIN_T_START,
    _VAL_T_END,
    _VAL_T_START,
    _WEIGHTS,
)

experiment_name: str = "General-2-graph-embed"

model_config = _model_config
optimizer_spec = _optimizer_spec
scheduler_spec = _scheduler_spec

# Re-exports: the constants live in the config file; binding them here keeps
# the module namespace identical for the param-log UPPERCASE harvest.
__all__ = [
    "_BATCH_SIZE",
    "_CHECKPOINT_INTERVAL",
    "_DATASET_MAX_LEN",
    "_EPOCHS",
    "_EVAL_INTERVAL",
    "_EXAMPLES_FILTER_EXPR",
    "_GRAPH_MAX_LEN",
    "_NUM_WORKERS",
    "_PREFETCH_FACTOR",
    "_SOURCE_NAME",
    "_TOP_K",
    "_TRAIN_T_END",
    "_TRAIN_T_START",
    "_VAL_T_END",
    "_VAL_T_START",
    "_WEIGHTS",
    "experiment_name",
]


def build(
    runtime: RunContext,
    env: Env,
) -> Experiment[CitationGraphDatasetOutput]:
    """Build the full experiment object graph from the injected runtime and env."""
    device = runtime.device
    dtype = runtime.dtype
    subsample = runtime.subsample if runtime.subsample is not None else SUBSAMPLE

    source = build_default_source_backend(env).get_source(_SOURCE_NAME)

    filter_expr = _EXAMPLES_FILTER_EXPR

    base_dataset_kwargs = {
        "x": ["title abstract_embedding"],
        "y": ["cited_by_delta_years_first"],
        "meta_cols": ["field_id", "subfield_name", "cited_by_count"],
        "filter": filter_expr,
        "pad_value": torch.zeros(768, dtype=torch.float32),
        "shuffle": False,
        "sample": None,
        "loc": _SOURCE_NAME,
        "return_mask": True,
        "truncate": True,
        "truncate_method": "drop",
        "pad": True,
        "auto_remove": True,
        "time_col": "publication_date",
        "category_cols": ["topic_name", "subfield_name", "field_name", "type"],
        "sort_cols": ["publication_date"],
        "top_k": _TOP_K,
        "add_x": ["title abstract_embedding"],
        "graph_max_len": _GRAPH_MAX_LEN,
        "max_mem_rows": int(1e6),
    }

    train_config = CitationGraphDatasetConfig(
        **base_dataset_kwargs,
        name="train",
        max_len=_DATASET_MAX_LEN,
        t_start=_TRAIN_T_START,
        t_end=_TRAIN_T_END,
        return_id=False,
        weights=_WEIGHTS,
        subsample=subsample,
    )
    val_config = CitationGraphDatasetConfig(
        **base_dataset_kwargs,
        name="val",
        max_len=_DATASET_MAX_LEN,
        t_start=_VAL_T_START,
        t_end=_VAL_T_END,
        return_id=True,
        weights=None,
        subsample=subsample,
    )

    train_formater = GraphFormater(
        max_len=_DATASET_MAX_LEN,
        graph_max_len=_GRAPH_MAX_LEN,
        top_k=_TOP_K,
        pad=True,
        truncate=True,
        truncate_method="drop",
        return_mask=True,
        return_id=False,
        weights=_WEIGHTS,
    )
    val_formater = GraphFormater(
        max_len=_DATASET_MAX_LEN,
        graph_max_len=_GRAPH_MAX_LEN,
        top_k=_TOP_K,
        pad=True,
        truncate=True,
        truncate_method="drop",
        return_mask=True,
        return_id=True,
        weights=None,
    )

    train_dataset = GraphDataset(
        config=train_config,
        source=source,
        formater=train_formater,
    )
    val_dataset = GraphDataset(
        config=val_config,
        source=source,
        formater=val_formater,
    )

    model = EmbedGraphClass(config=model_config, device=device, dtype=dtype)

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
        prefetch_factor=_PREFETCH_FACTOR,
        persistent_workers=False,
        pin_memory=True,
        shuffle=False,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=_BATCH_SIZE,
        num_workers=_NUM_WORKERS,
        prefetch_factor=_PREFETCH_FACTOR,
        persistent_workers=False,
        pin_memory=True,
        shuffle=False,
        drop_last=True,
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
