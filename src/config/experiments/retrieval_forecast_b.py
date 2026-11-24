from __future__ import annotations

from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader

from utils import print_param_counts
from config.env import Env
from config.experiment import Experiment
from config.runtime import RunContext
from data.datasets.retrieval_dataset import (
    RetrievalDataset,
    VectorStoreDataset,
    VectorStoreDatasetConfig,
)
from data.datasets.text_token_dataset import (
    TextTokenDatasetConfig,
    token_batch_collate,
)
from data.datasets.types import TokenBatch
from data.sources import build_default_source_backend
from models.retrieval_forecast_b import (
    RetrievalForecastB,
)
from training.checkpointing import MlflowLocalCheckpointProcessor
from training.losses import BinaryCrossEntropyLoss
from training.strategies import ClassificationStrategy, StrategyConfig
from training.tracking import BinaryClassificationTracker

from config.experiment_configs.retrieval_forecast_e2 import (
    MODEL_CONFIG as _model_config,
    OPTIMIZER_SPEC as _optimizer_spec,
    SCHEDULER_SPEC as _scheduler_spec,
    SUBSAMPLE,
    _ACC_STEPS,
    _BATCH_SIZE_TRAIN,
    _BATCH_SIZE_VAL,
    _CHECKPOINT_INTERVAL,
    _CORPUS_FILTER_EXPR,
    _DB_MAX_ROWS,
    _DELTA_YEARS,
    _EMBEDDING_COL,
    _EMBEDDING_DIM,
    _EPOCHS,
    _EVAL_INTERVAL,
    _EXAMPLES_FILTER_EXPR,
    _FORECASTER_CROSS_AFTER,
    _FORECASTER_CROSS_EVERY,
    _FORECASTER_CROSS_UNTIL,
    _MAX_LEN,
    _NUM_WORKERS,
    _N_CANDIDATES,
    _N_PRE_FFN_LAYERS,
    _N_QUERIES,
    _N_SEARCH_LAYERS,
    _N_SEARCH_STEPS,
    _N_SEARCH_VECTORS,
    _PAD_TOKEN_ID,
    _SOURCE_NAME,
    _STORE_T_END,
    _STORE_T_START,
    _THETA,
    _TOP_K,
    _TRAIN_T_END,
    _TRAIN_T_START,
    _VAL_T_END,
    _VAL_T_START,
    _WEIGHTS,
    _X_COLS,
    _Y_COL,
)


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
    "_CORPUS_FILTER_EXPR",
    "_DB_MAX_ROWS",
    "_DELTA_YEARS",
    "_EMBEDDING_COL",
    "_EMBEDDING_DIM",
    "_EPOCHS",
    "_EVAL_INTERVAL",
    "_EXAMPLES_FILTER_EXPR",
    "_FORECASTER_CROSS_AFTER",
    "_FORECASTER_CROSS_EVERY",
    "_FORECASTER_CROSS_UNTIL",
    "_MAX_LEN",
    "_NUM_WORKERS",
    "_N_CANDIDATES",
    "_N_PRE_FFN_LAYERS",
    "_N_QUERIES",
    "_N_SEARCH_LAYERS",
    "_N_SEARCH_STEPS",
    "_N_SEARCH_VECTORS",
    "_PAD_TOKEN_ID",
    "_SOURCE_NAME",
    "_STORE_T_END",
    "_STORE_T_START",
    "_THETA",
    "_TOP_K",
    "_TRAIN_T_END",
    "_TRAIN_T_START",
    "_VAL_T_END",
    "_VAL_T_START",
    "_WEIGHTS",
    "_X_COLS",
    "_Y_COL",
]


def build(
    runtime: RunContext,
    env: Env,
) -> Experiment[TokenBatch]:
    """Build the retrieval-forecast experiment."""
    device = runtime.device
    dtype = runtime.dtype
    subsample = runtime.subsample if runtime.subsample is not None else SUBSAMPLE

    source = build_default_source_backend(env).get_source(_SOURCE_NAME)

    # Training rows: Medicine only; corpus: all fields with >= 1 citation
    # (the two filters are deliberately separate expressions so example
    # scope and corpus scope can differ).
    examples_filter_expr = _EXAMPLES_FILTER_EXPR
    corpus_filter_expr = _CORPUS_FILTER_EXPR

    base_dataset_kwargs = {
        "loc": _SOURCE_NAME,
        "x": _X_COLS,
        "y": _Y_COL,
        "meta_cols": ['field_name', 'cited_by_count'],
        "filter": examples_filter_expr,
        "weights": _WEIGHTS,
        "max_len": _MAX_LEN,
        "pad_token_id": _PAD_TOKEN_ID,
        "pad": True,
        "truncate": True,
        "truncate_method": "drop",
        "auto_remove": True,
        "time_col": "publication_date",
        "id_col": "id",
        "return_id": True,
        "return_date": True,
        "theta": _THETA,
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
    # Vector database: precomputed embeddings of all papers with >= 1
    # citation, loaded straight from the parquet embedding column.
    store_config = VectorStoreDatasetConfig(
        loc=_SOURCE_NAME,
        embedding_col=_EMBEDDING_COL,
        filter=corpus_filter_expr,
        max_rows=_DB_MAX_ROWS,
        normalize=True,
        t_start=_STORE_T_START,
        t_end=_STORE_T_END,
        delta_years=_DELTA_YEARS,
        name="vector-store",
    )
    store = VectorStoreDataset(config=store_config, source=source)

    train_dataset = RetrievalDataset(config=train_config, source=source)
    val_dataset = RetrievalDataset(config=val_config, source=source)

    # E2 builds its own embedder from this single config source (no
    # separate embedder construction, no wiring guards).
    model = RetrievalForecastE2(
        config=model_config,
        db=store.db,
        store_search=store.search,
        store_dates=store.dates,
        delta_years=store.config.delta_years,
        device=device,
        dtype=dtype,
    )
    print_param_counts(
        model, embedder_attr="token_embed", label="RetrievalForecastE2"
    )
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
        collate_fn=token_batch_collate,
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
        collate_fn=token_batch_collate,
    )

    checkpoints = MlflowLocalCheckpointProcessor(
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
