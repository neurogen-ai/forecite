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

import polars as pl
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
from models.retrieval_forecast_f3 import (
    RetrievalForecastF3,
    RetrievalModelConfigF3,
)
from training.checkpointing import MlflowLocalCheckpointProcessor
from training.losses import BinaryCrossEntropyLoss
from training.optimizers.specs import AdamWSpec
from training.schedulers import WarmupCosineSpec
from training.strategies import ClassificationStrategy, StrategyConfig
from training.tracking import BinaryClassificationTracker

experiment_name: str = "RetrievalForecast-cited-gr-1-theta-5"

_SOURCE_NAME = "chemistty-lowercase-2-embedded-2"
_EMBEDDING_COL = "abstract_embedding"  # precomputed parquet embedding column
_EMBEDDING_DIM = 768  # output dim of the registered preprocess embedders
_Y_COL = "citation_normalized_percentile"

_BATCH_SIZE_TRAIN = 32
_BATCH_SIZE_VAL = 64
_ACC_STEPS = 1024 // _BATCH_SIZE_TRAIN
_NUM_WORKERS = 2
_EPOCHS = 8

# Deep-FFN baseline parameters: 12 residual FFN blocks (see module docstring).
_N_FFN_LAYERS = 12
_HIDDEN_DIM = 2048

# Training/eval rows: same filter as the retrieval variants (Chemistry
# papers with >= 1 citation); the binary target is the
# ``citation_normalized_percentile > _THETA`` threshold.
_EXAMPLES_FILTER_EXPR = (
    (pl.col('cited_by_count') >= 1) & (pl.col('field_name') == 'Chemistry')
)
_THETA = 0.90


def build(
    runtime: RunContext,
    env: Env,
) -> Experiment:
    """Build the deep-FFN-over-embedding ("F3") baseline experiment."""
    device = runtime.device
    dtype = runtime.dtype
    subsample = runtime.subsample

    source = build_default_source_backend(env).get_source(_SOURCE_NAME)

    examples_filter_expr = _EXAMPLES_FILTER_EXPR

    base_dataset_kwargs = {
        "loc": _SOURCE_NAME,
        "embedding_col": _EMBEDDING_COL,
        "y": _Y_COL,
        "filter": examples_filter_expr,
        "weights": torch.tensor([
            0.6222258753904324, 2.5453934095494284
        ]),
        "theta": _THETA,
        "time_col": "publication_date",
        "id_col": "id",
        "name": "embedding-rows",
    }

    train_dataset = EmbeddingDataset(
        config=EmbeddingDatasetConfig(
            **base_dataset_kwargs,
            t_start=date(2000, 1, 1),
            t_end=date(2005, 1, 1),
            subsample=subsample,
        ),
        source=source,
    )
    val_dataset = EmbeddingDataset(
        config=EmbeddingDatasetConfig(
            **base_dataset_kwargs,
            t_start=date(2010, 1, 1),
            t_end=date(2011, 1, 1),
            subsample=subsample,
        ),
        source=source,
    )

    model_config = RetrievalModelConfigF3(
        embed_dim=_EMBEDDING_DIM,  # must match the embedding column dim
        n_ffn_layers=_N_FFN_LAYERS,
        hidden_dim=_HIDDEN_DIM,
        n_out=1,
        dropout=0.1,
    )
    model = RetrievalForecastF3(model_config, device=device, dtype=dtype)

    loss_fn = BinaryCrossEntropyLoss(config=None)
    tracker = BinaryClassificationTracker(device=device, dtype=dtype)

    if device.type == "cuda":
        stream = torch.cuda.Stream()
        stream_context = torch.cuda.stream(stream)
    else:
        stream_context = nullcontext()

    optimizer_spec = AdamWSpec(lr=1e-4, weight_decay=1e-3)
    scheduler_spec = WarmupCosineSpec(
        milestones=(2,),
        warmup_start_factor=1e-2,
        eta_min=1e-6,
        epochs=_EPOCHS,
    )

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
        model=model,
        strategy=strategy,
        tracker=tracker,
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoints=checkpoints,
        epochs=_EPOCHS,
        eval_interval=1,
        checkpoint_interval=1,
    )
