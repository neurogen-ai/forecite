"""Shared build plumbing for the retrieval-forecast experiment family (F1).

Variants A and B differ only in their module constants and their model
wiring; everything else here — source resolution, the shared dataset
kwargs, the train/val configs, the vector store, strategy wiring, both
DataLoaders, and the checkpoint processor — is family plumbing. Loss and
tracker are variant-owned parameters of :func:`assemble_experiment` per the
contract: they are model wiring the variant owns, not helper internals.

Two phases, because the model is variant wiring that needs the store: the
variant builds its spec, calls :func:`prepare_parts`, constructs its model
from ``parts.store``, then calls :func:`assemble_experiment`, passing its own
loss and tracker.

This module is imported only by experiment modules at build time, never on
the CLI import path, so its module-level heavy imports are legal under
``docs/design/lazy-import-boundary.md``.

No per-variant callbacks: a new family variant is one variant file plus
nothing here.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date
from typing import Any

import polars as pl
import torch
from torch import nn
from torch.utils.data import DataLoader

from config.env import Env
from config.experiment import Experiment
from config.numerics import NumericsConfig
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
from training.checkpointing import MlflowCheckpointProcessor
from training.losses import BinaryCrossEntropyLoss
from training.optimizers.specs import AdamWSpec
from training.schedulers import WarmupCosineSpec
from training.strategies import ClassificationStrategy, StrategyConfig
from training.tracking import BinaryClassificationTracker


@dataclass(frozen=True, kw_only=True)
class FamilySpec:
    """One variant's module-level constants, passed through unchanged."""

    # Identity.
    experiment_name: str
    seed: int | None

    # Data scope.
    source_name: str
    x_cols: list[str]
    y_col: list[str]
    meta_cols: list[str]
    examples_filter: pl.Expr
    corpus_filter: pl.Expr
    weights: torch.Tensor
    theta: float
    max_len: int
    pad_token_id: int
    train_window: tuple[date, date]
    val_window: tuple[date, date]
    store_t_start: date
    store_t_end: date
    embedding_col: str
    db_max_rows: int
    delta_years: float
    subsample: int | None = None

    # Training wiring constants.
    batch_size_train: int
    batch_size_val: int
    num_workers: int
    persistent_workers: bool
    accumulation_steps: int
    optimizer_spec: AdamWSpec
    scheduler_spec: WarmupCosineSpec
    epochs: int
    eval_interval: int
    checkpoint_interval: int


@dataclass(frozen=True, kw_only=True)
class FamilyParts:
    """What the plumbing builds before the model exists."""

    store: VectorStoreDataset
    train_dataset: RetrievalDataset
    val_dataset: RetrievalDataset
    stream_context: Any  # torch.cuda.stream context or nullcontext()


def prepare_parts(
    spec: FamilySpec,
    runtime: RunContext,
    env: Env,
) -> FamilyParts:
    """Source resolution, the shared dataset kwargs, train/val configs,
    and the vector store."""
    subsample = spec.subsample

    source = build_default_source_backend(env).get_source(spec.source_name)

    # Training rows and corpus rows carry deliberately separate filter
    # expressions so example scope and corpus scope can differ (AD4).
    base_dataset_kwargs: dict[str, Any] = {
        "loc": spec.source_name,
        "x": spec.x_cols,
        "y": spec.y_col,
        "meta_cols": spec.meta_cols,
        "filter": spec.examples_filter,
        "weights": spec.weights,
        "max_len": spec.max_len,
        "pad_token_id": spec.pad_token_id,
        "pad": True,
        "truncate": True,
        "truncate_method": "drop",
        "time_col": "publication_date",
        "id_col": "id",
        "return_id": True,
        "return_date": True,
        "theta": spec.theta,
    }

    train_config = TextTokenDatasetConfig(
        **base_dataset_kwargs,
        name="train",
        t_start=spec.train_window[0],
        t_end=spec.train_window[1],
        subsample=subsample,
    )
    val_config = TextTokenDatasetConfig(
        **base_dataset_kwargs,
        name="val",
        t_start=spec.val_window[0],
        t_end=spec.val_window[1],
        subsample=subsample,
    )
    # Vector database: precomputed embeddings loaded straight from the
    # parquet embedding column.
    store_config = VectorStoreDatasetConfig(
        loc=spec.source_name,
        embedding_col=spec.embedding_col,
        filter=spec.corpus_filter,
        max_rows=spec.db_max_rows,
        normalize=True,
        t_start=spec.store_t_start,
        t_end=spec.store_t_end,
        delta_years=spec.delta_years,
        name="vector-store",
    )
    store = VectorStoreDataset(config=store_config, source=source)

    train_dataset = RetrievalDataset(config=train_config, source=source)
    val_dataset = RetrievalDataset(config=val_config, source=source)

    if runtime.device.type == "cuda":
        stream = torch.cuda.Stream()
        stream_context = torch.cuda.stream(stream)
    else:
        stream_context = nullcontext()

    return FamilyParts(
        store=store,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        stream_context=stream_context,
    )


def assemble_experiment(
    spec: FamilySpec,
    parts: FamilyParts,
    model: nn.Module,
    loss_fn: BinaryCrossEntropyLoss,
    tracker: BinaryClassificationTracker,
    runtime: RunContext,
    env: Env,
) -> Experiment[TokenBatch]:
    """Strategy wiring, both DataLoaders, the checkpoint processor, and the
    Experiment, including the seed copy and the cadence scalars."""

    strategy = ClassificationStrategy(
        config=StrategyConfig(
            model=model,
            loss_fn=loss_fn,
            tracker=tracker,
            optimizer_spec=spec.optimizer_spec,
            scheduler_spec=spec.scheduler_spec,
            stream=parts.stream_context,
            device=runtime.device,
            accumulation_steps=spec.accumulation_steps,
            examples_per_epoch=len(parts.train_dataset),
            # Preserve the pre-fine-grained default: the family variants used
            # the old NumericsConfig() default of mat_mul_precision="high",
            # which maps to TF32. Declaring it explicitly keeps their numerics
            # frozen while the NumericsConfig default becomes torch's own.
            numerics=NumericsConfig(matmul_fp32_precision="tf32"),
        )
    )

    train_loader = DataLoader(
        parts.train_dataset,
        batch_size=spec.batch_size_train,
        num_workers=spec.num_workers,
        prefetch_factor=4,
        persistent_workers=spec.persistent_workers,
        pin_memory=True,
        shuffle=True,
        drop_last=True,
        collate_fn=token_batch_collate,
    )
    val_loader = DataLoader(
        parts.val_dataset,
        batch_size=spec.batch_size_val,
        num_workers=spec.num_workers,
        prefetch_factor=4,
        persistent_workers=spec.persistent_workers,
        pin_memory=True,
        shuffle=False,
        drop_last=False,
        collate_fn=token_batch_collate,
    )

    checkpoints = MlflowCheckpointProcessor(
        artifact_loc=env.artifact_loc,
        tracking_uri=env.tracking_uri,
        experiment_name=spec.experiment_name,
    )

    return Experiment(
        experiment_name=spec.experiment_name,
        seed=spec.seed,
        model=model,
        strategy=strategy,
        tracker=tracker,
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoints=checkpoints,
        epochs=spec.epochs,
        eval_interval=spec.eval_interval,
        checkpoint_interval=spec.checkpoint_interval,
    )
