"""RHLM classifier experiment.

Inputs: tokenised title/abstract (``abstract_tokens``).
Target: binary ``citation_normalized_percentile > THETA``.
Model: ``RHLMClass`` — the RHLM encoder with the decoder replaced by an
attention-pooling read-out that collapses the final ``n_cycles`` hidden states
to ``(B, n_out)``.

Instance values live in the gitignored
``config/experiment_configs/rhlm_class.py``, matching the RHLM convention.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader

from config.env import Env
from config.experiment import Experiment
from config.experiment_configs.rhlm_2_class import (
    ACC_STEPS,
    BATCH_SIZE_TRAIN,
    BATCH_SIZE_VAL,
    CHECKPOINT_INTERVAL,
    EPOCHS,
    EVAL_INTERVAL,
    MODEL_CONFIG,
    N_FINAL_STATES,
    NUM_WORKERS,
    OPTIMIZER_SPEC,
    SCHEDULER_SPEC,
    SOURCE_NAME,
    SUBSAMPLE,
    THETA,
    TRAIN_EXAMPLES_FILTER_EXPR,
    TRAIN_T_END,
    TRAIN_T_START,
    VAL_EXAMPLES_FILTER_EXPR,
    VAL_T_END,
    VAL_T_START,
    Y_COL,
    base_dataset_kwargs,
    seed,
)
from config.runtime import RunContext
from data.datasets.text_token_dataset import (
    TextTokenDataset,
    TextTokenDatasetConfig,
    token_batch_collate,
)
from data.datasets.types import TokenBatch
from data.sources import build_default_source_backend
from models.rhlm_2_class import (
    RHLMClass_2,
)
from training.checkpointing import MlflowLocalCheckpointProcessor
from training.losses import BinaryCrossEntropyLoss
from training.strategies import ClassificationStrategy, StrategyConfig
from training.tracking import BinaryClassificationTracker

experiment_name: str = "rhlm-class"


def build(
    runtime: RunContext,
    env: Env,
) -> Experiment[TokenBatch]:
    """Build the RHLM classification experiment."""
    device = runtime.device
    dtype = runtime.dtype
    subsample = runtime.subsample if runtime.subsample is not None else SUBSAMPLE

    source = build_default_source_backend(env).get_source(SOURCE_NAME)

    train_config = TextTokenDatasetConfig(
        **base_dataset_kwargs,
        y=Y_COL,
        theta=THETA,
        name="train",
        t_start=TRAIN_T_START,
        t_end=TRAIN_T_END,
        subsample=subsample,
        filter=TRAIN_EXAMPLES_FILTER_EXPR,
    )
    val_config = TextTokenDatasetConfig(
        **base_dataset_kwargs,
        y=Y_COL,
        theta=THETA,
        name="val",
        t_start=VAL_T_START,
        t_end=VAL_T_END,
        subsample=subsample,
        filter=VAL_EXAMPLES_FILTER_EXPR,
    )

    train_dataset = TextTokenDataset(config=train_config, source=source)
    val_dataset = TextTokenDataset(config=val_config, source=source)

    model = RHLMClass_2(
        cfg=MODEL_CONFIG,
        device=device,
        dtype=dtype,
        pool_states=N_FINAL_STATES,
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
            optimizer_spec=OPTIMIZER_SPEC,
            scheduler_spec=SCHEDULER_SPEC,
            stream=stream_context,
            device=device,
            accumulation_steps=ACC_STEPS,
            examples_per_epoch=len(train_dataset),
            mat_mul_precision="high",
        )
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE_TRAIN,
        num_workers=NUM_WORKERS,
        prefetch_factor=4,
        persistent_workers=True,
        pin_memory=True,
        shuffle=True,
        drop_last=True,
        collate_fn=token_batch_collate,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE_VAL,
        num_workers=NUM_WORKERS,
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
        seed=seed,
        experiment_name=experiment_name,
        model=model,
        strategy=strategy,
        tracker=tracker,
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoints=checkpoints,
        epochs=EPOCHS,
        eval_interval=EVAL_INTERVAL,
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )
