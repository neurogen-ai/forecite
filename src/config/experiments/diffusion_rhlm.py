from __future__ import annotations

from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader

from config.env import Env
from config.experiment import Experiment
from config.experiment_configs.diffusion_rhlm import *
from config.runtime import RunContext
from data.datasets.text_sequence_dataset import (
    TextSequenceDataset,
    TextSequenceDatasetConfig,
)
from data.datasets.types import TextSequenceBatch
from data.sources import build_default_source_backend
from models.diffusion_rhlm import (
    DiffusionRHLM,
)
from training.checkpointing import MlflowLocalCheckpointProcessor
from training.losses import CrossEntropyLoss
from training.strategies import (
    DiffusionStrategyConfig,
    InnerDiffusionTextSequenceStrategy,
)
from training.tracking import TextAutoencoderTracker
from utils import print_param_counts

experiment_name: str = "diffusion-rhlm"


def build(
    runtime: RunContext,
    env: Env,
) -> Experiment[TextSequenceBatch]:
    """Build the diffusion RHLM experiment."""
    device = runtime.device
    dtype = runtime.dtype
    subsample = runtime.subsample if runtime.subsample is not None else SUBSAMPLE

    source = build_default_source_backend(env).get_source(SOURCE_NAME)

    train_config = TextSequenceDatasetConfig(
        **base_dataset_kwargs,
        name="train",
        t_start=TRAIN_T_START,
        t_end=TRAIN_T_END,
        subsample=subsample,
        filter=TRAIN_EXAMPLES_FILTER_EXPR,
    )
    val_config = TextSequenceDatasetConfig(
        **base_dataset_kwargs,
        name="val",
        t_start=VAL_T_START,
        t_end=VAL_T_END,
        subsample=subsample,
        filter=VAL_EXAMPLES_FILTER_EXPR,
    )

    train_dataset = TextSequenceDataset(config=train_config, source=source)
    val_dataset = TextSequenceDataset(config=val_config, source=source)

    model = DiffusionRHLM(
        cfg=MODEL_CONFIG,
        device=device,
        dtype=dtype,
    )

    loss_fn = CrossEntropyLoss(n_classes=VOCAB_SIZE, ignore_index=PAD_TOKEN_ID)
    tracker = TextAutoencoderTracker(device=device, dtype=dtype)

    if device.type == "cuda":
        stream = torch.cuda.Stream()
        stream_context = torch.cuda.stream(stream)
    else:
        stream_context = nullcontext()

    strategy = InnerDiffusionTextSequenceStrategy(
        config=DiffusionStrategyConfig(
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
            time_low=TIME_LOW,
            time_high=TIME_HIGH,
            time_sampler=TIME_SAMPLER,
            n_sampling_steps=N_SAMPLING_STEPS,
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
