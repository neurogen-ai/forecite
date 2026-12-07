from __future__ import annotations

from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader, RandomSampler

from neurogen.config.env import Env
from neurogen.config.experiment import Experiment
from neurogen.config.experiment_configs.rhae_gen_base import *
from neurogen.config.runtime import RunContext
from neurogen.data.datasets.text_sequence_dataset import (
    TextSequenceDataset,
    TextSequenceDatasetConfig,
)
from neurogen.data.datasets.types import TextSequenceBatch
from neurogen.data.sources import resolve_dataset_source
from neurogen.models.rhae_gen_base import (
    RHAEGenBase,
)
from neurogen.training.auto_batch import resolve_batch_size
from neurogen.training.checkpointing import (
    ArtifactProcessor,
    CompositeArtifactProcessor,
    MLflowArtifactProcessor,
    S3ArtifactProcessor,
)
from neurogen.training.losses import SequenceCrossEntropyLoss
from neurogen.training.strategies import StrategyConfig, TextSequenceStrategy
from neurogen.training.tracking import GenMode, ShowcaseConfig, TextAutoencoderTracker
from neurogen.utils import print_param_counts


# Per-experiment artifact transport limits. The S3 processor caches 20 GiB of
# checkpoints per run locally; the MLflow processor accepts artifacts up to
# 512 MiB and declines checkpoint-sized objects above that.
LOCAL_CHECKPOINT_BYTES = 20 * 1024**3
CHECKPOINT_MLFLOW_LIMIT = 512 * 1024**2


def _build_checkpoints(env: Env, experiment_name: str) -> ArtifactProcessor:
    """Build this experiment's explicit artifact processor stack.

    The artifact URI selects the backend; S3 endpoint identity comes from
    ``[source.s3]`` in machine settings. There is no config-driven backend
    selector, so an unknown URI fails here rather than silently defaulting.
    """
    mlflow = MLflowArtifactProcessor(
        tracking_uri=env.tracking_uri,
        experiment_name=experiment_name,
        max_object_bytes=CHECKPOINT_MLFLOW_LIMIT,
    )
    if env.artifact_uri == "mlflow://":
        return mlflow
    if not env.artifact_uri.startswith("s3://"):
        raise ValueError(
            f"Unsupported artifact URI {env.artifact_uri!r}; "
            "use mlflow:// or s3://<bucket>[/<prefix>]"
        )
    s3 = env.source.get("s3", {})
    if not isinstance(s3, dict) or not s3.get("endpoint_url"):
        raise ValueError(
            "s3:// artifact_uri requires [source.s3].endpoint_url in machine "
            "settings"
        )
    return CompositeArtifactProcessor(
        processors=(
            S3ArtifactProcessor(
                artifact_uri=env.artifact_uri,
                endpoint_url=s3["endpoint_url"],
                region=s3.get("region", "auto"),
                path_style=s3.get("path_style", True),
                local_cache_bytes=LOCAL_CHECKPOINT_BYTES,
            ),
            mlflow,
        )
    )


def build(
    runtime: RunContext,
    env: Env,
) -> Experiment[TextSequenceBatch]:
    """Build the retrieval-forecast experiment."""
    device = runtime.device
    dtype = NUMERICS.torch_dtype

    train_source = resolve_dataset_source(
        str(base_dataset_kwargs["loc"]),
        env,
        dataset="train",
        max_workers=STAGING_MAX_WORKERS,
        retries=STAGING_RETRIES,
        disk_reserve=STAGING_DISK_RESERVE,
    )
    val_source = resolve_dataset_source(
        str(base_dataset_kwargs["loc"]),
        env,
        dataset="val",
        max_workers=STAGING_MAX_WORKERS,
        retries=STAGING_RETRIES,
        disk_reserve=STAGING_DISK_RESERVE,
    )

    train_config = TextSequenceDatasetConfig(
        **base_dataset_kwargs,
        name="train",
        t_start=TRAIN_T_START,
        t_end=TRAIN_T_END,
        subsample=SUBSAMPLE,
        filter=TRAIN_EXAMPLES_FILTER_EXPR,
    )
    val_config = TextSequenceDatasetConfig(
        **base_dataset_kwargs,
        name="val",
        t_start=VAL_T_START,
        t_end=VAL_T_END,
        subsample=SUBSAMPLE,
        filter=VAL_EXAMPLES_FILTER_EXPR,
    )

    train_dataset = TextSequenceDataset(config=train_config, source=train_source)
    val_dataset = TextSequenceDataset(config=val_config, source=val_source)

    # Per-epoch random subset: draw TRAIN_SAMPLES_PER_EPOCH indices without
    # replacement from the full dataset, reshuffled each epoch. Gives virtual
    # epochs of that many examples instead of one full pass.
    train_sampler = RandomSampler(train_dataset, num_samples=TRAIN_SAMPLES_PER_EPOCH)

    model = RHAEGenBase(
        cfg=MODEL_CONFIG,
        device=device,
        dtype=dtype,
    )
    params = print_param_counts(model, embedder_attr="embed", label="RHAEGenBase")

    loss_fn = SequenceCrossEntropyLoss(n_classes=VOCAB_SIZE, ignore_index=PAD_TOKEN_ID)
    tracker = TextAutoencoderTracker(
        device=device, dtype=dtype, corpus_metrics=CORPUS_METRICS
    )

    if device.type == "cuda":
        stream = torch.cuda.Stream()
        stream_context = torch.cuda.stream(stream)
    else:
        stream_context = nullcontext()

    strategy = TextSequenceStrategy(
        config=StrategyConfig(
            model=model,
            loss_fn=loss_fn,
            tracker=tracker,
            optimizer_spec=OPTIMIZER_SPEC,
            scheduler_spec=SCHEDULER_SPEC,
            stream=stream_context,
            device=device,
            accumulation_examples=ACCUMULATION_EXAMPLES,
            examples_per_epoch=len(train_sampler),
            numerics=NUMERICS,
            showcase=ShowcaseConfig(
                n_examples=8,
                mode=GenMode.CONTINUATION,
                n_prompt_tokens=1024,
                max_new_tokens=512,
                seed=seed,
            ),
        )
    )

    batch_size_train = resolve_batch_size(
        configured=BATCH_SIZE_TRAIN,
        dataset=train_dataset,
        strategy=strategy,
        training=True,
        batch_size_max=ACCUMULATION_EXAMPLES,
    )
    batch_size_val = resolve_batch_size(
        configured=BATCH_SIZE_VAL,
        dataset=val_dataset,
        strategy=strategy,
        training=False,
        batch_size_max=ACCUMULATION_EXAMPLES,
    )
    strategy.set_batch_size(batch_size_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size_train,
        num_workers=NUM_WORKERS,
        prefetch_factor=4,
        persistent_workers=True,
        pin_memory=True,
        sampler=train_sampler,
        shuffle=False,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size_val,
        num_workers=NUM_WORKERS,
        prefetch_factor=4,
        persistent_workers=True,
        pin_memory=True,
        shuffle=False,
        drop_last=False,
    )

    checkpoints = _build_checkpoints(env, experiment_name)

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
        param_counts=params,
    )
