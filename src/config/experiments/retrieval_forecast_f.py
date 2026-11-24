"""Retrieval-forecast experiment, no-retrieval ("F") ablation variant.

The no-retrieval control for the multi-step-search family: the query
embedder, the vector retriever and all cross-attention into a retrieved
sequence are removed (see ``models.retrieval_forecast_f``). Same task,
data windows, filters, loss and training schedule as
``retrieval_forecast_e.py`` so the runs are directly comparable.

Own-embedding option: ``_OWN_EMBEDDING`` selects how each example's OWN
precomputed abstract embedding enters the token sequence --

- ``"append"``: one extra sequence slot after the padded token region
  (query-free access to the paper's own dense vector; no corpus
  interaction).
- ``"add"``: broadcast-added element-wise onto every token embedding.
- ``"none"``: pure token baseline.

Parameter matching (benchmark anchor): E's non-embedding budget is its
forecaster (~78M) plus the search machinery (~93M live) -- about 170M.
Plain self-attention + FFN blocks cost ~5.5M each at this width, so
``_N_LAYERS = 32`` (~176M) lands within a few percent of E's live
non-embedding total; E's ~7M of dead (never-called) modules are excluded
from the comparison by construction. With ``own_embedding="none"`` the
E-vs-F comparison is exactly "retrieval vs the same parameters spent on
forecast depth"; the F(append) - F(none) gap isolates the value of the
paper's own embedding without any retrieval.

Task: threshold ``citation_normalized_percentile`` at ``_THETA`` (0.90)
from the paper's title/abstract tokens (plus, optionally, the paper's own
abstract embedding).

No vector database is built: the only embedding data loaded is the
examples' own (an id-aligned ``VectorStoreDataset`` over the examples'
filter with ``id_col`` set), used as the model's own-embedding lookup
table. Rows with a null embedding are dropped from that table (and would
fail loudly at the first forward if such an id reached a token dataset).
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader

from utils import print_param_counts
from config.env import Env
from config.experiment import Experiment
from config.runtime import RunContext
from data import StratifiedClassSampler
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
from models.retrieval_forecast_f import RetrievalForecastF
from training.checkpointing import MlflowLocalCheckpointProcessor
from training.losses import BinaryCrossEntropyLoss
from training.strategies import ClassificationStrategy, StrategyConfig
from training.tracking import BinaryClassificationTracker

from config.experiment_configs.retrieval_forecast_f import (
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
    _MAX_LEN,
    _NUM_WORKERS,
    _N_LAYERS,
    _OWN_EMBEDDING,
    _PAD_TOKEN_ID,
    _SOURCE_NAME,
    _STORE_T_END,
    _STORE_T_START,
    _THETA,
    _TRAIN_PORTION,
    _TRAIN_T_END,
    _TRAIN_T_START,
    _VAL_T_END,
    _VAL_T_START,
    _WEIGHTS,
    _X_COLS,
    _Y_COL,
    seed,
)

# read_experiment_name (loader) resolves the run's MLflow experiment by AST
# scan for a literal module-level string; an import cannot stand in for it.
experiment_name: str = "RT-Temporal-Probe-L2"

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
    "_MAX_LEN",
    "_NUM_WORKERS",
    "_N_LAYERS",
    "_OWN_EMBEDDING",
    "_PAD_TOKEN_ID",
    "_SOURCE_NAME",
    "_STORE_T_END",
    "_STORE_T_START",
    "_THETA",
    "_TRAIN_PORTION",
    "_TRAIN_T_END",
    "_TRAIN_T_START",
    "_VAL_T_END",
    "_VAL_T_START",
    "_WEIGHTS",
    "_X_COLS",
    "_Y_COL",
    "experiment_name",
    "seed",
]


def build(
    runtime: RunContext,
    env: Env,
) -> Experiment[TokenBatch]:
    """Build the no-retrieval ("F") ablation experiment."""
    device = runtime.device
    dtype = runtime.dtype
    subsample = runtime.subsample if runtime.subsample is not None else SUBSAMPLE

    source = build_default_source_backend(env).get_source(_SOURCE_NAME)

    examples_filter_expr = _EXAMPLES_FILTER_EXPR

    base_dataset_kwargs = {
        "loc": _SOURCE_NAME,
        "x": _X_COLS,
        "y": _Y_COL,
        "meta_cols": ['field_name', 'cited_by_count', 'title_tokens', 'abstract_embedding'],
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
        "return_date": False,  # no retrieval: per-example dates unused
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
    # Own-embedding lookup table: the examples' own precomputed embeddings,
    # loaded with their ids (row-aligned by construction). No corpus filter
    # beyond the examples' own; no time bounds or recency filter -- this is
    # an input lookup, not a retrieval corpus.
    own_store_config = VectorStoreDatasetConfig(
        loc=_SOURCE_NAME,
        embedding_col=_EMBEDDING_COL,
        filter=examples_filter_expr,
        id_col="id",
        time_col=None,
        t_start=_STORE_T_START,
        t_end=_STORE_T_END,
        normalize=True,
        name="own-embedding-store",
    )
    own_store = VectorStoreDataset(config=own_store_config, source=source)

    train_dataset = RetrievalDataset(config=train_config, source=source)
    val_dataset = RetrievalDataset(config=val_config, source=source)

    # Per-epoch stratified portion sampling, driven by the config-level
    # _TRAIN_PORTION constant (independent of the config SUBSAMPLE value,
    # which stays a one-shot dataset slice). Each epoch draws _TRAIN_PORTION
    # of every class present without replacement. Validation keeps the full
    # (dataset-level subsampled) set so eval stays comparable across epochs.
    train_sampler: torch.utils.data.Sampler | None = None
    if _TRAIN_PORTION is not None:
        # Class labels from the raw target column, thresholded exactly like
        # TextTokenDataset.__getitem__ (y_raw > theta).
        train_labels = train_dataset.df_y["y"].list.first().gt(_THETA).to_list()
        train_sampler = StratifiedClassSampler(
            train_labels, portion=_TRAIN_PORTION
        )

    model = RetrievalForecastF(
        config=model_config,
        own_ids=own_store.ids,
        own_embeddings=own_store.db,
        device=device,
        dtype=dtype,
    )
    print_param_counts(
        model, embedder_attr="token_embed", label="RetrievalForecastF"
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
            examples_per_epoch=(
                len(train_sampler)
                if train_sampler is not None
                else len(train_dataset)
            ),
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
        sampler=train_sampler,
        # sampler and shuffle are mutually exclusive; shuffle applies only
        # when no stratified portion is configured.
        shuffle=train_sampler is None,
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
