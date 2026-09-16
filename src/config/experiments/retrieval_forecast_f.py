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
from datetime import date

import polars as pl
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
from models.retrieval_forecast_f import (
    RetrievalForecastF,
    RetrievalModelConfigF,
)
from training.checkpointing import MlflowLocalCheckpointProcessor
from training.losses import BinaryCrossEntropyLoss
from training.optimizers.specs import AdamWSpec
from training.schedulers import WarmupCosineSpec
from training.strategies import ClassificationStrategy, StrategyConfig
from training.tracking import BinaryClassificationTracker

experiment_name: str = "RetrievalForecast-cited-gr-1-theta-5"

_SOURCE_NAME = "chemistty-lowercase-2-embedded-2"
_X_COLS = ["title_tokens", "abstract_tokens"]
_Y_COL = ["citation_normalized_percentile"]
_MAX_LEN = 256
_PAD_TOKEN_ID = 0  # Must match the tokenizer used during preprocessing.
_BATCH_SIZE_TRAIN = 64
_BATCH_SIZE_VAL = 64
_ACC_STEPS = 1024 // _BATCH_SIZE_TRAIN
_NUM_WORKERS = 2
_EPOCHS = 8

# No-retrieval ("F") parameters. _N_LAYERS = 32 sizes the plain block stack
# to E's live non-embedding parameter budget (~170M at ~5.5M per block; see
# module docstring).
_N_LAYERS = 18

_STORE_T_START = date(2000, 1, 1)
_STORE_T_END = date(2011, 1, 1)

# Own-embedding injection mode ("none" | "append" | "add"); see
# models.retrieval_forecast_f. "append" grants query-free access to the
# paper's own embedding; flip to "none" for the pure depth-matched baseline.
_OWN_EMBEDDING = "none"

_EMBEDDING_COL = "abstract_embedding"  # precomputed parquet embedding column
_EMBEDDING_DIM = 768  # output dim of the registered preprocess embedders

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
) -> Experiment[TokenBatch]:
    """Build the no-retrieval ("F") ablation experiment."""
    device = runtime.device
    dtype = runtime.dtype
    subsample = runtime.subsample

    source = build_default_source_backend(env).get_source(_SOURCE_NAME)

    examples_filter_expr = _EXAMPLES_FILTER_EXPR

    base_dataset_kwargs = {
        "loc": _SOURCE_NAME,
        "x": _X_COLS,
        "y": _Y_COL,
        "meta_cols": ['field_name', 'cited_by_count'],
        "filter": examples_filter_expr,
        "weights": torch.tensor([
            0.6222258753904324, 2.5453934095494284
        ]),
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
        name="train-retrieval",
        t_start=date(2000, 1, 1),
        t_end=date(2005, 1, 1),
        subsample=subsample,
    )
    val_config = TextTokenDatasetConfig(
        **base_dataset_kwargs,
        name="val-retrieval",
        t_start=date(2010, 1, 1),
        t_end=date(2011, 1, 1),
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

    model_config = RetrievalModelConfigF(
        n_heads=4,
        n_layers=_N_LAYERS,
        vocab_size=201_088,
        embed_dim=_EMBEDDING_DIM,  # must match the precomputed embedding dim
        hidden_dim=2048,
        n_out=1,
        dropout=0.1,
        max_len=_MAX_LEN,
        own_embedding=_OWN_EMBEDDING,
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
        eval_interval=1,
        checkpoint_interval=1,
    )
