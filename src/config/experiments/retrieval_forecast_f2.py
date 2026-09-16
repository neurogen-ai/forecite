"""Retrieval-forecast experiment, self-embedding neighbours ("F2") variant.

Same task, data windows, filters, loss and training schedule as
``retrieval_forecast_f.py``; the only difference is the own-embedding mode
(see ``models.retrieval_forecast_f2``): ``own_embedding="neighbors"`` uses
each example's OWN precomputed abstract embedding as the query into the
vector database and retrieves the ``_N_NEIGHBORS`` nearest rows at least
``_DELTA_YEARS`` older than the example. The forecaster (F's plain token
trunk, here as interleaved blocks) consumes the neighbours via E2-style
cross-attention wherever the ``_FORECASTER_CROSS_*`` band selects a layer;
nothing is injected into the token sequence.

Because there is no trainable query embedder, retrieval runs on the
retriever's no-grad stage-1 search (pool width = ``_N_NEIGHBORS``, pool
purity => exactly the N nearest eligible rows); the CLaRa straight-through
machinery is unnecessary and unused.

Task: threshold ``citation_normalized_percentile`` at ``_THETA`` (0.90)
from the paper's title/abstract tokens plus delta-older corpus neighbours.

Corpus filters: identical to E2's (vector store = all Chemistry papers with
``cited_by_count >= 1``, time-bounded to the val window's end; examples =
the same ``>= 1`` filter, ``return_date=True`` so the delta filter works).

Recency filter: the vector store loads ``publication_date`` for every db
row (``delta_years=_DELTA_YEARS``), and each example's batch date
(``return_date=True``) restricts search to rows published at least
``_DELTA_YEARS`` years before the example, so no paper retrieves
neighbours from its own future (or itself).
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
from models.retrieval_forecast_f2 import (
    RetrievalForecastF2,
    RetrievalModelConfigF2,
)
from training.checkpointing import MlflowCheckpointProcessor
from training.losses import BinaryCrossEntropyLoss
from training.optimizers.specs import AdamWSpec
from training.schedulers import WarmupCosineSpec
from training.strategies import ClassificationStrategy, StrategyConfig
from training.tracking import BinaryClassificationTracker

experiment_name: str = "RetrievalForecast-cited-gr-1-theta-5-f2"

_SOURCE_NAME = "chemistty-lowercase-2-embedded-2"
_X_COLS = ["title_tokens", "abstract_tokens"]
_Y_COL = ["citation_normalized_percentile"]
_MAX_LEN = 256
_PAD_TOKEN_ID = 0  # Must match the tokenizer used during preprocessing.
_BATCH_SIZE_TRAIN = 32
_BATCH_SIZE_VAL = 64
_ACC_STEPS = 1024 // _BATCH_SIZE_TRAIN
_NUM_WORKERS = 2
_EPOCHS = 8

# F2 forecaster depth: F2 keeps the retrieval family's forecaster shape
# (token trunk + interleaved cross-attention), so it uses E2's depth (8),
# not F's parameter-matched 32 -- the F2-vs-E2 comparison shares the
# forecaster; the F2-vs-F comparison shares the no-latent query design.
_N_LAYERS = 8

# Own-embedding/retrieval mode: the example's own embedding is the query;
# the N nearest delta-older rows form the retrieved sequence.
_OWN_EMBEDDING = "neighbors"
_N_NEIGHBORS = 8  # N: retrieved neighbours per paper
_N_CANDIDATES = 2_000  # stage-1 pool cap (F2 searches with N directly)
_DELTA_YEARS = 1.0  # retrieved rows must be >= this many years older
_DB_MAX_ROWS = 2_000_000  # cap on corpus vectors loaded (same as E2's)

# Forecaster cross-attention schedule (same semantics as B/E2).
_FORECASTER_CROSS_EVERY = 2
_FORECASTER_CROSS_AFTER = 0
_FORECASTER_CROSS_UNTIL = None  # None -> up to n_layers

_EMBEDDING_COL = "abstract_embedding"  # precomputed parquet embedding column
_EMBEDDING_DIM = 768  # output dim of the registered preprocess embedders

# Corpus time bounds (independent of the example datasets' windows). The
# store defaults to no bound; pinning t_end to the val window's end keeps
# future papers out of the corpus even for ladder-relaxed examples.
_STORE_T_START = date(1920, 1, 1)
_STORE_T_END = date(2010, 1, 1)

# Corpus scope vs example scope: two deliberately separate filter
# expressions so the corpus can stay wider than the training rows (AD4).
_EXAMPLES_FILTER_EXPR = (
    (pl.col('cited_by_count') >= 1) & (pl.col('field_name') == 'Chemistry')
)
_CORPUS_FILTER_EXPR = (
    (pl.col('cited_by_count') >= 1) & (pl.col('field_name') == 'Chemistry')
)
_THETA = 0.90


def build(
    runtime: RunContext,
    env: Env,
) -> Experiment[TokenBatch]:
    """Build the self-embedding neighbours ("F2") experiment."""
    device = runtime.device
    dtype = runtime.dtype
    subsample = runtime.subsample

    source = build_default_source_backend(env).get_source(_SOURCE_NAME)

    examples_filter_expr = _EXAMPLES_FILTER_EXPR
    corpus_filter_expr = _CORPUS_FILTER_EXPR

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
        # The per-example date drives the delta filter in "neighbors" mode.
        "return_date": True,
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
    # beyond the examples' own; no time bounds or recency filter -- the
    # own embedding is the QUERY, not the retrieval corpus.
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

    # Vector database: precomputed embeddings of the corpus (same scope as
    # E2's), with publication dates for the delta filter.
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

    model_config = RetrievalModelConfigF2(
        n_heads=4,
        n_layers=_N_LAYERS,
        vocab_size=201_088,
        embed_dim=_EMBEDDING_DIM,  # must match the precomputed embedding dim
        hidden_dim=2048,
        n_out=1,
        dropout=0.1,
        max_len=_MAX_LEN,
        own_embedding=_OWN_EMBEDDING,
        n_neighbors=_N_NEIGHBORS,
        n_candidates=_N_CANDIDATES,
        delta_years=_DELTA_YEARS,
        forecaster_cross_every=_FORECASTER_CROSS_EVERY,
        forecaster_cross_after=_FORECASTER_CROSS_AFTER,
        forecaster_cross_until=_FORECASTER_CROSS_UNTIL,
    )
    model = RetrievalForecastF2(
        config=model_config,
        own_ids=own_store.ids,
        own_embeddings=own_store.db,
        db=store.db,
        store_search=store.search,
        store_dates=store.dates,
        device=device,
        dtype=dtype,
    )
    print_param_counts(
        model, embedder_attr="token_embed", label="RetrievalForecastF2"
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
        eval_interval=1,
        checkpoint_interval=2,
    )
