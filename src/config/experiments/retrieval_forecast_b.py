"""Retrieval-forecast experiment, deep ("B") variant.

Same task, data, retrieval pipeline and CLaRa straight-through selection as
``retrieval_forecast.py``; the only differences are the two interleaving
schedules (v2.5):

- The embedder is a ``DeepQueryEmbedder``: after the single cross-read, N
  latent queries pass through ``_EMBEDDER_N_LAYERS`` position-free latent
  self-attention blocks, each re-crossing to the token sequence per the
  embedder schedule. Self-attention among latents lets the N queries
  specialise instead of each independently compressing the same tokens.
- The forecaster's stacked blocks are DETR/Q-Former-style (self-attention
  + FFN, then cross-attention into the retrieved sequence + FFN) at the
  block indices picked by the forecaster schedule. The entry
  cross-attention is unchanged (shared with "A").

Task: predict whether a paper ends up with more than 5 citations, using the
paper's own title/abstract tokens plus neighbours retrieved from a vector
database of abstract embeddings.

Corpus filters:

- Vector database: all papers with ``cited_by_count >= 1`` (a paper with at
  least one citation has proven impact worth retrieving).
- Training/eval rows: the same ``>= 1`` filter; the binary target is the
  ``> 5 citations`` threshold (``theta=5.0``), so the model separates
  moderate from high-impact papers rather than cited from uncited.

Pipeline: ``DeepQueryEmbedder`` produces ``N`` query embeddings per paper
(a cross-read followed by scheduled latent self-attention blocks); each
query first retrieves a pool of ``n_candidates`` rows from the
database (FAISS when installed, chunked matmul otherwise) under ``no_grad``,
then a differentiable top-``top_k`` selection runs over that pool with the
straight-through estimator from CLaRa (He et al., 2026, Algorithm 1): the
forward pass consumes exactly the hard top-k picks, the backward pass uses
the softmax gradient over the masked pool, so gradients reach the embedder
through the selection rather than a soft weighting. The ``N * top_k``
selected vectors cross-attend with the target token sequence inside
``RetrievalForecastB``.

Recency filter: the vector store loads ``publication_date`` for every db row
(``delta_years=1.0``), and each example's batch date (``return_date=True``)
restricts search to rows published at least one year before the example, so
no paper retrieves neighbours from its own future (or itself).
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
    DeepQueryEmbedder,
    RetrievalForecastB,
    RetrievalModelConfigB,
)
from training.checkpointing import MlflowCheckpointProcessor
from training.losses import BinaryCrossEntropyLoss
from training.optimizers.specs import AdamWSpec
from training.schedulers import WarmupCosineSpec
from training.strategies import ClassificationStrategy, StrategyConfig
from training.tracking import BinaryClassificationTracker

experiment_name: str = "RetrievalForecastB-cited-gr-1-theta-5"

_SOURCE_NAME = "chemistry-lowercase-2-preprocessed"
_X_COLS = ["title_tokens", "abstract_tokens"]
_Y_COL = ["citation_normalized_percentile"]
_MAX_LEN = 256
_PAD_TOKEN_ID = 0  # Must match the tokenizer used during preprocessing.
_BATCH_SIZE_TRAIN = 32
_BATCH_SIZE_VAL = 64
_ACC_STEPS = 1024 // _BATCH_SIZE_TRAIN
_NUM_WORKERS = 2
_EPOCHS = 8

# Retrieval hyperparameters.
_N_QUERIES = 64  # N: query embeddings per paper
_TOP_K = 2  # vectors selected per query -> retrieved sequence length 32

# Deep ("B") interleaving schedules (v2.5). Layer i of a sub-model's block
# stack carries a cross-attention sub-layer iff after <= i < until and
# (i - after) % every == 0 (after inclusionary, until exclusionary, matching
# Python range; None until means the whole stack). The embedder schedule
# governs latent self-attention blocks AFTER the single cross-read; the
# forecaster schedule governs cross-attention inside the stacked predictor
# blocks (the entry cross-attention is always present, as in "A").
_EMBEDDER_N_LAYERS = 2  # latent self-attention blocks in the deep embedder
_EMBEDDER_CROSS_EVERY = 1
_EMBEDDER_CROSS_AFTER = 0
_EMBEDDER_CROSS_UNTIL = None  # None -> every embedder block re-crosses
_FORECASTER_CROSS_EVERY = 2
_FORECASTER_CROSS_AFTER = 0
_FORECASTER_CROSS_UNTIL = None  # None -> up to n_layers
_N_CANDIDATES = 2_000  # stage-1 pool size for the CLaRa ST top-k (paper: 20)
_DB_MAX_ROWS = 2_000_000  # cap on corpus vectors loaded into the database
_EMBEDDING_COL = "title_abstract_embedding"  # precomputed parquet embedding column
_EMBEDDING_DIM = 768  # output dim of the registered preprocess embedders
_DELTA_YEARS = 1.0  # retrieved rows must be >= this many years older

# Corpus time bounds (independent of the example datasets' windows). The
# store defaults to no bound; pinning t_end to the val window's end keeps
# future papers out of the corpus even for ladder-relaxed examples.
_STORE_T_START = date(1970, 1, 1)
_STORE_T_END = date(2020, 1, 1)

# Corpus scope vs example scope: two deliberately separate filter
# expressions so the corpus can stay wider than the training rows (AD4:
# widening is a config change here, not a CLI surface).
# - Examples: Medicine papers with >= 1 citation.
# - Corpus: all papers with >= 1 citation, no field restriction.
_EXAMPLES_FILTER_EXPR = (
    (pl.col('cited_by_count') >= 1) & (pl.col('field_name') == 'Chemistry')
)
_CORPUS_FILTER_EXPR = (
    (pl.col('cited_by_count') >= 1) & (pl.col('field_name') == 'Chemistry') \
#     &(
#        pl.col('field_name').is_in([
#            'Medicine',
#            'Chemistry',
#            'Chemical Engineering',
#        ])\
#        |(pl.col('domain_name') == 'Health Sciences')
#    )
)
_THETA = 0.90


def build(
    runtime: RunContext,
    env: Env,
) -> Experiment[TokenBatch]:
    """Build the retrieval-forecast experiment."""
    device = runtime.device
    dtype = runtime.dtype
    subsample = runtime.subsample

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
        "weights": torch.tensor([0.6104084383424236, 2.7643196820214353]),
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
        name="train-retrieval",
        t_start=date(1990, 1, 1),
        t_end=date(2005, 1, 1),
        subsample=subsample,
    )
    val_config = TextTokenDatasetConfig(
        **base_dataset_kwargs,
        name="val-retrieval",
        t_start=date(2015, 1, 1),
        t_end=date(2020, 1, 1),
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

    model_config = RetrievalModelConfigB(
        n_heads=4,
        n_layers=8,
        vocab_size=201_088,
        embed_dim=_EMBEDDING_DIM,  # must match the precomputed embedding dim
        hidden_dim=2048,
        n_out=1,
        dropout=0.1,
        n_queries=_N_QUERIES,
        top_k=_TOP_K,
        n_candidates=_N_CANDIDATES,
        candidate_strategy="mixed",
        max_len=_MAX_LEN,
        embedder_n_layers=_EMBEDDER_N_LAYERS,
        embedder_cross_every=_EMBEDDER_CROSS_EVERY,
        embedder_cross_after=_EMBEDDER_CROSS_AFTER,
        embedder_cross_until=_EMBEDDER_CROSS_UNTIL,
        forecaster_cross_every=_FORECASTER_CROSS_EVERY,
        forecaster_cross_after=_FORECASTER_CROSS_AFTER,
        forecaster_cross_until=_FORECASTER_CROSS_UNTIL,
    )
    embedder = DeepQueryEmbedder(
        vocab_size=model_config.vocab_size,
        embed_dim=model_config.embed_dim,
        n_queries=model_config.n_queries,
        n_heads=model_config.n_heads,
        hidden_dim=model_config.hidden_dim,
        dropout=model_config.dropout,
        schedule=model_config.embedder_schedule,
        device=device,
        dtype=dtype,
    )
    model = RetrievalForecastB(
        config=model_config,
        embedder=embedder,
        db=store.db,
        store_search=store.search,
        device=device,
        dtype=dtype,
        store_dates=store.dates,
        delta_years=store.config.delta_years,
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
        checkpoint_interval=20,
    )
