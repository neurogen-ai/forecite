"""Retrieval-forecast experiment.

Task: predict whether a paper ends up with more than 5 citations, using the
paper's own title/abstract tokens plus neighbours retrieved from a vector
database of abstract embeddings.

Corpus filters:

- Vector database: all papers with ``cited_by_count >= 1`` (a paper with at
  least one citation has proven impact worth retrieving).
- Training/eval rows: the same ``>= 1`` filter; the binary target is the
  ``> 5 citations`` threshold (``theta=5.0``), so the model separates
  moderate from high-impact papers rather than cited from uncited.

Pipeline: ``AbstractQueryEmbedder`` produces ``N`` query embeddings per
paper; each query first retrieves a pool of ``n_candidates`` rows from the
database (FAISS when installed, chunked matmul otherwise) under ``no_grad``,
then a differentiable top-``top_k`` selection runs over that pool with the
straight-through estimator from CLaRa (He et al., 2026, Algorithm 1): the
forward pass consumes exactly the hard top-k picks, the backward pass uses
the softmax gradient over the masked pool, so gradients reach the embedder
through the selection rather than a soft weighting. The ``N * top_k``
selected vectors cross-attend with the target token sequence inside
``RetrievalForecast``.

Recency filter: the vector store loads ``publication_date`` for every db row
(``delta_years=1.0``), and each example's batch date (``return_date=True``)
restricts search to rows published at least one year before the example, so
no paper retrieves neighbours from its own future (or itself).

Shared plumbing (source resolution, dataset kwargs, train/val configs, the
vector store, strategy wiring, both DataLoaders, checkpointing) lives in
``config.family_build``; this module keeps only its constants and its model
wiring. It does not declare a ``seed`` and is unseeded.
"""

from __future__ import annotations

from datetime import date

import polars as pl
import torch

from config.env import Env
from config.experiment import Experiment
from config.family_build import FamilySpec, assemble_experiment, prepare_parts
from config.runtime import RunContext
from training.losses import BinaryCrossEntropyLoss
from training.tracking import BinaryClassificationTracker
from data.datasets.types import TokenBatch
from models.retrieval_forecast import (
    AbstractQueryEmbedder,
    RetrievalForecast,
    RetrievalModelConfig,
)
from training.optimizers.specs import AdamWSpec
from training.schedulers import WarmupCosineSpec

experiment_name: str = "RetrievalForecast-cited-gr-1-theta-5"

seed: int | None = None

_SOURCE_NAME = "all-lowercase-2-embedded"
_X_COLS = ["title_tokens", "abstract_tokens"]
_Y_COL = ["citation_normalized_percentile"]
_MAX_LEN = 256
_PAD_TOKEN_ID = 0  # Must match the tokenizer used during preprocessing.
_BATCH_SIZE_TRAIN = 16
_BATCH_SIZE_VAL = 8
_NUM_WORKERS = 2
_EPOCHS = 10

# Retrieval hyperparameters.
_N_QUERIES = 64  # N: query embeddings per paper
_TOP_K = 2  # vectors selected per query -> retrieved sequence length 32
_N_CANDIDATES = 10_000  # stage-1 pool size for the CLaRa ST top-k (paper: 20)
_DB_MAX_ROWS = 250_000  # cap on corpus vectors loaded into the database
_EMBEDDING_COL = "abstract_embedding"  # precomputed parquet embedding column
_EMBEDDING_DIM = 768  # output dim of the registered preprocess embedders
_DELTA_YEARS = 1.0  # retrieved rows must be >= this many years older

# Corpus time bounds (independent of the example datasets' windows). The
# store defaults to no bound; pinning t_end to the val window's end keeps
# future papers out of the corpus even for ladder-relaxed examples.
_STORE_T_START = date(1950, 1, 1)
_STORE_T_END = date(2018, 1, 1)

# Corpus scope vs example scope: two deliberately separate filter
# expressions so the corpus can stay wider than the training rows (AD4:
# widening is a config change here, not a CLI surface).
# - Examples: Medicine papers with >= 1 citation.
# - Corpus: all papers with >= 1 citation, no field restriction.
_EXAMPLES_FILTER_EXPR = (
    (pl.col('cited_by_count') >= 1) & (pl.col('field_name') == 'Medicine')
)
_CORPUS_FILTER_EXPR = (pl.col('cited_by_count') >= 1)

# Binary target: cited_by_count > 5, over papers with >= 1 citation.
_THETA = 0.75


def build(
    runtime: RunContext,
    env: Env,
) -> Experiment[TokenBatch]:
    """Build the retrieval-forecast experiment."""
    device = runtime.device
    dtype = runtime.dtype

    spec = FamilySpec(
        experiment_name=experiment_name,
        seed=seed,
        source_name=_SOURCE_NAME,
        x_cols=_X_COLS,
        y_col=_Y_COL,
        meta_cols=['field_name', 'cited_by_count'],
        examples_filter=_EXAMPLES_FILTER_EXPR,
        corpus_filter=_CORPUS_FILTER_EXPR,
        weights=torch.tensor([0.816, 1.291]),
        theta=_THETA,
        max_len=_MAX_LEN,
        pad_token_id=_PAD_TOKEN_ID,
        train_window=(date(1950, 1, 1), date(2015, 1, 1)),
        val_window=(date(2015, 1, 1), date(2018, 1, 1)),
        store_t_start=_STORE_T_START,
        store_t_end=_STORE_T_END,
        embedding_col=_EMBEDDING_COL,
        db_max_rows=_DB_MAX_ROWS,
        delta_years=_DELTA_YEARS,
        batch_size_train=_BATCH_SIZE_TRAIN,
        batch_size_val=_BATCH_SIZE_VAL,
        num_workers=_NUM_WORKERS,
        persistent_workers=False,
        accumulation_steps=1,
        optimizer_spec=AdamWSpec(lr=1e-5, weight_decay=1e-3),
        scheduler_spec=WarmupCosineSpec(
            milestones=(2,),
            warmup_start_factor=1e-5,
            eta_min=1e-6,
            epochs=_EPOCHS,
        ),
        epochs=_EPOCHS,
        eval_interval=1,
        checkpoint_interval=2,
    )

    parts = prepare_parts(spec, runtime, env)

    model_config = RetrievalModelConfig(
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
        max_len=_MAX_LEN,
    )
    embedder = AbstractQueryEmbedder(
        vocab_size=model_config.vocab_size,
        embed_dim=model_config.embed_dim,
        n_queries=model_config.n_queries,
        n_heads=model_config.n_heads,
        dropout=model_config.dropout,
        device=device,
        dtype=dtype,
    )
    model = RetrievalForecast(
        config=model_config,
        embedder=embedder,
        db=parts.store.db,
        store_search=parts.store.search,
        device=device,
        dtype=dtype,
        store_dates=parts.store.dates,
        delta_years=parts.store.config.delta_years,
    )

    loss_fn = BinaryCrossEntropyLoss(config=None)
    tracker = BinaryClassificationTracker(device=device, dtype=dtype)

    return assemble_experiment(
        spec, parts, model, loss_fn, tracker, runtime, env
    )
