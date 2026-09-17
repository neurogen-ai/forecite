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
``config.family_build``; this module keeps only its identity and its model
wiring. Every constant and config object comes from the per-experiment
config file ``config/experiment_configs/retrieval_forecast.py``. It does not
declare a ``seed`` beyond the config file's (imported here) and is unseeded.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from config.env import Env
from config.experiment import Experiment
from config.experiment_configs.retrieval_forecast import (
    FAMILY_SPEC as _family_spec,
    MODEL_CONFIG as _model_config,
    _BATCH_SIZE_TRAIN,
    _BATCH_SIZE_VAL,
    _CORPUS_FILTER_EXPR,
    _DB_MAX_ROWS,
    _DELTA_YEARS,
    _EMBEDDING_COL,
    _EMBEDDING_DIM,
    _EPOCHS,
    _EXAMPLES_FILTER_EXPR,
    _MAX_LEN,
    _N_CANDIDATES,
    _N_QUERIES,
    _NUM_WORKERS,
    _PAD_TOKEN_ID,
    _SOURCE_NAME,
    _STORE_T_END,
    _STORE_T_START,
    _THETA,
    _TOP_K,
    _X_COLS,
    _Y_COL,
)
from config.family_build import assemble_experiment, prepare_parts
from config.runtime import RunContext
from data.datasets.types import TokenBatch
from models.retrieval_forecast import AbstractQueryEmbedder, RetrievalForecast
from training.losses import BinaryCrossEntropyLoss
from training.tracking import BinaryClassificationTracker

experiment_name: str = "RetrievalForecast-cited-gr-1-theta-5"

seed: int | None = None

spec = replace(_family_spec, experiment_name=experiment_name, seed=seed)

model_config = _model_config

# Re-exports: the constants live in the config file; binding them here keeps
# the module namespace identical for the param-log UPPERCASE harvest, the
# freeze probe, and the eval store-bounds reader.
__all__ = [
    "_BATCH_SIZE_TRAIN",
    "_BATCH_SIZE_VAL",
    "_CORPUS_FILTER_EXPR",
    "_DB_MAX_ROWS",
    "_DELTA_YEARS",
    "_EMBEDDING_COL",
    "_EMBEDDING_DIM",
    "_EPOCHS",
    "_EXAMPLES_FILTER_EXPR",
    "_MAX_LEN",
    "_N_CANDIDATES",
    "_N_QUERIES",
    "_NUM_WORKERS",
    "_PAD_TOKEN_ID",
    "_SOURCE_NAME",
    "_STORE_T_END",
    "_STORE_T_START",
    "_THETA",
    "_TOP_K",
    "_X_COLS",
    "_Y_COL",
    "experiment_name",
    "seed",
]


def build(
    runtime: RunContext,
    env: Env,
) -> Experiment[TokenBatch]:
    """Build the retrieval-forecast experiment."""
    device = runtime.device
    dtype = runtime.dtype

    parts = prepare_parts(spec, runtime, env)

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
