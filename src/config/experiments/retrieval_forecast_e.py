"""Retrieval-forecast experiment, multi-step search, replacing ("E") variant.

Same task, data, retrieval pipeline and CLaRa straight-through selection as
``retrieval_forecast_b.py``; the only differences are the query embedder
(v2.10 "D"/"E"): D runs a multi-step search process whose retrieved-vectors
segment ACCUMULATES across passes; E is the same multi-step process with a
REPLACING expansion (this file):

- ``n_pre_ffn_layers`` FFN-only blocks refine the token embeddings before
  the first search pass (part of the query embedder; the forecaster's input
  stays the plain token embeddings, as in B).
- The embed+search process runs ``_N_SEARCH_STEPS`` passes. Each pass
  encodes the current sequence (the padded token region plus the retrieved
  vectors of the PREVIOUS pass) with ``_N_SEARCH_LAYERS`` transformer
  blocks and reduces it to ``_N_SEARCH_VECTORS`` queries via learned
  latents cross-attending position-free; the pass's queries then run one
  CLaRa search. Between passes the selected vectors RESET the retrieved
  segment of the sequence -- the latest picks REPLACE whatever earlier
  passes inserted (unrotated, never displacing token RoPE positions; see
  ``models.retrieval_forecast_e``). The LAST pass's selection forms the
  retrieved sequence the forecaster cross-attends into, exactly as in B.

Task: threshold ``citation_normalized_percentile`` at ``_THETA`` (0.90),
using the paper's own title/abstract tokens plus neighbours retrieved from
a vector database of abstract embeddings.

Corpus filters:

- Vector database: all papers with ``cited_by_count >= 1`` (a paper with at
  least one citation has proven impact worth retrieving).
- Training/eval rows: the same ``>= 1`` filter; the binary target is the
  ``citation_normalized_percentile > _THETA`` threshold, so the model
  separates moderate from high-impact papers rather than cited from
  uncited.

Pipeline: the multi-step embedder first applies ``_N_PRE_FFN_LAYERS`` FFN-only
blocks to the token embeddings, then runs ``_N_SEARCH_STEPS`` embed+search
passes -- each pass encodes the current sequence with ``_N_SEARCH_LAYERS``
transformer blocks and reduces it to ``_N_SEARCH_VECTORS`` query embeddings
per paper; each query then retrieves a pool of ``n_candidates`` rows from
the database (FAISS when installed, chunked matmul otherwise) under
``no_grad``, then a differentiable top-``top_k`` selection loop runs
masked-argmax rounds over that pool (the CLaRa hard picks). Between passes
the selected vectors RESET the retrieved segment (the latest picks replace
earlier ones -- unrotated, never displacing token RoPE positions); the
last pass's selection forms the retrieved sequence, which cross-attends
with the target token sequence inside ``RetrievalForecastE``.

Recency filter: the vector store loads ``publication_date`` for every db row
(``delta_years=1.0``), and each example's batch date (``return_date=True``)
restricts search to rows published at least one year before the example, so
no paper retrieves neighbours from its own future (or itself).

Variant 1 (search-step expansion semantics): this experiment implements
the REPLACING expansion -- the retrieved vectors of each finished search
step RESET the retrieved segment of the working sequence (step ``s``'s
picks replace whatever earlier steps inserted), while the token region
stays fixed in its transformed state (the pre-FFN output) at the start of
each step. The sequence length is constant at ``_MAX_LEN +
_N_SEARCH_VECTORS * _TOP_K`` from the first retrieval onward; the
otherwise-identical ACCUMULATING variant is D (``retrieval_forecast_d.py``).
"""

from __future__ import annotations

from contextlib import nullcontext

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
from models.retrieval_forecast_e import MultiStepQueryEmbedder, RetrievalForecastE
from training.checkpointing import MlflowCheckpointProcessor
from training.losses import BinaryCrossEntropyLoss
from training.strategies import ClassificationStrategy, StrategyConfig
from training.tracking import BinaryClassificationTracker

from config.experiment_configs.retrieval_forecast_e import (
    MODEL_CONFIG as _model_config,
    OPTIMIZER_SPEC as _optimizer_spec,
    SCHEDULER_SPEC as _scheduler_spec,
    _ACC_STEPS,
    _BATCH_SIZE_TRAIN,
    _BATCH_SIZE_VAL,
    _CHECKPOINT_INTERVAL,
    _CORPUS_FILTER_EXPR,
    _DB_MAX_ROWS,
    _DELTA_YEARS,
    _EMBEDDING_COL,
    _EMBEDDING_DIM,
    _EPOCHS,
    _EVAL_INTERVAL,
    _EXAMPLES_FILTER_EXPR,
    _FORECASTER_CROSS_AFTER,
    _FORECASTER_CROSS_EVERY,
    _FORECASTER_CROSS_UNTIL,
    _MAX_LEN,
    _NUM_WORKERS,
    _N_CANDIDATES,
    _N_PRE_FFN_LAYERS,
    _N_QUERIES,
    _N_SEARCH_LAYERS,
    _N_SEARCH_STEPS,
    _N_SEARCH_VECTORS,
    _PAD_TOKEN_ID,
    _SOURCE_NAME,
    _STORE_T_END,
    _STORE_T_START,
    _THETA,
    _TOP_K,
    _TRAIN_T_END,
    _TRAIN_T_START,
    _VAL_T_END,
    _VAL_T_START,
    _WEIGHTS,
    _X_COLS,
    _Y_COL,
)


experiment_name: str = "RetrievalForecast-cited-gr-1-theta-5"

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
    "_CORPUS_FILTER_EXPR",
    "_DB_MAX_ROWS",
    "_DELTA_YEARS",
    "_EMBEDDING_COL",
    "_EMBEDDING_DIM",
    "_EPOCHS",
    "_EVAL_INTERVAL",
    "_EXAMPLES_FILTER_EXPR",
    "_FORECASTER_CROSS_AFTER",
    "_FORECASTER_CROSS_EVERY",
    "_FORECASTER_CROSS_UNTIL",
    "_MAX_LEN",
    "_NUM_WORKERS",
    "_N_CANDIDATES",
    "_N_PRE_FFN_LAYERS",
    "_N_QUERIES",
    "_N_SEARCH_LAYERS",
    "_N_SEARCH_STEPS",
    "_N_SEARCH_VECTORS",
    "_PAD_TOKEN_ID",
    "_SOURCE_NAME",
    "_STORE_T_END",
    "_STORE_T_START",
    "_THETA",
    "_TOP_K",
    "_TRAIN_T_END",
    "_TRAIN_T_START",
    "_VAL_T_END",
    "_VAL_T_START",
    "_WEIGHTS",
    "_X_COLS",
    "_Y_COL",
]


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
        "return_date": True,
        "theta": _THETA,
    }

    train_config = TextTokenDatasetConfig(
        **base_dataset_kwargs,
        name="train-retrieval",
        t_start=_TRAIN_T_START,
        t_end=_TRAIN_T_END,
        subsample=subsample,
    )
    val_config = TextTokenDatasetConfig(
        **base_dataset_kwargs,
        name="val-retrieval",
        t_start=_VAL_T_START,
        t_end=_VAL_T_END,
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

    embedder = MultiStepQueryEmbedder(
        vocab_size=model_config.vocab_size,
        embed_dim=model_config.embed_dim,
        n_queries=model_config.n_queries,
        n_heads=model_config.n_heads,
        hidden_dim=model_config.hidden_dim,
        dropout=model_config.dropout,
        n_pre_ffn_layers=model_config.n_pre_ffn_layers,
        n_search_steps=model_config.n_search_steps,
        n_search_layers=model_config.n_search_layers,
        n_search_vectors=model_config.n_search_vectors,
        max_len=model_config.max_len,
        device=device,
        dtype=dtype,
    )
    model = RetrievalForecastE(
        config=model_config,
        embedder=embedder,
        db=store.db,
        store_search=store.search,
        device=device,
        dtype=dtype,
        store_dates=store.dates,
        delta_years=store.config.delta_years,
    )
    print_param_counts(
        model, embedder_attr="token_embed", label="RetrievalForecastE"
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
        eval_interval=_EVAL_INTERVAL,
        checkpoint_interval=_CHECKPOINT_INTERVAL,
    )
