"""Retrieval-forecast experiment, scorer-pool search ("E2") variant.

Same task, data, retrieval pipeline and CLaRa straight-through selection as
``retrieval_forecast_e.py``; the only differences are the query embedder's
reduction mechanism and the forecaster's input (v2.12 "E2",
``retrieval_forecast_e2``):

- REDUCTION: E reduces each search pass's encoded sequence to
  ``_N_SEARCH_VECTORS`` queries via learned latents cross-attending
  position-free; E2 uses the forecaster's head/head_scorer mechanism
  instead -- a partial-RoPE self-attention trunk, a
  ``Linear(embed_dim -> X)`` scoring head, a masked softmax over the
  sequence axis per score index (convex weights over each example's real
  slots), and a convex weighted sum of the encoded sequence slots. The
  search vectors are therefore content-derived mixtures of the sequence
  rather than fixed learned query directions.
- CARRY-FORWARD: E's forecaster consumes the plain token embeddings;
  E2's forecaster consumes the FULL TRANSFORMED token region (the
  carried-forward encoded state after the last search pass), still
  cross-attending into the last pass's retrieved picks exactly as E.

Otherwise the multi-step replacing process is E's: ``n_pre_ffn_layers``
FFN-only blocks refine the token embeddings before the first search pass;
each pass encodes the current sequence (the padded token region plus the
retrieved vectors of the PREVIOUS pass) with ``_N_SEARCH_LAYERS``
transformer blocks and reduces it to ``_N_SEARCH_VECTORS`` query
embeddings per paper; each query then retrieves a pool of ``n_candidates``
rows from the database (FAISS when installed, chunked matmul otherwise)
under ``no_grad``, then a differentiable top-``top_k`` selection loop runs
masked-argmax rounds over that pool (the CLaRa hard picks). Between passes
the selected vectors RESET the retrieved segment (the latest picks replace
earlier ones -- unrotated, never displacing token RoPE positions); the
last pass's selection forms the retrieved sequence, which cross-attends
with the transformed token sequence inside ``RetrievalForecastE2``.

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

Recency filter: the vector store loads ``publication_date`` for every db row
(``delta_years=1.0``), and each example's batch date (``return_date=True``)
restricts search to rows published at least one year before the example, so
no paper retrieves neighbours from its own future (or itself).

Variant 1 (search-step expansion semantics): this experiment implements
the REPLACING expansion -- the retrieved vectors of each finished search
step RESET the retrieved segment of the working sequence (step ``s``'s
picks replace whatever earlier steps inserted), while the token region
carries its TRANSFORMED state forward (into the next step and, after the
last step, into the forecaster). The sequence length is constant at
``_MAX_LEN + _N_SEARCH_VECTORS * _TOP_K`` from the first retrieval onward.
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
from models.retrieval_forecast_e2 import (
    RetrievalForecastE2,
    RetrievalModelConfigE2,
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
_BATCH_SIZE_TRAIN = 32
_BATCH_SIZE_VAL = 64
_ACC_STEPS = 1024 // _BATCH_SIZE_TRAIN
_NUM_WORKERS = 2
_EPOCHS = 8

# Retrieval hyperparameters.
_N_QUERIES = 64  # N: query embeddings per paper
_TOP_K = 2  # vectors selected per query -> retrieved sequence length 32

# Multi-step search ("E2", replacing) parameters. Every pass shares the same
# layer
# count and query count ("...for now"); _N_SEARCH_VECTORS must equal
# _N_QUERIES (config validator).
_N_PRE_FFN_LAYERS = 2  # FFN-only blocks before the first search pass
_N_SEARCH_STEPS = 2  # 1 = first pass only; 2 = one retrieval-segment reset
_N_SEARCH_LAYERS = 2  # transformer layers per search pass
_N_SEARCH_VECTORS = _N_QUERIES  # vectors each pass reduces the sequence to

# Forecaster cross-attention schedule (same semantics as B/C; layer i of
# the forecaster stack crosses iff after <= i < until and
# (i - after) % every == 0; None until means the whole stack).
_FORECASTER_CROSS_EVERY = 2
_FORECASTER_CROSS_AFTER = 0
_FORECASTER_CROSS_UNTIL = None  # None -> up to n_layers

_N_CANDIDATES = 2_000  # stage-1 pool size for the CLaRa ST top-k (paper: 20)
_DB_MAX_ROWS = 2_000_000  # cap on corpus vectors loaded into the database
_EMBEDDING_COL = "abstract_embedding"  # precomputed parquet embedding column
_EMBEDDING_DIM = 768  # output dim of the registered preprocess embedders
_DELTA_YEARS = 1.0  # retrieved rows must be >= this many years older

# Corpus time bounds (independent of the example datasets' windows). The
# store defaults to no bound; pinning t_end to the val window's end keeps
# future papers out of the corpus even for ladder-relaxed examples.
_STORE_T_START = date(1920, 1, 1)
_STORE_T_END = date(2010, 1, 1)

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

    # E2 builds its own embedder from this single config source (no
    # separate embedder construction, no wiring guards).
    model_config = RetrievalModelConfigE2(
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
        forecaster_cross_every=_FORECASTER_CROSS_EVERY,
        forecaster_cross_after=_FORECASTER_CROSS_AFTER,
        forecaster_cross_until=_FORECASTER_CROSS_UNTIL,
        n_pre_ffn_layers=_N_PRE_FFN_LAYERS,
        n_search_steps=_N_SEARCH_STEPS,
        n_search_layers=_N_SEARCH_LAYERS,
        n_search_vectors=_N_SEARCH_VECTORS,
    )
    model = RetrievalForecastE2(
        config=model_config,
        db=store.db,
        store_search=store.search,
        device=device,
        dtype=dtype,
        store_dates=store.dates,
        delta_years=store.config.delta_years,
    )
    print_param_counts(
        model, embedder_attr="token_embed", label="RetrievalForecastE2"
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
