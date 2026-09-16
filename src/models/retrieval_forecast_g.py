"""Retrieval-forecast model, own-embedding single-pass ("G") variant.

The "access without learned queries" control for the multi-step-search
family (B/D/E): retrieval happens EXACTLY ONCE per example, and the query
is the example's OWN precomputed abstract embedding -- no learned query
embedder, no search-step blocks, no straight-through selection loop.

Pipeline per batch:

1. Each example's own abstract embedding (the same precomputed vector the
   retrieval variants can search for, gathered by ``TokenBatch.id`` from an
   id-aligned lookup table) is L2-normalised and used directly as the
   SINGLE query embedding ``q`` (shape ``(B, 1, D)``).
2. The ``top_k`` (= N) closest eligible database rows are retrieved in one
   no-grad masked exact top-k (the retriever's stage-1 search, including
   the ``delta_years`` recency filter and its relaxation ladder, and the
   configured ``candidate_strategy``). The picked vectors are gathered RAW
   from the database buffer. There is NO CLaRa straight-through loop: the
   query is data, so the selection carries no gradient by construction and
   the forward pass is exactly the deterministic nearest neighbours (the
   stage-1 pool IS the retrieval -- ``n_candidates`` is unused here, the
   pool width equals ``top_k``).
3. The N picked vectors form the retrieved sequence and are consumed by
   the forecaster in exactly E's style: B/E's
   :class:`InterleavedTransformerBlock` stack with the configurable
   ``forecaster_cross_*`` schedule, cross-attending from the token sequence
   into the unrotated retrieved slots, then the shared attention-pooling
   head.

Benchmark role: G keeps query-conditioned ACCESS to the corpus (which
neighbours the forecaster sees is a function of the paper's own embedding)
while removing everything E's search machinery learns -- the query
embedder/search blocks, the pre-FFN prefix, iterative refinement, and
CLaRa hard selection. E vs G therefore isolates the value of the LEARNED
search process (query construction + selection + refinement) given the
same kind of access; G vs the no-retrieval F isolates the value of plain
nearest-neighbour access alone.

Self-retrieval: the examples are a subset of the corpus, so an example's
own row is a database row. With a recency filter active
(``delta_years > 0`` and store dates provided) the example's own row is
excluded (its date is never older than the example's cutoff); with no
dates the nearest neighbour can be the example itself. The experiment
files always run G with the date filter, matching the retrieval variants.

Target: binary threshold on citation count; output is logits only, consumed
by ``BinaryCrossEntropyLoss`` / ``ClassificationStrategy``.
"""

import torch
import torch.nn as nn
from data.datasets.types import TokenBatch
from pydantic import model_validator
from torch import Tensor

from utils import component

from .protocols import Model
from .retrieval_forecast_b import (
    HeadScorer,
    InterleavedTransformerBlock,
    Output,
    RetrievalModelConfigB,
    RotaryEmbedding,
    StoreSearch,
    VectorRetriever,
    cross_layer_indices,
    pad_to_length,
)
from .retrieval_forecast_f import OwnEmbeddingLookup


class RetrievalModelConfigG(RetrievalModelConfigB):
    """Config for the own-embedding single-pass ("G") variant.

    Everything from :class:`RetrievalModelConfigB` applies, with two
    reinterpretations enforced by validation:

    - ``n_queries`` MUST be 1: the single query is the example's own
      embedding (no learned latents exist).
    - ``top_k`` IS the "N" of the variant: the number of closest database
      vectors retrieved per example and fed to the forecaster's
      cross-attention (retrieved sequence length = ``n_queries * top_k`` =
      ``top_k``).
    - ``n_candidates`` is unused (the stage-1 pool IS the retrieval; its
      width equals ``top_k``). The inherited ``>= top_k`` validation is
      still satisfied and the field is kept so experiment configs stay
      typeable against the shared base.
    """

    @model_validator(mode="after")
    def _check_single_query(self) -> "RetrievalModelConfigG":
        if self.n_queries != 1:
            raise ValueError(
                f"n_queries ({self.n_queries}) must be 1 for G: the only "
                "query is the example's own embedding"
            )
        return self


@component
class RetrievalForecastG(nn.Module, Model[RetrievalModelConfigG, TokenBatch, Output]):
    config = RetrievalModelConfigG

    def __init__(
        self,
        config: RetrievalModelConfigG,
        own_ids: Tensor,
        own_embeddings: Tensor,
        db: Tensor,
        store_search: StoreSearch | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        store_dates: Tensor | None = None,
        delta_years: float = 0.0,
    ):
        super().__init__()
        device = torch.device(device)
        self.config = config
        if own_embeddings.size(-1) != config.embed_dim:
            raise ValueError(
                f"Own-embedding dim {own_embeddings.size(-1)} != model "
                f"embed_dim {config.embed_dim}; the precomputed embedding "
                f"column and {type(self).__name__}.embed_dim must match"
            )
        if db.size(-1) != config.embed_dim:
            raise ValueError(
                f"Vector db dim {db.size(-1)} != model embed_dim "
                f"{config.embed_dim}; the precomputed embedding column and "
                f"{type(self).__name__}.embed_dim must match"
            )
        # The example's own embedding (unit-normed in the lookup) is the
        # query; the forecaster consumes plain token embeddings (no
        # embedder, no pre-FFN prefix -- exactly F's trunk).
        self.token_embed = nn.Embedding(
            config.vocab_size, config.embed_dim, device=device, dtype=dtype
        )
        self.own_embedding_lookup = OwnEmbeddingLookup(
            own_ids, own_embeddings, device, dtype
        )
        self.retriever = VectorRetriever(
            db, config.top_k, store_search, device,
            dates=store_dates, delta_years=delta_years, dtype=dtype,
            candidate_strategy=config.candidate_strategy,
        )

        # Shared position table across both padded forecaster sequences
        # (identical to B/E).
        rope_len = max(config.max_len, config.top_k)
        rope = RotaryEmbedding(
            config.embed_dim // config.n_heads, rope_len, config.rope_base, device
        )

        cross_at = set(cross_layer_indices(config.forecaster_schedule))
        self.layers = nn.ModuleList(
            [
                InterleavedTransformerBlock(
                    config.embed_dim,
                    config.hidden_dim,
                    config.n_heads,
                    config.dropout,
                    rope,
                    device,
                    dtype,
                    with_cross=i in cross_at,
                )
                for i in range(config.n_layers)
            ]
        )
        self.head_scorer = HeadScorer(
            config.embed_dim, config.n_heads, config.dropout, rope, device, dtype
        )
        self.head = nn.Linear(
            config.embed_dim, config.n_out, device=device, dtype=dtype
        )

    def forward(self, batch: TokenBatch) -> Output:
        cfg = self.config
        B = batch.x.size(0)

        # One query per example: the example's own (unit-norm) embedding.
        q = self.own_embedding_lookup(batch.id).unsqueeze(1)  # (B, 1, D)

        # Single-pass retrieval: the masked exact top-``top_k`` stage-1
        # search IS the retrieval (pool width = top_k; see the config
        # docstring). Raw db vectors, no ST loop, no gradient by
        # construction (the query is data).
        idx = self.retriever.search(
            q, cfg.top_k, batch.date, ids=batch.id
        )  # (B, 1, top_k), no grad
        retrieved = self.retriever.db[idx.reshape(B, -1)].to(
            self.token_embed.weight.dtype
        )  # (B, top_k, D)
        K = retrieved.size(1)
        retrieved_mask = torch.ones(
            B, K, dtype=torch.bool, device=retrieved.device
        )

        # Forecaster: exactly B/E's interleaved path.
        seq_len = max(cfg.max_len, K)
        token_emb, batch_mask = pad_to_length(
            self.token_embed(batch.x), batch.mask, seq_len
        )
        retrieved, retrieved_mask = pad_to_length(
            retrieved, retrieved_mask, seq_len
        )

        out = token_emb
        for layer in self.layers:
            out = layer(out, batch_mask, retrieved, retrieved_mask)

        # Attention pooling over real (unpadded) positions, as in B/E.
        mask = batch_mask.unsqueeze(-1)
        out = nn.functional.rms_norm(out, (out.size(-1),))
        raw_scores = self.head_scorer(out, batch_mask)
        masked_scores = raw_scores.masked_fill(mask == 0, float("-inf"))
        scores = torch.softmax(masked_scores, dim=1)
        logits = torch.sum(self.head(out) * scores, dim=1)
        return Output(logits=logits)


if __name__ == "__main__":
    torch.manual_seed(0)
    device, dtype = torch.device("cpu"), torch.float32
    M, D, K = 50, 16, 4
    cfg = RetrievalModelConfigG(
        n_heads=2, n_layers=2, vocab_size=100, embed_dim=D, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=1, top_k=K, n_candidates=10,
        max_len=10, candidate_strategy="nearest",
        forecaster_cross_every=2, forecaster_cross_after=0,
        forecaster_cross_until=None,
    )
    own_ids = torch.arange(M)
    own_emb = torch.randn(M, D)
    db = torch.randn(M, D)
    db_dates = torch.arange(M, dtype=torch.float32) * 100.0  # days since epoch
    model = RetrievalForecastG(
        cfg, own_ids=own_ids, own_embeddings=own_emb, db=db,
        device=device, dtype=dtype, store_dates=db_dates, delta_years=1.0,
    )

    B, T = 4, 7
    x = torch.randint(1, cfg.vocab_size, (B, T))
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[0, 5:] = False
    batch = TokenBatch(
        id=torch.arange(B), x=x, y=torch.rand(B, 1).round(),
        mask=mask, weight=None,
        date=torch.tensor([4000.0, 4500.0, 5000.0, 6000.0]),
    )
    out = model(batch)
    assert out.logits.shape == (B, 1), out.logits.shape
    out.logits.sum().backward()
    # Every live module gets gradients (the retrieval side is data, so the
    # lookup/retriever have none by design).
    grads = [p.grad is not None for p in model.parameters()]
    assert all(grads), grads

    # Delta filter respected: every picked row is old enough.
    idx = model.retriever.search(
        model.own_embedding_lookup(batch.id).unsqueeze(1),
        cfg.top_k, batch.date, ids=batch.id,
    ).reshape(B, -1)
    cutoffs = batch.date - 365.25
    assert (db_dates[idx] <= cutoffs[:, None]).all()

    # Unfiltered path: the picked vectors are EXACTLY the nearest db rows.
    model_nodates = RetrievalForecastG(
        cfg, own_ids=own_ids, own_embeddings=own_emb, db=db,
        device=device, dtype=dtype,
    )
    q = model_nodates.own_embedding_lookup(batch.id)
    expected = torch.topk(
        q @ nn.functional.normalize(db.float(), dim=-1).T, k=K, dim=-1
    ).indices  # (B, K)
    got_idx = model_nodates.retriever.search(
        q.unsqueeze(1), cfg.top_k, ids=batch.id
    ).reshape(B, -1)
    # Row sets match (order can differ on exact ties; none exist here).
    assert torch.equal(
        torch.sort(got_idx, dim=-1).values, torch.sort(expected, dim=-1).values
    ), "unfiltered retrieval is not exact nearest-neighbour"
    got_vecs = model_nodates.retriever.db[got_idx]
    exp_vecs = nn.functional.normalize(db.float(), dim=-1)[expected].to(got_vecs.dtype)
    match = torch.zeros(B, K, dtype=torch.bool)
    for j in range(K):
        match |= torch.allclose(
            got_vecs, exp_vecs.roll(shifts=j, dims=1), atol=1e-5
        )
    assert bool(match.all()), "retrieved vectors are not the nearest rows"

    print("ok G", out.logits.shape, "top_k:", cfg.top_k)
