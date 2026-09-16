"""Retrieval-forecast model, self-embedding neighbours ("F2") variant.

Variant of :mod:`models.retrieval_forecast_f` ("F", no-retrieval ablation)
that keeps F's plain token trunk and forecaster shape and changes exactly
one thing: a NEW own-embedding mode ``"neighbors"``. Where F's ``"append"``
mode gives the model query-free access to the paper's OWN dense vector as
one extra sequence slot, F2's ``"neighbors"`` mode uses that own embedding
as the query into the vector database and retrieves the ``n_neighbors`` (N)
NEAREST rows at least ``delta_years`` older than the example. The
forecaster then consumes the neighbours exactly the way the multi-step
family's forecaster consumes its retrieved picks (:mod:`models.
retrieval_forecast_e2`): ``n_layers`` :class:`InterleavedTransformerBlock`s
(plain self-attention + FFN, cross-attention into the retrieved sequence
wherever the ``forecaster_cross_every/after/until`` band selects a layer),
then the shared attention-pooling head. The token sequence and the
retrieved neighbour sequence are padded to a common length (E2's pattern).

Retrieval mechanics (and the NO-GRAD rationale): F2 has NO trainable query
embedder -- the query is the example's own precomputed abstract embedding
(the same id-aligned lookup table F's own-embedding modes use), and the
database rows are precomputed vectors. There is therefore no gradient path
through retrieval, so the CLaRa straight-through top-k machinery is
unnecessary: F2 calls the retriever's no-grad stage-1
:meth:`~models.retrieval_forecast_b.VectorRetriever.search` directly with
``n_candidates = n_neighbors``. Pool purity (the pool width shrinks to the
smallest per-row eligible count) plus the date-cutoff ladder (which
guarantees every example at least ``top_k`` eligible rows) mean the pool is
exactly the N nearest eligible rows -- nearest to the example's own
embedding, all at least ``delta_years`` older -- and the gathered rows are
returned with an all-True mask. The example's own row is excluded by the
delta filter at full strength, but BEWARE the retriever's relaxation
ladder: for examples with no candidate a full ``delta_years`` older (or
fewer than ``top_k`` eligible rows at all) the cutoff is relaxed/dropped,
which can make the example's own row eligible -- and cosine(self, self)
would rank it first. Unreachable while the store's ``t_end`` precedes the
example windows (as in the shipped experiment), but do not assume it away
for relaxed examples.

Modes:
- ``"neighbors"``: the neighbours are consumed via cross-attention only --
  NOTHING is injected into the token sequence (the token trunk sees the
  plain token embeddings, as in F's ``"none"`` mode).
- ``"none"`` / ``"append"`` / ``"add"``: exactly F's behaviour; the
  forecaster loop runs with an empty cross band and no retrieved sequence.

Module naming matches F exactly (``token_embed``, ``layers``,
``head_scorer``, ``head``, optional ``own_embedding_lookup``) so a state
dict trained on F loads into F2 in the non-retrieval modes (F2's
``layers`` are :class:`InterleavedTransformerBlock`s with ``with_cross``
False in an empty band -- state-compatible with F's plain blocks, which are
their base class).

Per-example date filtering requires the batch's dates (``return_date=True``
on the datasets): a ``"neighbors"`` forward raises a clear ``ValueError``
when ``batch.date`` is None.

Target: binary threshold on citation count; output is logits only, consumed
by ``BinaryCrossEntropyLoss`` / ``ClassificationStrategy``.
"""

from typing import Literal

import torch
import torch.nn as nn
from data.datasets.types import TokenBatch
from pydantic import (
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)
from torch import Tensor

from utils import component

from .protocols import Model
from .retrieval_forecast_b import (
    CrossSchedule,
    HeadScorer,
    InterleavedTransformerBlock,
    Output,
    RotaryEmbedding,
    StoreSearch,
    VectorRetriever,
    cross_layer_indices,
    pad_to_length,
)
from .retrieval_forecast_f import (
    OwnEmbeddingLookup,
    RetrievalForecastF,
    RetrievalModelConfigF,
)


class RetrievalModelConfigF2(RetrievalModelConfigF):
    """Config for the self-embedding neighbours ("F2") variant.

    F's fields, with ``own_embedding`` widened to include ``"neighbors"``
    and the retrieval/interleaving knobs added. The cross schedule fields
    have B's semantics exactly (layer ``i`` crosses iff ``after <= i <
    until`` and ``(i - after) % every == 0``; default ``until=0`` is the
    empty band, ``None`` means the whole stack).
    """

    own_embedding: Literal["none", "append", "add", "neighbors"] = "none"
    # "neighbors" mode: retrieve the N nearest db rows at least
    # delta_years older than the example (query = the example's own
    # embedding); the neighbours are the retrieved sequence the forecaster
    # cross-attends into.
    n_neighbors: PositiveInt = 8
    # Stage-1 pool cap. F2 passes n_neighbors as the pool width directly
    # (the pool IS the final selection), so this is kept only as an upper
    # validation bound / API-compat surface.
    n_candidates: PositiveInt = 32
    # CLaRa temperature -- unused by F2's no-grad search path, kept so a
    # shared config source stays type-compatible with the retrieval family.
    scale: PositiveFloat = 0.07
    # Retrieved rows must be at least this many years older than the example.
    delta_years: PositiveFloat = 1.0
    # Stage-1 pool selection strategy (see B: "nearest" / seeded "random" /
    # "mixed"; seeding folds the batch's example ids).
    candidate_strategy: Literal["nearest", "random", "mixed"] = "nearest"
    # Forecaster cross-attention schedule (B's semantics; see above).
    forecaster_cross_every: PositiveInt = 1
    forecaster_cross_after: NonNegativeInt = 0
    forecaster_cross_until: NonNegativeInt | None = 0

    @model_validator(mode="after")
    def _check_band_vs_mode(self) -> "RetrievalModelConfigF2":
        """Empty cross band required outside ``"neighbors"`` mode.

        In F's ``none``/``append``/``add`` modes no retrieved sequence
        exists, so a non-empty cross band would only build dead
        cross-attention modules and break F -> F2 state-dict
        compatibility (extra keys). Guard against that silently-dead
        configuration; ``"neighbors"`` mode may use any band.
        """
        if self.own_embedding != "neighbors":
            schedule = self.forecaster_schedule
            if (schedule.cross_until is None
                    or schedule.cross_until > schedule.cross_after):
                raise ValueError(
                    "forecaster_cross_every/after/until select a non-empty "
                    f"cross band (until={self.forecaster_cross_until!r}) "
                    f"but own_embedding={self.own_embedding!r} produces no "
                    "retrieved sequence to cross-attend into; use "
                    "own_embedding='neighbors' or the default empty band "
                    "(forecaster_cross_until=0)"
                )
        return self

    @property
    def forecaster_schedule(self) -> CrossSchedule:
        return CrossSchedule(
            self.n_layers, self.forecaster_cross_every,
            self.forecaster_cross_after, self.forecaster_cross_until,
        )


@component
class RetrievalForecastF2(
    nn.Module, Model[RetrievalModelConfigF2, TokenBatch, Output]
):
    """F forecaster whose own-embedding query retrieves delta-older
    neighbours consumed by E2-style interleaved cross-attention."""

    config = RetrievalModelConfigF2

    def __init__(
        self,
        config: RetrievalModelConfigF2,
        own_ids: Tensor | None = None,
        own_embeddings: Tensor | None = None,
        db: Tensor | None = None,
        store_search: StoreSearch | None = None,
        store_dates: Tensor | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        device = torch.device(device)
        self.config = config
        self.token_embed = nn.Embedding(
            config.vocab_size, config.embed_dim, device=device, dtype=dtype
        )
        if config.own_embedding != "none":
            if own_ids is None or own_embeddings is None:
                raise ValueError(
                    f"own_embedding={config.own_embedding!r} requires "
                    "own_ids and own_embeddings (an id-aligned "
                    "VectorStoreDataset over the examples' own filter with "
                    "id_col set)"
                )
            if own_embeddings.size(-1) != config.embed_dim:
                raise ValueError(
                    f"Own-embedding dim {own_embeddings.size(-1)} != model "
                    f"embed_dim {config.embed_dim}; the precomputed "
                    f"embedding column and {type(self).__name__}.embed_dim "
                    "must match"
                )
            # In every non-"none" mode the lookup table is required: the
            # own embedding IS the retrieval query in "neighbors" mode.
            self.own_embedding_lookup = OwnEmbeddingLookup(
                own_ids, own_embeddings, device, dtype
            )
        if config.own_embedding == "neighbors":
            if db is None:
                raise ValueError(
                    "own_embedding='neighbors' requires db (the vector "
                    "database to retrieve neighbours from)"
                )
            if db.size(-1) != config.embed_dim:
                raise ValueError(
                    f"Vector db dim {db.size(-1)} != model embed_dim "
                    f"{config.embed_dim}; the precomputed embedding column "
                    f"and {type(self).__name__}.embed_dim must match"
                )
            if store_dates is None:
                raise ValueError(
                    "own_embedding='neighbors' requires store_dates "
                    "(per-example delta filtering needs a vector store "
                    "built with time_col set)"
                )
            self.retriever = VectorRetriever(
                db,
                config.n_neighbors,
                store_search,
                device,
                dates=store_dates,
                delta_years=config.delta_years,
                dtype=dtype,
                candidate_strategy=config.candidate_strategy,
            )
        # One extra RoPE position for the appended own-embedding slot (kept
        # unconditional so the table is valid in every mode), as in F; also
        # cover the neighbour slots (the forecaster pads the token and
        # retrieved sequences to max(max_len, n_neighbors), E2's pattern).
        self.rope = RotaryEmbedding(
            config.embed_dim // config.n_heads,
            max(config.max_len + 1, config.n_neighbors),
            config.rope_base,
            device,
        )
        # E2's forecaster pattern: InterleavedTransformerBlock stack with
        # the cross band selected by the schedule. In the default empty
        # band every block is the plain F TransformerBlock (its base
        # class), and a state dict from F loads unchanged.
        cross_at = set(cross_layer_indices(config.forecaster_schedule))
        self.layers = nn.ModuleList(
            [
                InterleavedTransformerBlock(
                    config.embed_dim,
                    config.hidden_dim,
                    config.n_heads,
                    config.dropout,
                    self.rope,
                    device,
                    dtype,
                    with_cross=i in cross_at,
                )
                for i in range(config.n_layers)
            ]
        )
        self.head_scorer = HeadScorer(
            config.embed_dim, config.n_heads, config.dropout, self.rope,
            device, dtype,
        )
        self.head = nn.Linear(
            config.embed_dim, config.n_out, device=device, dtype=dtype
        )

    def forward(self, batch: TokenBatch) -> Output:
        cfg = self.config
        B = batch.x.size(0)
        token_emb = self.token_embed(batch.x)  # (B, max_len, D)
        batch_mask = batch.mask

        retrieved: Tensor | None = None
        retrieved_mask: Tensor | None = None

        if cfg.own_embedding == "neighbors":
            if batch.date is None:
                raise ValueError(
                    "own_embedding='neighbors' requires per-example dates "
                    "(TokenBatch.date); the datasets must be built with "
                    "return_date=True so the delta filter can restrict "
                    "retrieval to rows at least delta_years older"
                )
            own = self.own_embedding_lookup(batch.id)  # (B, D), unit norm
            # NO-GRAD retrieval: the query is a precomputed buffer and the
            # db rows are constants, so there is no gradient path through
            # search (it is @torch.no_grad anyway). Pool width
            # n_candidates=n_neighbors + pool purity => exactly the N
            # nearest delta-eligible rows. Ladder guarantee: every example
            # has >= top_k eligible rows.
            idx = self.retriever.search(
                own[:, None, :], cfg.n_neighbors, batch.date, ids=batch.id
            )  # (B, 1, N) row indices
            retrieved = self.retriever.db[idx].to(self.head.weight.dtype)[
                :, 0
            ]  # (B, N, D)
            retrieved_mask = torch.ones(
                B, cfg.n_neighbors, dtype=torch.bool,
                device=retrieved.device,
            )
        elif cfg.own_embedding == "add":
            own = self.own_embedding_lookup(batch.id)
            token_emb = token_emb + own[:, None, :]
        elif cfg.own_embedding == "append":
            own = self.own_embedding_lookup(batch.id)
            token_emb = torch.cat([token_emb, own.unsqueeze(1)], dim=1)
            batch_mask = torch.cat(
                [
                    batch_mask,
                    torch.ones(
                        B, 1, dtype=torch.bool, device=batch_mask.device
                    ),
                ],
                dim=1,
            )

        if retrieved is None:
            # F's exact behaviour: plain block stack (empty cross band),
            # no retrieved sequence.
            for layer in self.layers:
                token_emb = layer(token_emb, batch_mask)
        else:
            # E2's forecaster pattern: pad token + retrieved sequences to
            # a common length, then the interleaved loop.
            seq_len = max(cfg.max_len, cfg.n_neighbors)
            out, out_mask = pad_to_length(token_emb, batch_mask, seq_len)
            retrieved, retrieved_mask = pad_to_length(
                retrieved, retrieved_mask, seq_len
            )
            for layer in self.layers:
                out = layer(out, out_mask, retrieved, retrieved_mask)
            token_emb = out
            batch_mask = out_mask

        # Attention pooling over real (unpadded) positions, as in F/E2.
        mask = batch_mask.unsqueeze(-1)
        out = nn.functional.rms_norm(token_emb, (token_emb.size(-1),))
        raw_scores = self.head_scorer(out, batch_mask)
        masked_scores = raw_scores.masked_fill(mask == 0, float("-inf"))
        scores = torch.softmax(masked_scores, dim=1)
        logits = torch.sum(self.head(out) * scores, dim=1)
        return Output(logits=logits)


if __name__ == "__main__":
    torch.manual_seed(0)
    device, dtype = torch.device("cpu"), torch.float32
    M, D = 50, 16
    cfg = RetrievalModelConfigF2(
        n_heads=2, n_layers=2, vocab_size=100, embed_dim=D, hidden_dim=32,
        n_out=1, dropout=0.0, max_len=10, own_embedding="neighbors",
        n_neighbors=4, n_candidates=8, delta_years=1.0,
        forecaster_cross_every=1, forecaster_cross_after=0,
        forecaster_cross_until=None,
    )
    own_ids = torch.arange(M)
    own_emb = torch.randn(M, D)
    db = torch.randn(M, D)
    db_dates = torch.arange(M, dtype=torch.float32) * 100.0
    model = RetrievalForecastF2(
        cfg, own_ids=own_ids, own_embeddings=own_emb, db=db,
        store_dates=db_dates, device=device, dtype=dtype,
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
    missing = [
        n for n, p in model.named_parameters()
        if p.grad is None or not bool(torch.isfinite(p.grad).all())
    ]
    assert not missing, f"parameters without finite grads: {missing}"

    # Delta filter respected: every retrieved row older than the cutoff.
    with torch.no_grad():
        own = model.own_embedding_lookup(batch.id)
        idx = model.retriever.search(
            own[:, None, :], cfg.n_neighbors, batch.date, ids=batch.id
        ).reshape(B, -1)
        assert idx.size(1) == cfg.n_neighbors, idx.shape
        cutoffs = batch.date - 365.25
        assert (db_dates[idx] <= cutoffs[:, None]).all()

    # Missing dates fail loudly.
    bad = TokenBatch(
        id=batch.id, x=x, y=batch.y, mask=mask, weight=None, date=None,
    )
    try:
        model(bad)
        raise SystemExit("expected missing-date ValueError")
    except ValueError as e:
        assert "requires per-example dates" in str(e)

    # F state-dict compatibility in non-retrieval modes: identical logits.
    cfg_f = RetrievalModelConfigF(
        n_heads=2, n_layers=2, vocab_size=100, embed_dim=D, hidden_dim=32,
        n_out=1, dropout=0.0, max_len=10, own_embedding="append",
    )
    f_model = RetrievalForecastF(
        cfg_f, own_ids=own_ids, own_embeddings=own_emb,
        device=device, dtype=dtype,
    )
    cfg_f2 = RetrievalModelConfigF2(
        n_heads=2, n_layers=2, vocab_size=100, embed_dim=D, hidden_dim=32,
        n_out=1, dropout=0.0, max_len=10, own_embedding="append",
    )
    f2_model = RetrievalForecastF2(
        cfg_f2, own_ids=own_ids, own_embeddings=own_emb,
        device=device, dtype=dtype,
    )
    f2_model.load_state_dict(f_model.state_dict())
    f2_model.eval()
    f_model.eval()
    with torch.no_grad():
        lf = f_model(batch).logits
        l2 = f2_model(batch).logits
    assert torch.allclose(lf, l2, atol=1e-6), (lf - l2).abs().max()
    print("ok F2", out.logits.shape)
