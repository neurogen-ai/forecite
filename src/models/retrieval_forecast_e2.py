"""Retrieval-forecast model, scorer-pool search ("E2") variant.

Variant of :mod:`models.retrieval_forecast_e` ("E") that keeps the
retrieval pipeline (stage-1 pool search, delta recency filter, candidate
strategies, CLaRa straight-through top-k), the replacing multi-step
expansion and the forecaster IDENTICAL to E, and changes exactly two
things:

1. REDUCTION MECHANISM. E reduces each step's encoded sequence to
   ``n_search_vectors`` queries via learned latents cross-attending
   position-free (a Perceiver-style read-out whose query vectors are
   constant across examples). E2 uses the SAME mechanism the forecaster's
   attention-pooling head uses (:class:`HeadScorer` semantics): a
   partial-RoPE self-attention trunk produces per-position features, a
   ``Linear(embed_dim -> X)`` emits ``X`` scalar scores per position, a
   masked softmax over the sequence axis per score index yields CONVEX
   weights (summing to 1 over the real slots of each example), and the
   ``X`` search vectors are convex weighted sums of the encoded sequence
   slots. The queries are therefore content-derived (a function of the
   example's own sequence) rather than fixed learned directions, and each
   is an actual mixture of sequence positions.
2. SEQUENCE CARRY-FORWARD INTO THE FORECASTER. E's forecaster consumes
   the PLAIN token embeddings; only the search process ever sees the
   transformed token region. In E2 the FULL TRANSFORMED token region --
   the carried-forward encoded state after the LAST search step, having
   passed through ``n_search_steps * n_search_layers`` search blocks --
   IS the forecaster's input sequence (the forecaster still cross-attends
   into the final retrieved picks exactly as E). Each search step returns
   BOTH the full transformed sequence and the reduction; the model's loop
   carries the token region forward between steps and hands it to the
   forecaster at the end.

Everything else is E's, unchanged: ``n_pre_ffn_layers`` FFN-only blocks
refine the raw token embeddings before the first search pass; each step
encodes the working sequence (token region plus the PREVIOUS step's
picked vectors) with ``n_search_layers`` blocks under the partial-RoPE
convention (rotation covers the first ``token_len`` slots only; inserted
retrieved slots get an identity rotation and never displace token
positions); each step's ``n_search_vectors`` queries run one CLaRa search
(exact masked stage-1 pool, straight-through masked-argmax top-``top_k``);
between steps the freshly picked vectors REPLACE the retrieved segment
(constant working-sequence length ``max_len + n_search_vectors * top_k``
from the first retrieval onward, token region carrying its encoded state
forward); the LAST step's picks form the retrieved sequence.

Gradients: every step's CLaRa straight-through path reaches that step's
queries (through the scorer head and, via the trunk attention and the
pooled slots, through the step's blocks), and the carried-forward token
region reaches both the next step and the forecaster, so the whole module
trains end to end. Unlike E there are NO dead modules: the embedder is a
standalone class (no ``AbstractQueryEmbedder`` inheritance, hence no
inherited-but-unused latents/cross-attention/norm), and the model builds
its own embedder from the single config source (E's separate-embedder
wiring guards are unnecessary here by construction).

Target: binary threshold on citation count; output is logits only, consumed
by ``BinaryCrossEntropyLoss`` / ``ClassificationStrategy``.
"""

import torch
import torch.nn as nn
from data.datasets.types import TokenBatch
from torch import Tensor

from utils import component

from .protocols import Model
from .retrieval_forecast_b import (
    HeadScorer,
    InterleavedTransformerBlock,
    Output,
    RotaryEmbedding,
    StoreSearch,
    VectorRetriever,
    cross_layer_indices,
    pad_to_length,
)
from .retrieval_forecast_e import (
    PartialRoPEAttention,
    RetrievalModelConfigE,
    SearchStepBlock,
    TokenFFN,
)


class ScorePoolReduce(nn.Module):
    """Head/head_scorer-style reduction of a sequence to ``n_vectors``
    pooled vectors.

    The forecaster's attention-pooling head computes per-position scalar
    scores from a self-attention trunk and takes a softmax-weighted sum;
    this module is that mechanism generalised to ``n_vectors`` outputs:

    1. A :class:`PartialRoPEAttention` self-attention trunk over the
       sequence (rotation covers the first ``token_len`` slots -- the
       padded token region; inserted retrieved slots are identity-rotated,
       exactly the search-block convention).
    2. A ``Linear(embed_dim -> n_vectors)`` head on the trunk output
       emits ``n_vectors`` scalar scores per position.
    3. Per score index, the scores are masked (padded slots to ``-inf``)
       and softmaxed over the sequence axis -- CONVEX weights over each
       example's real slots.
    4. The output is the weighted sum of the ENCODED sequence slots under
       those weights: ``(B, S, X) x (B, S, D) -> (B, X, D)``. Unlike E's
       latent cross-read there is no residual, no value projection and no
       norm here -- each output is a pure convex mixture of sequence
       content (the caller L2-normalises for the retrieval contract).

    A row whose mask is entirely False would softmax to NaN, so
    (defensively, as in E's ``SearchStep``) its first slot is admitted --
    inert, since every real batch has at least one token per example.
    """

    def __init__(
        self,
        embed_dim: int,
        n_vectors: int,
        n_heads: int,
        dropout: float,
        rope: RotaryEmbedding,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.attn = PartialRoPEAttention(
            embed_dim, n_heads, dropout, rope, device, dtype
        )
        self.scores = nn.Linear(
            embed_dim, n_vectors, device=device, dtype=dtype
        )

    def forward(self, seq: Tensor, seq_mask: Tensor, token_len: int) -> Tensor:
        """(B, S, D), (B, S) bool, token-region length -> (B, X, D).

        Weighted sums of the ENCODED sequence slots ``seq`` under
        ``n_vectors`` convex per-position score distributions.
        """
        if (~seq_mask).all():
            seq_mask = seq_mask.clone()
            seq_mask[:, 0] = True
        h = self.attn(seq, seq, seq_mask, token_len)
        raw_scores = self.scores(h)  # (B, S, X)
        masked_scores = raw_scores.masked_fill(~seq_mask[:, :, None], float("-inf"))
        weights = torch.softmax(masked_scores, dim=1)  # (B, S, X), convex
        return torch.einsum("bsx,bsd->bxd", weights, seq)


class SearchStep2(nn.Module):
    """One embed+search pass of E2: E's self-attention encoding followed by
    the scorer-pool reduction.

    ``n_layers`` :class:`SearchStepBlock`s (partial-RoPE self-attention +
    FFN; rotation covers the token region only, inserted retrieved slots
    stay unrotated and never displace token positions) encode the input
    sequence, then one :class:`ScorePoolReduce` reduces the ENCODED
    sequence to ``n_vectors`` L2-normalised search vectors. The contract
    mirrors E's ``SearchStep`` exactly -- ``(encoded_seq, q)`` with the
    token region's updated state in ``encoded_seq[:, :token_len]`` -- so
    the model's replace loop is unchanged.
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        n_heads: int,
        dropout: float,
        n_layers: int,
        n_vectors: int,
        rope: RotaryEmbedding,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                SearchStepBlock(
                    embed_dim, hidden_dim, n_heads, dropout, rope, device, dtype
                )
                for _ in range(n_layers)
            ]
        )
        self.reduce = ScorePoolReduce(
            embed_dim, n_vectors, n_heads, dropout, rope, device, dtype
        )

    def forward(
        self, seq: Tensor, seq_mask: Tensor, token_len: int
    ) -> tuple[Tensor, Tensor]:
        """(B, S, D), (B, S) bool, token-region length -> ((B, S, D), (B, X, D)).

        Returns ``(encoded_seq, q)``: ``encoded_seq`` is the blocks' output
        over the FULL input sequence (the model carries its first
        ``token_len`` slots -- the token region -- forward, differentiably,
        into the next step and, after the last step, into the forecaster);
        ``q`` is the L2-normalised scorer-pool reduction.

        A row whose mask is entirely False would NaN under SDPA, so
        (defensively, exactly as E's ``SearchStep``) its first slot is
        admitted BEFORE the blocks run -- inert, since every real batch
        has at least one token per example.
        """
        if (~seq_mask).all():
            seq_mask = seq_mask.clone()
            seq_mask[:, 0] = True
        for block in self.blocks:
            seq = block(seq, seq_mask, token_len)
        encoded_seq = seq
        q = self.reduce(encoded_seq, seq_mask, token_len)
        return encoded_seq, torch.nn.functional.normalize(q, dim=-1)


class MultiStepQueryEmbedder2(nn.Module):
    """Multi-step ("E2", replacing, scorer-pool) query embedder.

    Standalone module -- deliberately NOT a subclass of
    ``AbstractQueryEmbedder`` (E inherits that base's ``latents``,
    ``cross_attn`` and ``norm`` without using them; none of that dead
    weight exists here). Contents: the token embedding table,
    ``n_pre_ffn_layers`` FFN-only prefix blocks, ONE
    :class:`RotaryEmbedding` sized ``max_len`` (rotation only ever covers
    the token region; inserted slots are identity rows inside the steps'
    partial-RoPE attention), and ``n_search_steps``
    :class:`SearchStep2` passes. The searches themselves live in the
    model's :class:`VectorRetriever` -- the model drives the replace loop
    between :meth:`step` calls.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        n_queries: int,
        n_heads: int,
        hidden_dim: int,
        dropout: float,
        n_pre_ffn_layers: int,
        n_search_steps: int,
        n_search_layers: int,
        n_search_vectors: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        del n_queries  # steps carry n_search_vectors (== n_queries) instead
        self.token_embed = nn.Embedding(
            vocab_size, embed_dim, device=device, dtype=dtype
        )
        self.rope = RotaryEmbedding(
            embed_dim // n_heads, max_len, 10_000.0, device
        )
        self.pre_ffn = nn.ModuleList(
            [
                TokenFFN(embed_dim, hidden_dim, dropout, device, dtype)
                for _ in range(n_pre_ffn_layers)
            ]
        )
        self.steps = nn.ModuleList(
            [
                SearchStep2(
                    embed_dim, hidden_dim, n_heads, dropout,
                    n_search_layers, n_search_vectors, self.rope, device, dtype,
                )
                for _ in range(n_search_steps)
            ]
        )

    def embed_tokens(self, x: Tensor) -> Tensor:
        """(B, T) token ids -> (B, T, D) pre-FFN'd token embeddings."""
        emb = self.token_embed(x)
        for ffn in self.pre_ffn:
            emb = ffn(emb)
        return emb

    def step(
        self, seq: Tensor, seq_mask: Tensor, token_len: int, step_idx: int
    ) -> tuple[Tensor, Tensor]:
        """Run search pass ``step_idx``: (B, S, D) -> ((B, S, D), (B, X, D)).

        Returns ``(encoded_seq, q)``; the model takes
        ``encoded_seq[:, :token_len]`` as the next step's (and, at the end,
        the forecaster's) token region, so the transformed token state
        carries forward differentiably.
        """
        return self.steps[step_idx](seq, seq_mask, token_len)


class RetrievalModelConfigE2(RetrievalModelConfigE):
    """Config for the scorer-pool search ("E2") retrieval-forecast variant.

    No new fields: E2 changes the reduction mechanism and the forecaster's
    input (see the module docstring), not the configuration surface. All
    inherited validation applies unchanged, including
    ``n_search_vectors == n_queries`` (the ``X`` pooled search vectors are
    the queries of every step's search) and the CLaRa
    ``n_candidates >= top_k`` pool check. Unlike E, the model constructs
    its own :class:`MultiStepQueryEmbedder2` from THIS config object, so
    no embedder/config wiring guards are needed by construction.
    """


@component
class RetrievalForecastE2(
    nn.Module, Model[RetrievalModelConfigE2, TokenBatch, Output]
):
    config = RetrievalModelConfigE2

    def __init__(
        self,
        config: RetrievalModelConfigE2,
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
        if db.size(-1) != config.embed_dim:
            raise ValueError(
                f"Vector db dim {db.size(-1)} != model embed_dim "
                f"{config.embed_dim}; the precomputed embedding column and "
                f"{type(self).__name__}.embed_dim must match"
            )
        # The embedder is built from the single config source: E's
        # separate-embedder + wiring-guard pattern is unnecessary here.
        self.embedder = MultiStepQueryEmbedder2(
            config.vocab_size,
            config.embed_dim,
            config.n_queries,
            config.n_heads,
            config.hidden_dim,
            config.dropout,
            config.n_pre_ffn_layers,
            config.n_search_steps,
            config.n_search_layers,
            config.n_search_vectors,
            config.max_len,
            device,
            dtype,
        )
        self.retriever = VectorRetriever(
            db, config.top_k, store_search, device,
            dates=store_dates, delta_years=delta_years, dtype=dtype,
            candidate_strategy=config.candidate_strategy,
        )

        # Shared position table across both padded forecaster sequences
        # (identical to E; the search passes carry their own table inside
        # the embedder, sized max_len).
        rope_len = max(config.max_len, config.n_search_vectors * config.top_k)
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

        # E's replace loop. The token region starts as the pre-FFN'd token
        # embeddings padded to max_len; its ENCODED state carries forward
        # across steps (step s's input token region is step s-1's encoded
        # token slots), while each step's selected vectors
        # (n_search_vectors * top_k hard picks, CLaRa ST forward) REPLACE
        # the retrieved segment in RAW form -- the working-sequence length
        # is CONSTANT at max_len + Nv * K from the first retrieval onward.
        token_seq, token_mask = pad_to_length(
            self.embedder.embed_tokens(batch.x), batch.mask, cfg.max_len
        )
        token_len = token_seq.size(1)  # token region length (padded)
        seq, seq_mask = token_seq, token_mask
        retrieved: Tensor | None = None
        for s in range(cfg.n_search_steps):
            enc_seq, q = self.embedder.step(
                seq, seq_mask, token_len, s
            )  # (B, S, D), (B, Nv, D)
            retrieved = self.retriever(
                q, cfg.scale, batch.date, n_candidates=cfg.n_candidates,
                ids=batch.id,
            )  # (B, Nv, K, D)
            # Carry forward: the token region's ENCODED state becomes the
            # next step's token region (differentiable, no detach).
            token_seq = enc_seq[:, :token_len]
            if s < cfg.n_search_steps - 1:
                prev = retrieved.reshape(B, -1, cfg.embed_dim)
                # REPLACEMENT: the latest picks replace whatever earlier
                # steps had inserted (no history accumulates).
                seq = torch.cat([token_seq, prev], dim=1)
                seq_mask = torch.cat(
                    [
                        token_mask,
                        torch.ones(
                            B, prev.size(1), dtype=torch.bool,
                            device=seq.device,
                        ),
                    ],
                    dim=1,
                )
        assert retrieved is not None  # n_search_steps >= 1

        # E2 DELTA: the forecaster consumes the TRANSFORMED token region
        # (after n_search_steps * n_search_layers search blocks), not the
        # plain token embeddings. The final retrieved sequence (last
        # step's picks) is the cross-attention KV, exactly as in E.
        _, Nv, K, _ = retrieved.shape
        retrieved = retrieved.reshape(B, Nv * K, cfg.embed_dim)
        retrieved_mask = torch.ones(
            B, Nv * K, dtype=torch.bool, device=retrieved.device
        )

        # Pad the smaller sequence to the longer one (max_len vs Nv * K).
        seq_len = max(cfg.max_len, Nv * K)
        out, batch_mask = pad_to_length(token_seq, token_mask, seq_len)
        retrieved, retrieved_mask = pad_to_length(
            retrieved, retrieved_mask, seq_len
        )

        for layer in self.layers:
            out = layer(out, batch_mask, retrieved, retrieved_mask)

        # Attention pooling over real (unpadded) positions, as in E.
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
    cfg = RetrievalModelConfigE2(
        n_heads=2, n_layers=2, vocab_size=100, embed_dim=16, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=4, top_k=3, n_candidates=10,
        max_len=10, n_pre_ffn_layers=1, n_search_steps=2, n_search_layers=2,
        n_search_vectors=4,
        # A crossing forecaster band, so the retrieved sequence is consumed
        # and the ST gradient reaches the embedder.
        forecaster_cross_every=2, forecaster_cross_after=0,
        forecaster_cross_until=None,
    )
    db = torch.randn(50, cfg.embed_dim)
    db_dates = torch.arange(50, dtype=torch.float32) * 100.0  # days since epoch
    model = RetrievalForecastE2(
        cfg, db, device=device, dtype=dtype,
        store_dates=db_dates, delta_years=1.0,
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

    # NO-DEAD-MODULES PROOF: every registered parameter receives a
    # gradient (pre-FFN, every step's blocks and scorer-pool reduce, the
    # retriever-side path through the ST picks, the forecaster blocks,
    # head scorer and head).
    out.logits.sum().backward()
    missing = [
        name
        for name, p in model.named_parameters()
        if p.grad is None or not bool(torch.isfinite(p.grad).all())
    ]
    assert not missing, f"parameters without finite grads: {missing}"

    # Reduction contract: the queries are unit-norm convex mixtures of the
    # encoded sequence.
    token_seq, token_mask = pad_to_length(
        model.embedder.embed_tokens(x), mask, cfg.max_len
    )
    _, q = model.embedder.step(token_seq, token_mask, cfg.max_len, 0)
    assert q.shape == (B, cfg.n_search_vectors, cfg.embed_dim)
    assert torch.allclose(
        q.norm(dim=-1), torch.ones(B, cfg.n_search_vectors), atol=1e-5
    )

    # Replacing semantics: the working sequence entering step 2 is the
    # token region plus step 1's picks -- CONSTANT at
    # max_len + n_search_vectors * top_k from the first retrieval onward.
    enc_seq, q1 = model.embedder.step(token_seq, token_mask, cfg.max_len, 0)
    picks = model.retriever(
        q1, cfg.scale, batch.date, n_candidates=cfg.n_candidates, ids=batch.id
    )  # (B, Nv, K, D)
    seq2 = torch.cat(
        [enc_seq[:, : cfg.max_len], picks.reshape(B, -1, cfg.embed_dim)], dim=1
    )
    assert seq2.size(1) == cfg.max_len + cfg.n_search_vectors * cfg.top_k

    # Delta filter respected: no selected row newer than the cutoff.
    idx = model.retriever.search(
        q1, cfg.n_candidates, batch.date, ids=batch.id
    ).reshape(B, -1)
    cutoffs = batch.date - 365.25
    assert (db_dates[idx] <= cutoffs[:, None]).all()

    print("ok E2", out.logits.shape, "steps:", cfg.n_search_steps)
