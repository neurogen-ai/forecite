"""Retrieval-forecast model, text ("C") variant: retrieve row indices, gather
the selected rows' actual token texts, contract them with an intermediate
transformer, cross-attend from the target sequence.

Standalone variant of :mod:`models.retrieval_forecast_b` ("B") that keeps the
full retrieval pipeline identical — same deep query embedder, same stage-1
pool search (delta recency filter, candidate strategies), same CLaRa
straight-through top-k loop — but consumes the **actual text values** of the
selected corpus rows instead of their embedding vectors:

1. An embedder (``AbstractQueryEmbedder`` / ``DeepQueryEmbedder``, imported
   unchanged from the B file) encodes the target paper's tokens into ``N``
   latent query embeddings.
2. ``TextVectorRetriever`` runs B's exact search + CLaRa loop but returns the
   selected CORPUS ROW INDICES ``(B, N, top_k)`` rather than gathered
   vectors.
3. The model gathers the selected rows' token texts from the vector store's
   ``texts`` tensor ``(M, text_max_len)`` (built by ``VectorStoreDataset``
   with ``text_cols`` set), producing ``(B, N*top_k, L)`` token ids + masks.
4. ``RetrievedTextEncoder``: an intermediate transformer encodes each
   retrieved document — RoPE self-attention layers over the token ids (docs
   have real positions, so full RoPE, unlike the position-free latent
   embedder) — then contracts each document to ``contract_len`` slots via
   attention-score-based aggregation: ``contract_len`` learned latent slots
   cross-attend to the document tokens position-free (key-padding-masked,
   matching the embedder cross-read convention), with a residual + RMSNorm.
5. ``RetrievalForecastC`` is B's forecaster unchanged in structure
   (scheduled interleaved DETR/Q-Former-style blocks per ``forecaster_cross_*``,
   attention-pooling head), except its cross-attention keys/values are the
   contracted sequences. The kv sequence is NOT padded to ``max_len``: SDPA
   handles differing kv lengths, and the kv slots are position-free anyway.

RoPE conventions: target-side queries are rotated; the contracted keys are
unrotated — their slot order (query index, top-k rank, contract slot) is a
retrieval artifact, not a position — matching the B cross-attention
convention. The retrieved-text encoder's self-attention rotates both sides
(real token positions); the aggregation is position-free like the embedder's
latent cross-reads.

Gradient note (deliberate, documented): gathering text by index is
non-differentiable, so the embedder receives NO gradient through retrieval in
C. The CLaRa soft path (``z_soft``) only affects gradients — each round's hard
pick is the argmax of the same masked logits whether or not the soft mass is
computed — and there is no gradient path onto it in C, so
``TextVectorRetriever.pick`` computes exactly B's hard picks while skipping
the ``z_soft``/``z_hard`` machinery. This matches RETRO-style frozen query
encoders; it is a known property of the variant, not a defect.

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
    AbstractQueryEmbedder,
    DeepQueryEmbedder,
    HeadScorer,
    InterleavedTransformerBlock,
    Output,
    RetrievalModelConfigB,
    RoPEAttention,
    RotaryEmbedding,
    StoreSearch,
    TransformerBlock,
    VectorRetriever,
    cross_layer_indices,
    pad_to_length,
)


class RetrievalModelConfigC(RetrievalModelConfigB):
    """Config for the text ("C") retrieval-forecast variant.

    Everything from :class:`RetrievalModelConfigB` (schedules, candidate
    strategy, CLaRa temperature, retrieval hyperparameters) applies
    unchanged — the retrieval semantics are B's exactly. Added: the retrieved
    text contract.
    """

    # Per-retrieved-document token length. Must match the vector store's
    # ``text_max_len`` (the model asserts the store's texts tensor width).
    text_max_len: int
    # Depth of the intermediate self-attention transformer over retrieved
    # texts (before the contraction aggregation).
    n_encoder_layers: int = 2
    # Slots per retrieved document after attention-score aggregation; the
    # forecaster's cross-attention kv sequence length is N * top_k *
    # contract_len.
    contract_len: int = 8


class TextVectorRetriever(VectorRetriever):
    """B's CLaRa retriever exposing the hard picks as corpus row indices.

    :meth:`pick` replicates :meth:`VectorRetriever.forward`'s loop structure
    exactly — same :meth:`search` call, same scaled ``s_hat`` einsum, same
    per-example eligibility mask (delta ladder), same ``log(mask + eps)``
    masked-argmax rounds — but returns the selected CORPUS ROW INDICES
    instead of gathered vectors. This is exactly equivalent to B's forward
    for the forward VALUE: each round's hard pick is the argmax of the same
    masked logits (``z_soft`` only shapes gradients, and the straight-through
    forward value is ``z_hard``), and C has no gradient path through the text
    gather (see the module docstring), so the soft machinery is skipped.
    """

    def pick(
        self,
        q: Tensor,
        scale: float,
        dates: Tensor | None = None,
        n_candidates: int | None = None,
        ids: Tensor | None = None,
    ) -> Tensor:
        """(B, N, D) -> (B, N, top_k) int64 corpus row indices."""
        B, N, _ = q.shape
        n_pool = n_candidates if n_candidates is not None else self.top_k
        if n_pool < self.top_k:
            raise ValueError(
                f"n_candidates ({n_pool}) must be >= top_k ({self.top_k})"
            )
        # Stage-1 pool over the (masked) scores, identical to B's forward.
        idx = self.search(q, n_pool, dates, ids)  # (B, N, pool), no grad
        C = idx.size(-1)  # min(n_candidates, db rows)
        if idx.size(-1) < self.top_k:
            raise ValueError(
                f"Stage-1 pool has {idx.size(-1)} rows but top_k is "
                f"{self.top_k}; the vector db is smaller than the model "
                "configuration assumes"
            )
        pool = self.db[idx].to(q.dtype)  # (B, N, C, D), constants
        # ~s = s / max(tau, 1e-6), fp32 upcast for the masked-argmax loop —
        # identical to B's forward.
        s_hat = (
            torch.einsum("bnd,bncd->bnc", q, pool) / max(scale, 1e-6)
        ).float()
        s_hat = s_hat.reshape(B * N, C)

        # Eligibility mask under the same relaxed cutoffs the search used.
        if dates is None:
            allowed_pool = torch.ones_like(s_hat, dtype=torch.bool)
        else:
            store_dates = getattr(self, "dates_buf")
            cutoff = self._effective_cutoffs(dates, B * N)  # (B*N,)
            pool_dates = store_dates[idx.reshape(B * N, C)]  # (B*N, C)
            allowed_pool = pool_dates <= cutoff[:, None]

        # CLaRa hard-pick rounds, vectorised over the B*N query rows: the
        # argmax over (masked s_hat + log(mask + eps)) is the same pick B's
        # z_hard records each round.
        eps = 1e-6  # same log(mask + eps) value as B's Algorithm 1 loop
        BN = B * N
        picks = torch.zeros(BN, self.top_k, dtype=torch.long, device=q.device)
        taken = torch.zeros(BN, C, dtype=torch.bool, device=s_hat.device)
        for j in range(self.top_k):
            logits = s_hat + torch.log(((~taken) & allowed_pool).float() + eps)
            r_j = logits.argmax(dim=-1)  # (B*N,) pool-slot pick
            picks[:, j] = r_j
            taken = taken.scatter(1, r_j[:, None], True)
        # Pool slots -> corpus row indices.
        return idx.reshape(BN, C).gather(1, picks).reshape(B, N, self.top_k)


class RetrievedTextEncoder(nn.Module):
    """Intermediate transformer over retrieved texts, contracted to fixed
    length via attention-score aggregation.

    ``n_encoder_layers`` RoPE self-attention blocks (B's
    :class:`TransformerBlock`; retrieved documents have real token positions,
    so full RoPE — unlike the position-free latent embedder) encode each
    retrieved document's tokens; then ``contract_len`` learned latent slots
    cross-attend to the encoded tokens position-free (``nn.MultiheadAttention``
    with a key-padding mask, residual + RMSNorm — the embedder cross-read
    convention), aggregating each document to a fixed-length slot sequence.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        n_heads: int,
        dropout: float,
        n_encoder_layers: int,
        contract_len: int,
        text_max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.contract_len = contract_len
        self.token_embed = nn.Embedding(
            vocab_size, embed_dim, device=device, dtype=dtype
        )
        rope = RotaryEmbedding(
            embed_dim // n_heads, text_max_len, 10_000.0, device
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim, hidden_dim, n_heads, dropout, rope, device, dtype
                )
                for _ in range(n_encoder_layers)
            ]
        )
        self.latents = nn.Parameter(
            torch.randn(contract_len, embed_dim, device=device, dtype=dtype)
            * 0.02
        )
        self.contract_attn = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=dropout, batch_first=True,
            device=device, dtype=dtype,
        )
        self.norm = nn.RMSNorm(embed_dim, device=device, dtype=dtype)

    def forward(self, texts: Tensor, mask: Tensor) -> Tensor:
        """(B', T) long ids, (B', T) bool mask -> (B', contract_len, D).

        Documents with zero real tokens are excluded from every attention
        (not merely masked): an all-False SDPA mask yields NaN in the
        forward value and ``0 * NaN = NaN`` gradients on backward, so an
        all-pad doc is skipped entirely, its slots returned as exact zeros,
        and downstream consumers derive validity from ``mask.any(-1)``.
        """
        emb = self.token_embed(texts)
        valid_docs = mask.any(-1)  # (B',)
        Bp = texts.size(0)
        out = torch.zeros(
            Bp, self.contract_len, emb.size(-1),
            device=emb.device, dtype=emb.dtype,
        )
        if not bool(valid_docs.any()):
            return out
        # Compact to the valid docs: every attention below sees only
        # all-True-backed masks, so no NaN can arise in forward OR backward.
        emb = emb[valid_docs]
        mask_v = mask[valid_docs]
        for block in self.blocks:
            emb = block(emb, mask_v)
        slots = self.latents.unsqueeze(0).expand(Bp, -1, -1)[valid_docs]
        attn_out, _ = self.contract_attn(
            slots, emb, emb, key_padding_mask=~mask_v, need_weights=False
        )
        out[valid_docs] = self.norm(slots + attn_out)
        return out


@component
class RetrievalForecastC(nn.Module, Model[RetrievalModelConfigC, TokenBatch, Output]):
    config = RetrievalModelConfigC

    def __init__(
        self,
        config: RetrievalModelConfigC,
        embedder: AbstractQueryEmbedder,
        db: Tensor,
        store_texts: Tensor,
        pad_token_id: int,
        store_search: StoreSearch | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        store_dates: Tensor | None = None,
        delta_years: float = 0.0,
    ):
        super().__init__()
        device = torch.device(device)
        self.config = config
        self.pad_token_id = pad_token_id
        if db.size(-1) != config.embed_dim:
            raise ValueError(
                f"Vector db dim {db.size(-1)} != model embed_dim "
                f"{config.embed_dim}; the precomputed embedding column and "
                "RetrievalModelConfigC.embed_dim must match"
            )
        if store_texts.shape != (db.size(0), config.text_max_len):
            raise ValueError(
                f"store_texts shape {tuple(store_texts.shape)} != "
                f"(db rows {db.size(0)}, text_max_len {config.text_max_len}); "
                "the store must be built with text_cols and the same "
                "text_max_len as RetrievalModelConfigC"
            )
        self.embedder = embedder
        # Wiring guard, identical to B's: the embedder schedule is a single
        # config source, so a DeepQueryEmbedder built from a different config
        # (or a base embedder paired with embedder_n_layers > 0) fails loudly.
        if isinstance(embedder, DeepQueryEmbedder):
            if embedder.schedule.n_layers != config.embedder_n_layers:
                raise ValueError(
                    f"DeepQueryEmbedder depth {embedder.schedule.n_layers} "
                    f"!= config embedder_n_layers {config.embedder_n_layers}"
                )
        elif config.embedder_n_layers > 0:
            raise ValueError(
                "embedder_n_layers > 0 requires a DeepQueryEmbedder; got "
                f"{type(embedder).__name__}"
            )
        self.retriever = TextVectorRetriever(
            db, config.top_k, store_search, device,
            dates=store_dates, delta_years=delta_years, dtype=dtype,
            candidate_strategy=config.candidate_strategy,
        )
        self.register_buffer(
            "store_texts",
            store_texts.to(device=device, dtype=torch.int32),
            persistent=False,
        )

        # RoPE table for the TARGET side only: the query sequence pads to
        # max_len; the contracted kv sequence is position-free (its slot
        # order is a retrieval artifact) and stays unrotated, so it never
        # consults the table.
        rope = RotaryEmbedding(
            config.embed_dim // config.n_heads, config.max_len,
            config.rope_base, device,
        )

        self.cross_attn = RoPEAttention(
            config.embed_dim, config.n_heads, config.dropout, rope, device, dtype
        )
        self.cross_norm = nn.RMSNorm(config.embed_dim, device=device, dtype=dtype)
        # (cross_attn/cross_norm are constructed for structural parity with B,
        # whose forward likewise does not call them; the interleaved blocks
        # below are the cross-attention path.)
        # Interleaved forecaster stack, constructed exactly as in B: block i
        # carries a cross sub-layer iff the forecaster schedule selects it.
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
        self.text_encoder = RetrievedTextEncoder(
            config.vocab_size,
            config.embed_dim,
            config.hidden_dim,
            config.n_heads,
            config.dropout,
            config.n_encoder_layers,
            config.contract_len,
            config.text_max_len,
            device,
            dtype,
        )

    def _contracted_kv(self, picks: Tensor) -> tuple[Tensor, Tensor]:
        """(B, N, K) corpus picks -> (kv (B, N*K*S, D), kv_mask (B, N*K*S)).

        Gathers the selected rows' token texts from the store, encodes and
        contracts them, and builds the cross-attention kv mask: a contracted
        doc's slots are valid iff its doc has a real token (all-pad docs are
        zeroed by the encoder and must be excluded). NaN guard: an example
        with NO valid doc would make the block cross-attention fully masked;
        its kv slots are all zeroed, so admitting one (slot 0) is inert but
        keeps attention defined.
        """
        cfg = self.config
        B = picks.size(0)
        N, K, L, S = (
            cfg.n_queries, cfg.top_k, cfg.text_max_len, cfg.contract_len,
        )
        texts = self.store_texts[picks.reshape(B, N * K)].long()  # (B, N*K, L)
        doc_mask = texts != self.pad_token_id  # (B, N*K, L)
        contracted = self.text_encoder(
            texts.reshape(-1, L), doc_mask.reshape(-1, L)
        ).reshape(B, N * K * S, cfg.embed_dim)
        kv_mask = (
            doc_mask.any(-1)[:, :, None]
            .expand(B, N * K, S)
            .reshape(B, N * K * S)
        )
        empty = ~kv_mask.any(-1)
        if bool(empty.any()):
            kv_mask[empty, 0] = True
        return contracted, kv_mask

    def forward(self, batch: TokenBatch) -> Output:
        cfg = self.config

        # CLaRa hard picks: (B, N, K) corpus row indices.
        q = self.embedder(batch.x, batch.mask)  # (B, N, D)
        picks = self.retriever.pick(
            q, cfg.scale, batch.date, n_candidates=cfg.n_candidates,
            ids=batch.id,
        )

        contracted, kv_mask = self._contracted_kv(picks)

        token_emb = self.embedder.token_embed(batch.x)
        token_emb, batch_mask = pad_to_length(token_emb, batch.mask, cfg.max_len)

        out = token_emb
        for layer in self.layers:
            out = layer(out, batch_mask, contracted, kv_mask)

        # Attention pooling over real (unpadded) positions, exactly as in B.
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

    cfg = RetrievalModelConfigC(
        n_heads=2, n_layers=4, vocab_size=100, embed_dim=16, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=2, top_k=2, n_candidates=8,
        max_len=10, embedder_n_layers=1,
        forecaster_cross_every=2, forecaster_cross_after=1,
        forecaster_cross_until=None,
        text_max_len=6, n_encoder_layers=2, contract_len=3,
    )
    embedder = DeepQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.hidden_dim, cfg.dropout, cfg.embedder_schedule, device, dtype,
    )
    db = torch.randn(30, cfg.embed_dim)
    texts = torch.randint(1, 100, (30, cfg.text_max_len), dtype=torch.int32)
    texts[5] = 0  # one all-pad doc: exercises the NaN guard
    model = RetrievalForecastC(
        cfg, embedder, db, texts, pad_token_id=0, device=device, dtype=dtype,
    )
    assert [l.with_cross for l in model.layers] == [False, True, False, True]

    B, T = 4, 7
    x = torch.randint(1, cfg.vocab_size, (B, T))
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[0, 5:] = False
    batch = TokenBatch(
        id=torch.arange(B), x=x, y=torch.rand(B, 1).round(),
        mask=mask, weight=None, date=None,
    )
    out = model(batch)
    assert out.logits.shape == (B, 1), out.logits.shape
    out.logits.sum().backward()
    # Forecaster + text encoder grads present and finite.
    enc_grads = [p.grad is not None for p in model.text_encoder.parameters()]
    assert all(enc_grads), enc_grads
    assert all(
        bool(torch.isfinite(p.grad).all())
        for p in model.text_encoder.parameters()
        if p.grad is not None
    )
    # Pin the documented property: the embedder gets NO grad through
    # retrieval (text gather is non-differentiable).
    assert model.embedder.latents.grad is None
    # Forecaster weights did train.
    cross_q = getattr(getattr(model.layers[1], "cross_attn"), "q_proj")
    assert cross_q.weight.grad is not None
    print("ok C", out.logits.shape, "kv len:", cfg.n_queries * cfg.top_k * cfg.contract_len)
