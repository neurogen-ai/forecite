"""Retrieval-forecast model, multi-step search ("D") variant.

Standalone variant of :mod:`models.retrieval_forecast_b` ("B") that keeps
the retrieval pipeline (stage-1 pool search, delta recency filter, candidate
strategies, CLaRa straight-through top-k) and the forecaster IDENTICAL to B,
but runs the **query embedder as a multi-step search process**:

1. ``n_pre_ffn_layers`` FFN-only blocks (position-wise Linear -> GELU ->
   Linear with a residual + RMSNorm; no attention, no RoPE) refine the raw
   token embeddings. This is a one-time prefix before the first search pass
   and belongs to the query embedder only -- the forecaster still consumes
   the plain token embeddings exactly as B does.
2. Search step ``s``: the current sequence (the token region, plus the
   retrieved vectors appended by previous steps) is encoded by
   ``n_search_layers`` transformer blocks, then reduced to
   ``n_search_vectors`` vectors by ``n_search_vectors`` learned latents
   cross-attending position-free to the encoded sequence. The normalized
   queries run one CLaRa search.
3. Between steps (``s < n_search_steps - 1``) the step's selected vectors
   (``n_search_vectors * top_k``, the CLaRa hard picks in forward) are
   APPENDED to the sequence (always in RAW form -- the picked db vectors,
   never an encoded state) and the same encode-and-reduce pass runs again.
   The TOKEN REGION, in contrast, carries its encoded state forward: step
   ``s``'s input token region is step ``s - 1``'s encoded token slots, so
   token updates compound across steps (the token region passes through up
   to ``n_search_steps * n_search_layers`` blocks; the token region and its
   mask never change shape and the token region always occupies slots
   ``0 .. token_len - 1``).
   ``n_search_steps = 1`` is therefore exactly one embed+search pass (the
   forecaster path is B's); ``n_search_steps = 2`` appends once and searches
   twice; the LAST step's selection forms the retrieved sequence the
   forecaster cross-attends into, exactly as in B.

RoPE convention (the load-bearing difference to naively concatenating): the
appended retrieved vectors are NEVER given RoPE rotations of the token
sequence, and they never displace token positions. Self-attention inside a
search pass rotates queries and keys over the first ``token_len`` slots only
(the padded token region, positions ``0 .. token_len - 1`` regardless of how
many vectors were appended); appended slots get an identity rotation
(cos = 1, sin = 0). The latent cross-read that reduces the sequence to
``n_search_vectors`` queries is fully position-free (``nn.MultiheadAttention``,
the embedder cross-read convention). Because token positions are pinned to
the token region, ONE :class:`RotaryEmbedding` sized ``max_len`` serves every
search step -- rotation never covers appended slots.

Gradients: every step's CLaRa straight-through path reaches that step's
queries, and intermediate steps' selections flow into later passes through
the appended vectors AND through the carried-forward token region, so all
steps (and the pre-FFN prefix) train end to end.

Variant 1 (search-step expansion semantics): the desired expansion is a
REPLACING one -- at the end of every search step the freshly retrieved
vectors RESET the retrieved segment of the working sequence (the vectors
picked by step ``s`` replace whatever earlier steps had put there), while
the token region stays in its (carried-forward) transformed state -- each
step's encoded token region persists into the next step; the retrieved
segment is reset (variant 1 semantics) / accumulated (D). Appended/inserted
retrieved vectors are always raw and are never given token RoPE rotations
or positions. D implements the ACCUMULATING
expansion (the sequence grows by ``n_search_vectors * top_k`` per step);
``models.retrieval_forecast_e`` ("E") implements the REPLACING expansion
(the sequence length is constant at ``max_len + n_search_vectors * top_k``
from the first retrieval onward).

Target: binary threshold on citation count; output is logits only, consumed
by ``BinaryCrossEntropyLoss`` / ``ClassificationStrategy``.
"""

import torch
import torch.nn as nn
from data.datasets.types import TokenBatch
from pydantic import NonNegativeInt, PositiveInt, model_validator
from torch import Tensor

from utils import component

from .protocols import Model
from .retrieval_forecast_b import (
    AbstractQueryEmbedder,
    HeadScorer,
    InterleavedTransformerBlock,
    Output,
    RetrievalModelConfigB,
    RoPEAttention,
    RotaryEmbedding,
    StoreSearch,
    VectorRetriever,
    apply_rope,
    cross_layer_indices,
    pad_to_length,
)


class RetrievalModelConfigD(RetrievalModelConfigB):
    """Config for the multi-step search ("D") retrieval-forecast variant.

    Everything from :class:`RetrievalModelConfigB` (forecaster interleaving
    schedule, candidate strategy, CLaRa temperature, retrieval
    hyperparameters) applies unchanged -- the forecaster and retrieval
    semantics are B's exactly. Added: the multi-step search parameters.
    """

    # FFN-only blocks applied to the token embeddings before the first
    # search pass (part of the query embedder; the forecaster's input is
    # still the plain token embeddings, as in B).
    n_pre_ffn_layers: NonNegativeInt = 0
    # Number of embed+search steps: 1 = first pass only (B's behaviour plus
    # the pre-FFN prefix), 2 = one append of the retrieved vectors and a
    # second pass. steps - 1 appends; every step ends in a search.
    n_search_steps: PositiveInt = 1
    # Transformer layers per search pass (applies to ALL steps for now).
    n_search_layers: PositiveInt
    # Vectors each pass reduces the sequence to; also the query count of
    # every step's search (applies to ALL steps for now).
    n_search_vectors: PositiveInt

    @model_validator(mode="after")
    def _check_search_shape(self) -> "RetrievalModelConfigD":
        if self.n_search_vectors != self.n_queries:
            raise ValueError(
                f"n_search_vectors ({self.n_search_vectors}) must equal "
                f"n_queries ({self.n_queries}) for now: every search step "
                "shares the query count, and the final search's "
                "n_search_vectors * top_k vectors form the forecaster's "
                "retrieved sequence"
            )
        return self


class PartialRoPEAttention(RoPEAttention):
    """RoPEAttention whose rotation covers only the first ``n_rotated``
    slots of the sequence.

    Used by the search passes: the first ``token_len`` slots are the padded
    token region (standard RoPE positions ``0 .. token_len - 1``); any slots
    after it are vectors appended by earlier search steps and get an IDENTITY
    rotation (cos = 1, sin = 0). Token positions are therefore never shifted
    by appends, and appended retrieved vectors never receive the token
    sequence's rotary encoding. The identity rows are appended to the cos/sin
    tables on the fly, so one :class:`RotaryEmbedding` sized ``max_len``
    serves sequences of any appended length.
    """

    def forward(
        self, q_in: Tensor, kv_in: Tensor, kv_mask: Tensor, n_rotated: int
    ) -> Tensor:
        """(B, T, C) x2, (B, T) bool, rotation cutoff -> (B, T, C)."""
        B, T, _ = q_in.shape
        Tk = kv_in.size(1)
        if not 0 < n_rotated <= self.rope.max_len or n_rotated > Tk:
            raise ValueError(
                f"n_rotated ({n_rotated}) must be within (0, min(Tk, "
                f"rope.max_len={self.rope.max_len})]"
            )
        q = self.q_proj(q_in).reshape(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)
        kv = self.kv_proj(kv_in).reshape(
            B, Tk, self.n_heads, 2 * self.head_dim
        )
        k, v = kv.chunk(2, dim=-1)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Rotation table: standard RoPE rows for the token region, identity
        # rows (cos = 1, sin = 0) for the appended slots.
        cos_rot, sin_rot = self.rope(n_rotated)
        hd2 = self.head_dim // 2
        cos = torch.cat(
            [cos_rot, torch.ones(Tk - n_rotated, hd2, device=cos_rot.device)]
        )
        sin = torch.cat(
            [sin_rot, torch.zeros(Tk - n_rotated, hd2, device=sin_rot.device)]
        )
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        out = nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=kv_mask[:, None, None, :], dropout_p=self.dropout
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.embed_dim)
        return self.out_proj(out)


class SearchStepBlock(nn.Module):
    """One encoder block of a search pass: partial-RoPE self-attention plus
    an FFN, in B's pre-norm :class:`TransformerBlock` shape."""

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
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
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim, device=device, dtype=dtype),
            nn.Dropout(p=dropout),
        )

    def forward(
        self, x: Tensor, mask: Tensor, token_len: int
    ) -> Tensor:
        x = x + self.attn(x, x, mask, token_len)
        x = x + self.mlp(nn.functional.rms_norm(x, (x.size(-1),)))
        return x


class TokenFFN(nn.Module):
    """FFN-only block (no attention, no RoPE): position-wise Linear -> GELU
    -> Linear with a residual around an RMSNorm, matching B's block shape."""

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        dropout: float,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim, device=device, dtype=dtype),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.mlp(nn.functional.rms_norm(x, (x.size(-1),)))


class SearchStep(nn.Module):
    """One embed+search pass over the (possibly retrieval-augmented)
    sequence.

    Encodes the input sequence with ``n_layers`` :class:`SearchStepBlock`s
    (RoPE on the token region only -- appended retrieved slots stay
    unrotated and never displace token positions), then reduces the encoded
    sequence to ``n_vectors`` vectors: ``n_vectors`` learned latents
    cross-attend position-free (``nn.MultiheadAttention`` with a
    key-padding mask, residual + RMSNorm -- the embedder cross-read
    convention) and the result is L2-normalised, matching the query
    embedding contract of the base embedder.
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
        self.latents = nn.Parameter(
            torch.randn(n_vectors, embed_dim, device=device, dtype=dtype) * 0.02
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=dropout, batch_first=True,
            device=device, dtype=dtype,
        )
        self.norm = nn.RMSNorm(embed_dim, device=device, dtype=dtype)

    def forward(
        self, seq: Tensor, seq_mask: Tensor, token_len: int
    ) -> tuple[Tensor, Tensor]:
        """(B, S, D), (B, S) bool, token-region length -> ((B, S, D), (B, Nv, D)).

        Returns ``(encoded_seq, q)``: ``encoded_seq`` is the output of the
        ``n_layers`` blocks over the FULL input sequence (same shape as the
        input) -- the model takes its first ``token_len`` slots as the next
        step's token region, so the token region's updated state carries
        forward across steps. ``q`` is the latent cross-read of
        ``encoded_seq``, L2-normalised.

        The first ``token_len`` slots are the padded token region; slots
        after it are retrieved vectors appended by earlier steps. A row
        whose mask is entirely False would NaN under SDPA, so (defensively)
        its first slot is admitted -- inert, since every real batch has at
        least one token per example.
        """
        if (~seq_mask).all():
            seq_mask = seq_mask.clone()
            seq_mask[:, 0] = True
        for block in self.blocks:
            seq = block(seq, seq_mask, token_len)
        encoded_seq = seq
        latents = self.latents.unsqueeze(0).expand(seq.size(0), -1, -1)
        attn_out, _ = self.cross_attn(
            latents, seq, seq, key_padding_mask=~seq_mask, need_weights=False
        )
        q = self.norm(latents + attn_out)
        return encoded_seq, torch.nn.functional.normalize(q, dim=-1)


class MultiStepQueryEmbedder(AbstractQueryEmbedder):
    """Multi-step ("D") query embedder.

    Keeps the base embedder's token embedding table, then runs the
    multi-step search process: ``n_pre_ffn_layers`` FFN-only blocks refine
    the token embeddings (:meth:`embed_tokens`), and each of the
    ``n_search_steps`` :class:`SearchStep` modules encodes the current
    sequence and reduces it to ``n_search_vectors`` queries (:meth:`step`).
    The searches themselves live in the model's :class:`VectorRetriever` --
    the model drives the append loop between :meth:`step` calls. No RoPE
    beyond the token-region rotation inside the search passes.

    Note: the base class's latent/cross-read modules (``latents``,
    ``cross_attn``, ``norm``) are NOT used by this embedder -- the reduce
    step lives in each :class:`SearchStep`, which carries its own latents
    and cross-attention (one set per step). They remain registered (the
    inheritance contract shared with ``DeepQueryEmbedder``) but receive no
    gradients and stay at their init values.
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
        super().__init__(
            vocab_size, embed_dim, n_queries, n_heads, dropout, device, dtype,
        )
        self.n_pre_ffn_layers = n_pre_ffn_layers
        self.n_search_steps = n_search_steps
        self.n_search_layers = n_search_layers
        self.n_search_vectors = n_search_vectors
        # One position table for every step: rotation only ever covers the
        # token region (<= max_len slots); appended slots are identity rows.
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
                SearchStep(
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
        """Run search pass ``step_idx``: (B, S, D) -> ((B, S, D), (B, Nv, D)).

        Returns ``(encoded_seq, q)``; ``encoded_seq`` lets the model carry
        the token region's updated state (``encoded_seq[:, :token_len]``)
        into the next step, so token updates compound across steps.
        """
        return self.steps[step_idx](seq, seq_mask, token_len)


@component
class RetrievalForecastD(nn.Module, Model[RetrievalModelConfigD, TokenBatch, Output]):
    config = RetrievalModelConfigD

    def __init__(
        self,
        config: RetrievalModelConfigD,
        embedder: AbstractQueryEmbedder,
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
        self.embedder = embedder
        # Wiring guard, as in B/C: the multi-step shape is a single config
        # source, so an embedder built from a different config (or a base
        # embedder) fails loudly.
        if not isinstance(embedder, MultiStepQueryEmbedder):
            raise ValueError(
                "RetrievalForecastD requires a MultiStepQueryEmbedder; got "
                f"{type(embedder).__name__}"
            )
        for attr in (
            "n_pre_ffn_layers", "n_search_steps", "n_search_layers",
            "n_search_vectors",
        ):
            if getattr(embedder, attr) != getattr(config, attr):
                raise ValueError(
                    f"MultiStepQueryEmbedder {attr} ({getattr(embedder, attr)})"
                    f" != config {attr} ({getattr(config, attr)})"
                )
        self.retriever = VectorRetriever(
            db, config.top_k, store_search, device,
            dates=store_dates, delta_years=delta_years, dtype=dtype,
            candidate_strategy=config.candidate_strategy,
        )

        # Shared position table across both padded forecaster sequences
        # (identical to B; the search passes carry their own table inside
        # the embedder, sized max_len).
        rope_len = max(config.max_len, config.n_search_vectors * config.top_k)
        rope = RotaryEmbedding(
            config.embed_dim // config.n_heads, rope_len, config.rope_base, device
        )

        self.cross_attn = RoPEAttention(
            config.embed_dim, config.n_heads, config.dropout, rope, device, dtype
        )
        self.cross_norm = nn.RMSNorm(config.embed_dim, device=device, dtype=dtype)
        # (cross_attn/cross_norm are constructed for structural parity with
        # B, whose forward likewise does not call them; the interleaved
        # blocks below are the cross-attention path.)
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

        # Forecaster input: plain token embeddings, exactly as in B (the
        # pre-FFN prefix belongs to the query embedder's search process).
        token_emb = self.embedder.token_embed(batch.x)

        # Multi-step search process. The token region starts as the
        # pre-FFN'd token embeddings padded to max_len; its ENCODED state
        # carries forward across steps (step s's input token region is
        # step s-1's encoded token slots, so token updates compound), while
        # each step's selected vectors (n_search_vectors * top_k hard
        # picks, CLaRa ST forward) are appended in RAW form. Appended
        # slots are always valid.
        token_seq, token_mask = pad_to_length(
            self.embedder.embed_tokens(batch.x), batch.mask, cfg.max_len
        )
        token_len = token_seq.size(1)  # token region length (padded)
        seq, seq_mask = token_seq, token_mask
        appends: list[Tensor] = []
        retrieved: Tensor | None = None
        for s in range(cfg.n_search_steps):
            enc_seq, q = self.embedder.step(
                seq, seq_mask, token_len, s
            )  # (B, S, D), (B, Nv, D)
            retrieved = self.retriever(
                q, cfg.scale, batch.date, n_candidates=cfg.n_candidates,
                ids=batch.id,
            )  # (B, Nv, K, D)
            # Carry forward: the token region's encoded state becomes the
            # next step's token region (differentiable, no detach).
            token_seq = enc_seq[:, :token_len]
            if s < cfg.n_search_steps - 1:
                app = retrieved.reshape(B, -1, cfg.embed_dim)
                appends.append(app)
                seq = torch.cat([token_seq, *appends], dim=1)
                seq_mask = torch.cat(
                    [
                        token_mask,
                        torch.ones(
                            B, sum(a.size(1) for a in appends),
                            dtype=torch.bool, device=seq.device,
                        ),
                    ],
                    dim=1,
                )
        assert retrieved is not None  # n_search_steps >= 1

        # Final retrieved sequence (last step), consumed by the forecaster
        # exactly as in B.
        _, Nv, K, _ = retrieved.shape
        retrieved = retrieved.reshape(B, Nv * K, cfg.embed_dim)
        retrieved_mask = torch.ones(
            B, Nv * K, dtype=torch.bool, device=retrieved.device
        )

        # Pad the smaller sequence to the longer one (max_len vs Nv * K).
        seq_len = max(cfg.max_len, Nv * K)
        token_emb, batch_mask = pad_to_length(token_emb, batch.mask, seq_len)
        retrieved, retrieved_mask = pad_to_length(
            retrieved, retrieved_mask, seq_len
        )

        out = token_emb
        for layer in self.layers:
            out = layer(out, batch_mask, retrieved, retrieved_mask)

        # Attention pooling over real (unpadded) positions, as in B.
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
    cfg = RetrievalModelConfigD(
        n_heads=2, n_layers=2, vocab_size=100, embed_dim=16, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=4, top_k=3, n_candidates=10,
        max_len=10, n_pre_ffn_layers=1, n_search_steps=2, n_search_layers=2,
        n_search_vectors=4,
        # A crossing forecaster band, so the retrieved sequence is consumed
        # and the ST gradient reaches the embedder.
        forecaster_cross_every=2, forecaster_cross_after=0,
        forecaster_cross_until=None,
    )
    embedder = MultiStepQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.hidden_dim, cfg.dropout, cfg.n_pre_ffn_layers, cfg.n_search_steps,
        cfg.n_search_layers, cfg.n_search_vectors, cfg.max_len, device, dtype,
    )
    db = torch.randn(50, cfg.embed_dim)
    db_dates = torch.arange(50, dtype=torch.float32) * 100.0  # days since epoch
    model = RetrievalForecastD(
        cfg, embedder, db, device=device, dtype=dtype,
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
    out.logits.sum().backward()
    # Gradients reach every live embedder module: the pre-FFN prefix and
    # each step's latents/attention (the base class's unused latent/
    # cross-read modules are excluded -- see the class docstring).
    live = list(model.embedder.pre_ffn.parameters())
    for step in model.embedder.steps:
        live.extend(step.parameters())
    grads = [p.grad is not None for p in live]
    assert all(grads), grads
    # Delta filter respected: no selected row newer than cutoff.
    seq, seq_mask = pad_to_length(
        model.embedder.embed_tokens(x), mask, cfg.max_len
    )
    _, q = model.embedder.step(seq, seq_mask, cfg.max_len, 0)
    idx = model.retriever.search(q, cfg.n_candidates, batch.date).reshape(B, -1)
    cutoffs = batch.date - 365.25
    assert (db_dates[idx] <= cutoffs[:, None]).all()
    # And gradient reaches the embedder (all steps) through the ST path.
    out = model(batch)
    out.logits.sum().backward()
    for s, step in enumerate(model.embedder.steps):
        lat = step.latents
        assert lat.grad is not None and bool(torch.isfinite(lat.grad).all()), s
    print("ok D", out.logits.shape, "steps:", cfg.n_search_steps)
