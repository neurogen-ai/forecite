"""Retrieval-forecast model, no-retrieval ("F") ablation variant.

The no-retrieval control for the multi-step-search family (B/D/E): the
query embedder, the vector retriever and ALL cross-attention into a
retrieved sequence are removed. What remains is exactly the shared
forecaster stack driven as a plain RoPE transformer:

1. Token ids embed into a ``(B, max_len, D)`` sequence (one shared
   ``nn.Embedding`` table -- no learned latents, no pre-FFN prefix, no
   search blocks).
2. Optionally (config ``own_embedding``), each example's OWN precomputed
   abstract embedding -- the same vector-column value the retrieval
   variants can search for -- is injected into the token sequence:
   - ``"append"``: the unit-norm own embedding is appended as ONE extra
     sequence slot after the padded token region (mask-True; it attends
     to every real token and is attended by them; it receives the RoPE
     position directly after the token region and never displaces any
     token position). This gives the forecaster the same "one dense
     summary vector of the paper itself" signal the retrieval variants
     get from corpus neighbours, WITHOUT any retrieval.
   - ``"add"``: the unit-norm own embedding is broadcast-added
     element-wise onto every token embedding (a global bias vector per
     example) instead of occupying its own slot.
   - ``"none"``: pure token-sequence baseline (the "A-design" ablation:
   the whole retrieval-side parameter budget is spent on forecaster
   depth instead).
3. ``n_layers`` plain self-attention + FFN blocks (B's
   :class:`TransformerBlock` shape, full RoPE), then the shared
   attention-pooling head.

Benchmark role: F is the parameter-matched no-retrieval anchor. With
``own_embedding="none"`` and ``n_layers`` sized so the non-embedding
parameter count matches E's (forecaster + search machinery), E vs F
isolates "retrieval vs the same parameters spent on forecast depth".
``own_embedding="append"`` additionally grants the model query-free
access to the paper's own embedding (no corpus interaction at all), so
the F(append) - F(none) gap measures what the paper's own dense vector
is worth on its own, independent of neighbours.

The example's own embedding comes from an id-aligned lookup table built
in the experiment file (a :class:`~data.datasets.retrieval_dataset.
VectorStoreDataset` over the examples' own filter with ``id_col`` set);
the model gathers rows by ``TokenBatch.id`` at forward time and fails
loudly on an id that is missing from the table.

Target: binary threshold on citation count; output is logits only, consumed
by ``BinaryCrossEntropyLoss`` / ``ClassificationStrategy``.
"""

from typing import Literal

import torch
import torch.nn as nn
from data.datasets.types import TokenBatch
from pydantic import BaseModel, PositiveFloat, PositiveInt
from torch import Tensor

from utils import component

from .protocols import Model
from .retrieval_forecast_b import (
    HeadScorer,
    Output,
    RotaryEmbedding,
    TransformerBlock,
)


class RetrievalModelConfigF(BaseModel):
    """Config for the no-retrieval ("F") ablation variant.

    Deliberately NOT a subclass of :class:`RetrievalModelConfigB`: every
    retrieval field (``n_queries``, ``top_k``, ``n_candidates``,
    ``candidate_strategy``, the cross-attention schedules) is meaningless
    here, and carrying them would invite accidental "comparisons" against
    values that no longer exist. Only the shared forecaster/trunk fields
    remain.
    """

    n_heads: int
    n_layers: PositiveInt
    vocab_size: PositiveInt
    embed_dim: PositiveInt
    hidden_dim: PositiveInt
    n_out: PositiveInt
    dropout: float
    max_len: PositiveInt
    rope_base: PositiveFloat = 10_000.0
    # How the example's own abstract embedding enters the token sequence
    # (see module docstring): "none" = pure token baseline, "append" = one
    # extra sequence slot, "add" = broadcast-added onto every token.
    own_embedding: Literal["none", "append", "add"] = "none"


class OwnEmbeddingLookup(nn.Module):
    """Id-aligned lookup table for the examples' own precomputed embeddings.

    Wraps two row-aligned buffers -- sorted example ids and their
    (optionally L2-normalised) embedding vectors -- and maps a batch's
    ``TokenBatch.id`` values to embedding rows via ``searchsorted``. All
    state is data (buffers, no parameters): the own embedding is a
    precomputed input exactly like the retrieval family's vector database,
    never a trained quantity.
    """

    def __init__(
        self,
        ids: Tensor,
        embeddings: Tensor,
        device: torch.device,
        dtype: torch.dtype,
        normalize: bool = True,
    ):
        super().__init__()
        if ids.dim() != 1 or embeddings.dim() != 2:
            raise ValueError(
                f"OwnEmbeddingLookup expects ids (M,) and embeddings (M, D); "
                f"got {tuple(ids.shape)} and {tuple(embeddings.shape)}"
            )
        if ids.size(0) != embeddings.size(0):
            raise ValueError(
                f"ids ({ids.size(0)}) and embeddings ({embeddings.size(0)}) "
                "are not row-aligned"
            )
        keys = ids.reshape(-1).to(torch.int64).to(device)
        values = embeddings.to(device=device)
        if normalize:
            values = nn.functional.normalize(values.float(), dim=-1)
        values = values.to(dtype)
        # Sort by id once so forward is a searchsorted gather; reject
        # duplicate ids (the lookup must be a function of the id).
        order = torch.argsort(keys)
        keys = keys[order]
        values = values[order]
        if keys.size(0) > 1 and bool((torch.diff(keys) == 0).any()):
            raise ValueError(
                "OwnEmbeddingLookup: duplicate example ids in the "
                "own-embedding table; the id -> embedding map would be "
                "ambiguous"
            )
        self.register_buffer("keys", keys, persistent=False)
        self.register_buffer("values", values, persistent=False)

    def forward(self, batch_ids: Tensor) -> Tensor:
        """(B,) example ids -> (B, D) own embeddings (exact-match gather)."""
        q = batch_ids.reshape(-1).to(torch.int64).to(self.keys.device)
        pos = torch.searchsorted(self.keys, q)
        in_bounds = pos < self.keys.size(0)
        safe_pos = torch.where(in_bounds, pos, 0)
        matched = self.keys[safe_pos] == q
        if not bool(matched.all()):
            missing = q[~matched]
            raise ValueError(
                f"OwnEmbeddingLookup: {int((~matched).sum())} of "
                f"{q.numel()} batch ids are missing from the own-embedding "
                f"table (first few: {missing[:5].tolist()}); the example "
                "datasets and the own-embedding store must cover the same "
                "rows (an example with a null embedding column is dropped "
                "from the store but not from the token datasets)"
            )
        return self.values[safe_pos]


@component
class RetrievalForecastF(
    nn.Module, Model[RetrievalModelConfigF, TokenBatch, Output]
):
    """No-retrieval forecaster with optional own-embedding injection."""

    config = RetrievalModelConfigF

    def __init__(
        self,
        config: RetrievalModelConfigF,
        own_ids: Tensor | None = None,
        own_embeddings: Tensor | None = None,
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
            self.own_embedding_lookup = OwnEmbeddingLookup(
                own_ids, own_embeddings, device, dtype
            )
        # One extra RoPE position for the appended own-embedding slot (kept
        # unconditional so the table is valid in every mode).
        self.rope = RotaryEmbedding(
            config.embed_dim // config.n_heads,
            config.max_len + 1,
            config.rope_base,
            device,
        )
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    config.embed_dim,
                    config.hidden_dim,
                    config.n_heads,
                    config.dropout,
                    self.rope,
                    device,
                    dtype,
                )
                for _ in range(config.n_layers)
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

        if cfg.own_embedding != "none":
            own = self.own_embedding_lookup(batch.id)  # (B, D), unit norm
            if cfg.own_embedding == "add":
                # Broadcast-add onto every token slot (pads included; pads
                # are masked out of every attention and the pooled head, so
                # their values stay inert).
                token_emb = token_emb + own[:, None, :]
            else:  # "append": one extra slot after the padded token region.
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

        for layer in self.layers:
            token_emb = layer(token_emb, batch_mask)

        # Attention pooling over real (unpadded) positions, as in B/E.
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
    cfg = RetrievalModelConfigF(
        n_heads=2, n_layers=2, vocab_size=100, embed_dim=D, hidden_dim=32,
        n_out=1, dropout=0.0, max_len=10, own_embedding="append",
    )
    own_ids = torch.arange(M)
    own_emb = torch.randn(M, D)
    model = RetrievalForecastF(
        cfg, own_ids=own_ids, own_embeddings=own_emb,
        device=device, dtype=dtype,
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
    grads = [p.grad is not None for p in model.parameters()]
    assert all(grads), grads

    # The appended slot carries the (normalised) own embedding of each id.
    with torch.no_grad():
        own = model.own_embedding_lookup(batch.id)
        assert torch.allclose(
            own, nn.functional.normalize(own_emb[:B], dim=-1)
        ), "own-embedding gather mismatch"
        assert own.size() == (B, D)

    # The appended slot extends the sequence by exactly one position.
    assert model.token_embed(batch.x).size(1) == cfg.max_len

    # Missing ids fail loudly.
    bad = TokenBatch(
        id=torch.tensor([M + 1, 0, 1, 2]), x=x, y=batch.y, mask=mask,
        weight=None, date=batch.date,
    )
    try:
        model(bad)
        raise SystemExit("expected missing-id ValueError")
    except ValueError as e:
        assert "missing from the own-embedding table" in str(e)

    # "add" mode and the pure "none" baseline both run and backprop.
    for mode in ("add", "none"):
        cfg_m = RetrievalModelConfigF(
            n_heads=2, n_layers=2, vocab_size=100, embed_dim=D, hidden_dim=32,
            n_out=1, dropout=0.0, max_len=10, own_embedding=mode,
        )
        m = RetrievalForecastF(
            cfg_m,
            own_ids=own_ids if mode != "none" else None,
            own_embeddings=own_emb if mode != "none" else None,
            device=device, dtype=dtype,
        )
        out_m = m(batch)
        out_m.logits.sum().backward()
        assert out_m.logits.shape == (B, 1)
    # "none" mode without tables constructs and the lookup attr is absent.
    cfg_none = RetrievalModelConfigF(
        n_heads=2, n_layers=2, vocab_size=100, embed_dim=D, hidden_dim=32,
        n_out=1, dropout=0.0, max_len=10, own_embedding="none",
    )
    m_none = RetrievalForecastF(cfg_none, device=device, dtype=dtype)
    assert not hasattr(m_none, "own_embedding_lookup")
    print("ok F", out.logits.shape)
