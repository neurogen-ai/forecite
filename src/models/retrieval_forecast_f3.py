"""Retrieval-forecast model, deep-FFN-over-own-embedding ("F3") baseline.

The BASIC non-transformer baseline of the family: a deep residual FFN
applied DIRECTLY to the example's precomputed abstract embedding, which the
DATALOADER delivers as part of the batch
(:class:`~data.datasets.types.EmbeddingBatch`, produced by
:class:`~data.datasets.retrieval_dataset.EmbeddingDataset`). There is NO
model-side embedding logic at all:

- NO embedding lookup table -- F/F2's ``OwnEmbeddingLookup`` (and the whole
  id -> embedding gather) is gone; the embedding arrives per row in the
  batch, exactly like the token ids arrive in a ``TokenBatch``.
- NO retrieval, NO vector store, NO query embedder -- the model never sees
  the corpus or the batch ids for search purposes.
- NO token sequence, NO RoPE, NO transformer blocks -- ``batch`` carries no
  token ids and the model has no ``token_embed`` (contrast F/F2's plain
  token trunk).
- NO attention ANYWHERE -- not even the family's :class:`HeadScorer`
  attention-pooling head. The output is a plain linear read-out of the
  residual stream, so every trainable parameter lives in the FFN blocks or
  the final head.

The whole model is:

1. ``x = batch.emb`` -- the ``(B, D)`` precomputed embedding, the same
   signal the retrieval variants search the corpus with, here consumed by
   plain feed-forward depth.
2. ``n_ffn_layers`` residual pre-norm FFN blocks: ``x = x +
   mlp(rms_norm(x))`` with the family's FFN shape
   (``Linear -> GELU -> Linear -> Dropout``). No attention inside or
   between blocks; slot-wise per example.
3. Final ``rms_norm`` on the residual stream, then one
   ``nn.Linear(embed_dim, n_out)`` -> logits ``(B, 1)``.

Benchmark role: F3 isolates "how far does the paper's own dense vector get
you with depth alone" -- no token text, no corpus interaction, no
attention. Against F (depth-matched token trunk, no retrieval) and F2/E2
(retrieval + cross-attention) it separates the contribution of the
precomputed embedding itself from everything the transformer machinery and
the retrieval pipeline add.

Target: binary threshold on citation count; output is logits only, consumed
by ``BinaryCrossEntropyLoss`` / ``ClassificationStrategy``.
"""

import torch
import torch.nn as nn
from data.datasets.types import EmbeddingBatch
from pydantic import BaseModel, PositiveInt
from torch import Tensor

from utils import component

from .protocols import Model
from .retrieval_forecast_b import Output


class RetrievalModelConfigF3(BaseModel):
    """Config for the deep-FFN-over-embedding ("F3") baseline.

    Deliberately minimal: only the FFN stack and head geometry. No
    ``n_heads``/``max_len``/``vocab_size``/``rope_base`` (no tokens, no
    attention, no positions) and no retrieval fields (no
    ``n_neighbors``/``top_k``/``n_candidates``/``delta_years`` -- the model
    consumes no corpus and no dates). ``embed_dim`` must equal the dataset's
    embedding column dim; enforced against the first batch at forward time
    and against the constructor's own expectations here.
    """

    embed_dim: PositiveInt  # must match the embedding column dim
    n_ffn_layers: PositiveInt
    hidden_dim: PositiveInt
    n_out: PositiveInt
    dropout: float


@component
class RetrievalForecastF3(
    nn.Module, Model[RetrievalModelConfigF3, EmbeddingBatch, Output]
):
    """Deep residual FFN over the precomputed embedding; no attention."""

    config = RetrievalModelConfigF3

    def __init__(
        self,
        config: RetrievalModelConfigF3,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        device = torch.device(device)
        self.config = config
        # One residual pre-norm FFN block per layer; the mlp shape matches
        # the family's transformer blocks exactly (Linear -> GELU -> Linear
        # -> Dropout) -- only the attention sub-layers are absent.
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(
                        config.embed_dim, config.hidden_dim,
                        device=device, dtype=dtype,
                    ),
                    nn.GELU(),
                    nn.Linear(
                        config.hidden_dim, config.embed_dim,
                        device=device, dtype=dtype,
                    ),
                    nn.Dropout(p=config.dropout),
                )
                for _ in range(config.n_ffn_layers)
            ]
        )
        # Plain linear read-out of the residual stream (no HeadScorer, no
        # attention pooling -- F3 has no attention anywhere).
        self.head = nn.Linear(
            config.embed_dim, config.n_out, device=device, dtype=dtype
        )

    def forward(self, batch: EmbeddingBatch) -> Output:
        if batch.emb.size(-1) != self.config.embed_dim:
            raise ValueError(
                f"Batch embedding dim {batch.emb.size(-1)} != model "
                f"embed_dim {self.config.embed_dim}; the dataset's "
                "embedding column and RetrievalModelConfigF3.embed_dim "
                "must match"
            )
        x: Tensor = batch.emb
        for block in self.blocks:
            x = x + block(nn.functional.rms_norm(x, (x.size(-1),)))
        x = nn.functional.rms_norm(x, (x.size(-1),))
        logits = self.head(x)  # (B, n_out)
        return Output(logits=logits)


if __name__ == "__main__":
    torch.manual_seed(0)
    device, dtype = torch.device("cpu"), torch.float32
    cfg = RetrievalModelConfigF3(
        embed_dim=16, n_ffn_layers=4, hidden_dim=32, n_out=1, dropout=0.1,
    )
    model = RetrievalForecastF3(cfg, device=device, dtype=dtype)

    B = 4
    emb = torch.randn(B, cfg.embed_dim)
    batch = EmbeddingBatch(
        id=torch.arange(B), emb=emb, y=torch.rand(B, 1).round(), weight=None,
    )
    out = model(batch)
    assert out.logits.shape == (B, 1), out.logits.shape
    out.logits.sum().backward()
    missing = [
        name for name, p in model.named_parameters()
        if p.grad is None or not bool(torch.isfinite(p.grad).all())
    ]
    assert not missing, f"parameters without finite grads: {missing}"

    # Zero-init the second linear of every block's mlp -> every block is an
    # exact identity, so the output is the linear read-out of the INPUT.
    with torch.no_grad():
        for block in model.blocks:
            block[2].weight.zero_()
            block[2].bias.zero_()
        expected = model.head(
            nn.functional.rms_norm(emb, (emb.size(-1),))
        )
    model.eval()  # dropout off for the identity check
    assert torch.allclose(model(batch).logits, expected, atol=1e-6)

    # Depth matters: same seed, n_ffn_layers=1 vs 4 give different logits.
    torch.manual_seed(1)
    m1 = RetrievalForecastF3(
        RetrievalModelConfigF3(
            embed_dim=16, n_ffn_layers=1, hidden_dim=32, n_out=1, dropout=0.0,
        ), device=device, dtype=dtype,
    )
    torch.manual_seed(1)
    m4 = RetrievalForecastF3(
        RetrievalModelConfigF3(
            embed_dim=16, n_ffn_layers=4, hidden_dim=32, n_out=1, dropout=0.0,
        ), device=device, dtype=dtype,
    )
    # First blocks identical by construction (same seed); extra depth must
    # still change the output.
    with torch.no_grad():
        m4.blocks[0].load_state_dict(m1.blocks[0].state_dict())
        m4.head.load_state_dict(m1.head.state_dict())
    m1.eval(); m4.eval()
    assert not torch.allclose(m1(batch).logits, m4(batch).logits, atol=1e-6)

    # Dim mismatch fails loudly.
    try:
        model(EmbeddingBatch(
            id=batch.id, emb=torch.randn(B, cfg.embed_dim + 1),
            y=batch.y, weight=None,
        ))
        raise SystemExit("expected dim-mismatch ValueError")
    except ValueError as e:
        assert "must match" in str(e)

    print("ok F3", out.logits.shape)
