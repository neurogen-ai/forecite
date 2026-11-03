"""Transformer classifier over a PRECOMPUTED embedded sequence.

This is the embedding-free sibling of :class:`~models.transformerClass.TransformerClass`.
The batch arrives as an ``(B, T, D)`` float sequence of already embedded
token vectors (:class:`~data.datasets.types.EmbeddedSequenceBatch`) and the
model goes straight into the transformer trunk -- there is NO
``nn.Embedding`` lookup table and therefore no ``vocab_size`` anywhere in the
config or the experiment. Everything else (the pre-norm RMSNorm blocks, the
attention-pooling head scorer, the masked softmax read-out, logits-only
output) is identical to :class:`TransformerClass`, so the two are directly
comparable: same depth/width/heads, one with a learned embedding table and
one consuming the upstream embedder's vectors.

The target remains a binary classification target; output is logits only,
consumed by ``BinaryCrossEntropyLoss`` / ``ClassificationStrategy``.
"""

from typing import Literal, NamedTuple

import torch
import torch.nn as nn
from data.datasets.types import EmbeddedSequenceBatch
from pydantic import BaseModel, PositiveFloat, PositiveInt
from torch import Tensor

from utils import component

from .protocols import Model


class ModelConfig(BaseModel):
    """Embedding-free transformer config.

    Compared with :class:`~models.transformerClass.ModelConfig` the
    ``vocab_size`` field is gone; ``embed_dim`` is now the width of the
    incoming embedded sequence and must match the dataset's ``embed_dim``.
    """

    n_heads: int
    n_layers: PositiveInt
    embed_dim: PositiveInt
    hidden_dim: PositiveInt
    n_out: PositiveInt
    dropout: float


class Output(NamedTuple):
    """Logits only. Probabilities are derived by consumers (sigmoid)."""

    logits: Tensor


class MultiHeadSelfAttn(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        n_out: int,
        dropout: float,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        assert embed_dim % n_heads == 0, "Embed dim must split evenly across n heads"
        self.embed_dim: int = embed_dim
        self.n_heads: int = n_heads
        self.dropout: float = dropout
        self.head_dim: int = embed_dim // n_heads
        self.QKV_proj: nn.Linear = nn.Linear(
            embed_dim, embed_dim * 3, device=device, dtype=dtype
        )
        self.out_proj: nn.Linear = nn.Linear(
            embed_dim, n_out, device=device, dtype=dtype
        )

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        B, T, C = x.shape
        qkv: Tensor = self.QKV_proj.forward(x)
        q, k, v = torch.split(qkv, self.embed_dim, dim=2)
        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # mask is (B, T) key-padding; broadcast to (B, 1, 1, T) for SDPA.
        out = nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask[:, None, None, :], dropout_p=self.dropout
        )

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj.forward(out)
        return out


class MLP(nn.Module):
    def __init__(
        self,
        embed_dim: PositiveInt,
        hidden_dim: PositiveInt,
        dropout: PositiveFloat | Literal[0],
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.mlp: nn.Sequential = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim, device=device, dtype=dtype),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim: PositiveInt,
        hidden_dim: PositiveInt,
        n_heads: PositiveInt,
        dropout: PositiveFloat | Literal[0],
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.device = device
        self.dtype = dtype

        self.attn = MultiHeadSelfAttn(
            embed_dim, n_heads, embed_dim, dropout, device, dtype
        )
        self.mlp = MLP(embed_dim, hidden_dim, dropout, device, dtype)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        B, T, C = x.shape
        x = x + self.attn(nn.functional.rms_norm(x, (x.size(-1),)), mask)

        x = x + self.mlp(
            nn.functional.rms_norm(x, (x.size(-1),)),
        )

        return x


@component
class EmbeddedTransformerClass(
    nn.Module, Model[ModelConfig, EmbeddedSequenceBatch, Output]
):
    config = ModelConfig

    def __init__(self, config: ModelConfig, device: torch.device, dtype: torch.dtype):
        super().__init__()
        self.config = config
        self.device = device
        self.dtype = dtype

        # No nn.Embedding: batch.x is already (B, T, embed_dim) floats.
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    config.embed_dim,
                    config.hidden_dim,
                    config.n_heads,
                    config.dropout,
                    device,
                    dtype,
                )
                for _ in range(config.n_layers)
            ]
        )

        self.head_scorer = MultiHeadSelfAttn(
            config.embed_dim,
            config.n_heads,
            1,
            dropout=config.dropout,
            device=device,
            dtype=dtype,
        )
        self.head = nn.Linear(config.embed_dim, config.n_out, device=device, dtype=dtype)

    def forward(self, batch: EmbeddedSequenceBatch) -> Output:
        embeddings = batch.x
        if embeddings.dim() != 3:
            raise ValueError(
                "EmbeddedTransformerClass expects batch.x as a (B, T, D) "
                f"embedded sequence, got shape {tuple(embeddings.shape)}"
            )
        if embeddings.size(-1) != self.config.embed_dim:
            raise ValueError(
                f"batch.x last dim {embeddings.size(-1)} does not match "
                f"embed_dim {self.config.embed_dim}"
            )

        out = embeddings
        for layer in self.layers:
            out = layer(out, batch.mask)

        mask = batch.mask.unsqueeze(-1)
        out = nn.functional.rms_norm(out, (out.size(-1),))
        raw_scores = self.head_scorer(out, batch.mask)
        masked_scores = raw_scores.masked_fill(mask == 0, float("-inf"))
        scores = torch.nn.functional.softmax(masked_scores, dim=1)

        # Logits only: sigmoid belongs to the loss/tracker, not the forward
        # pass (sub-plan 1.4.3).
        logits = torch.sum(self.head(out) * scores, dim=1)
        return Output(logits=logits)


if __name__ == "__main__":
    config = ModelConfig(
        n_heads=4,
        n_layers=2,
        embed_dim=32,
        hidden_dim=32 * 4,
        n_out=1,
        dropout=0.0,
    )
    model = EmbeddedTransformerClass(config, torch.device("cpu"), torch.float32)

    count = 0
    for module in model.modules():
        for param in module.parameters(recurse=False):
            count += param.numel()

    print(f"N Parameters: {count:,}")
    print(sum(p.numel() for p in model.parameters()))

    x = torch.randn(2, 5, 32)
    mask = torch.ones(2, 5, dtype=torch.bool)
    out = model(EmbeddedSequenceBatch(id=torch.zeros(2), x=x, y=torch.zeros(2, 1), mask=mask))
    print(out.logits.shape)
