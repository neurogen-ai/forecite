from typing import Literal, NamedTuple

import torch
import torch.nn as nn
from neurogen.data.datasets.types import TokenBatch
from pydantic import BaseModel, PositiveFloat, PositiveInt
from torch import Tensor

from neurogen.utils import component

from .protocols import Model
from .attention import RoPE, RoPEAttention


class ModelConfig(BaseModel):
    n_heads: int
    n_layers: PositiveInt
    vocab_size: PositiveInt
    embed_dim: PositiveInt
    hidden_dim: PositiveInt
    n_out: PositiveInt
    dropout: float
    max_len: PositiveInt = 4096


class Output(NamedTuple):
    """Logits only. Probabilities are derived by consumers (sigmoid)."""

    logits: Tensor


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
        max_len: PositiveInt,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.device = device
        self.dtype = dtype

        self.attn = RoPEAttention(
            d_model=embed_dim,
            n_heads=n_heads,
            dropout=dropout,
            rope=RoPE(
                head_dim=embed_dim // n_heads,
                max_len=max_len,
                scale=10_000.0,
                device=device,
            ),
            bias=True,
            device=device,
            dtype=dtype,
        )
        self.mlp = MLP(embed_dim, hidden_dim, dropout, device, dtype)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        x = x + self.attn(nn.functional.rms_norm(x, (x.size(-1),)), mask)

        x = x + self.mlp(
            nn.functional.rms_norm(x, (x.size(-1),)),
        )

        return x


@component
class TransformerClass(nn.Module, Model[ModelConfig, TokenBatch, Output]):
    config = ModelConfig

    def __init__(self, config: ModelConfig, device: torch.device, dtype: torch.dtype):
        super().__init__()
        self.config = config
        self.device = device
        self.dtype = dtype
        self.embed = nn.Embedding(
            config.vocab_size, config.embed_dim, device=device, dtype=dtype
        )

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    config.embed_dim,
                    config.hidden_dim,
                    config.n_heads,
                    config.dropout,
                    config.max_len,
                    device,
                    dtype,
                )
                for _ in range(config.n_layers)
            ]
        )

        self.head_scorer = RoPEAttention(
            d_model=config.embed_dim,
            n_heads=config.n_heads,
            dropout=config.dropout,
            rope=RoPE(
                head_dim=config.embed_dim // config.n_heads,
                max_len=config.max_len,
                scale=10_000.0,
                device=device,
            ),
            bias=True,
            device=device,
            dtype=dtype,
            n_out=1,
        )
        self.head = nn.Linear(config.embed_dim, config.n_out, device=device, dtype=dtype)

    def forward(self, batch: TokenBatch) -> Output:

        embeddings = self.embed(batch.x)
        B, T, C = embeddings.shape

        out = embeddings
        for layer in self.layers:
            out = layer(out, batch.mask)

        mask = batch.mask.unsqueeze(-1)
        out = nn.functional.rms_norm(out, (out.size(-1),))
        raw_scores = self.head_scorer(out, batch.mask)
        masked_scores = raw_scores.masked_fill(mask == 0, float('-inf'))        
        scores = torch.nn.functional.softmax(masked_scores, dim=1)

        # Logits only: sigmoid belongs to the loss/tracker, not the forward
        # pass (sub-plan 1.4.3).
        logits = torch.sum(self.head(out) * scores, dim=1)
        return Output(logits=logits)


if __name__ == "__main__":
    test_val = 0
    if test_val == 0:
        config = ModelConfig(
            n_heads=1,
            n_layers=8,
            vocab_size=201_088,
            embed_dim=32,
            hidden_dim=32*4,
            n_out=1,
            dropout=0.0,
        )
        model = TransformerClass(config, "cpu", torch.float32)

        count = 0
        embedding_params = 0
        for name, module in model.named_modules():
            if isinstance(module, nn.Embedding):
                for param in module.parameters(recurse=False):
                    embedding_params += param.numel()
            
                continue  # Skip embedding layers
            
            # Count parameters in non-embedding modules
            for param in module.parameters(recurse=False):
                count += param.numel()

        print(f'N Parameters: {count:,}')
        print(f'N embed params: {embedding_params:,}')
        print(f'total: {count + embedding_params:,}')
        print(sum(p.numel() for p in model.parameters()))

    if test_val == 1:
        torch.manual_seed(2026)
        test_embed = (torch.rand(2, 3, 2) * 10).long()
        test_scores = (torch.rand(2, 3) * 10).long()
        test_mask = (torch.rand(2, 3, 3) * 10).long()

        _, test_inds = torch.topk(test_scores, dim=1, k=2)
        print(test_mask)
        print(test_mask.shape)
        print(test_inds)
        print(test_inds.shape)
        test_gather = torch.gather(
            test_mask, dim=1, index=test_inds.unsqueeze(-1).expand(-1, -1, 3)
        )
        print(test_gather)

    if test_val == 3:
        config = ModelConfig(
            model_name="test",
            outer_heads=2,
            top_k=[4, 1],
            selector_heads=[3, 3],
            process_heads=[3, 3],
            n_layers=2,
            vocab_size=4,
            embed_dim=3,
            hidden_dim=10,
            n_out=5,
        )
        model = H_ATTN(config, "cpu", torch.float32)
        input = torch.ones(7, 5)
        mask = torch.ones(7, 5, 5)
        out = model(input.long(), mask)
        print(out.shape)
