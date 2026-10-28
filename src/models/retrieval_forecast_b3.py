import torch
import torch.nn.functional as F
import torch.nn as nn
from pydantic import BaseModel, PositiveInt, NonNegativeInt, PositiveFloat
from typing import Literal
from data.datasets.types import TokenBatch
from torch import Tensor

from utils import component
from .retrieval_forecast import Output
from .protocols import Model
from .vector_retriever import VectorRetriever

class RetrievalForecastConfigB3(BaseModel):
    n_heads: int
    n_layers: PositiveInt
    n_query_vectors: PositiveInt# N: latent query embeddings per paper
    retrieve_layers: list[NonNegativeInt]
    vocab_size: PositiveInt
    d_model: PositiveInt
    d_hidden: PositiveInt
    bias: bool
    n_out: PositiveInt
    dropout: float
    top_k: PositiveInt  # vectors selected per query (CLaRa k)
    n_candidates: PositiveInt = 32  # stage-1 pool size (CLaRa D; paper: 20)
    max_len: PositiveInt  # padded token length of the target sequence
    scale: PositiveFloat = 0.07  # CLaRa temperature tau (scores / max(tau, eps))
    # Stage-1 pool selection strategy (v2.4.0 proposal, AD2): "nearest" is
    # exactly the pre-2.4 exact masked top-k; "random" is a seeded
    # Gumbel-perturbed top-k over the eligible rows; "mixed" is one pool of
    # nearest majority + Gumbel-random minority at MIXED_RANDOM_RATIO.
    candidate_strategy: Literal["nearest", "random", "mixed"] = "nearest"
    # Gumbel smoothing temperature for the random/mixed perturbation (AD3,
    # v2.5.0 F7): sampling scores are (scores / gumbel_tau) + gumbel. 1.0
    # preserves the cosine-proportional weighting; larger values smooth
    # toward uniform (tau -> 0 would sharpen to nearest). Named gumbel_tau,
    # not bare tau: the CLaRa temperature ``scale`` occupies that name.
    gumbel_tau: PositiveFloat = 1.0
    #model_config: ConfigDict = ConfigDict(arbitrary_types_allowed=True)

class FFN(nn.Module):
    def __init__(self, d_model: int, d_hidden: int, dropout: float, device, dtype, d_out: int|None=None):
        super().__init__()
        self.d_out: int = d_model
        if d_out is not None:
            self.d_out = d_out
        self.ffn = nn.Sequential(*[
            nn.Linear(d_model, d_hidden, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(d_hidden, self.d_out, device=device, dtype=dtype),
            nn.Dropout(p=dropout),
        ])
    def forward(self, x: Tensor) -> Tensor:
        return x + self.ffn(x)


class QueryGenerator(nn.Module):
    def __init__(
        self,
        n_search_vectors: int,
        d_model: int,
        d_hidden: int,
        n_heads: int,
        dropout: float,
        device,
        dtype,
    ):
        super().__init__()
        self.n_search_vectors = n_search_vectors
        self.search_transforms = nn.ModuleList([
            nn.Linear(d_model, d_model, device=device, dtype=dtype)
            for _ in range(n_search_vectors)
        ])
    def forward(self, x: Tensor) -> Tensor:
        transform_store = []
        for i in range(self.n_search_vectors):
            transform_store.append(
                self.search_transforms[i](x)
            )
        out = torch.cat(transform_store, dim=1) # B, C, n_search_vectors
        return out

class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        n_heads: int,
        dropout: float,
        bias: bool,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_model = d_model
        self.qkv_proj = nn.Linear(d_model, d_model*3, device=device, dtype=dtype, bias=bias)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads,dropout, bias, batch_first=True, device=device, dtype=dtype,
        )
        self.ffn = FFN(
            d_model, d_hidden, dropout, device=device, dtype=dtype,
        )

    def forward(self, x: Tensor, mask: Tensor|None=None) -> Tensor:
        B, T, C = x.shape
        qkv: Tensor = self.qkv_proj.forward(x)
        q, k, v = torch.split(qkv, self.d_model, dim=2)
        x = x + self.attn.forward(q, k, v, attn_mask=mask)[0]
        x = self.ffn(nn.functional.rms_norm(x, (x.size(-1),)))
        return x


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

class CrossTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        n_heads: int,
        dropout: float,
        bias: bool,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_model = d_model
        self.attn_scale: float = 1 / self.head_dim
        self.qv_proj = nn.Linear(d_model, d_model*2, device=device, dtype=dtype, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, device=device, dtype=dtype, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, device=device, dtype=dtype, bias=bias)

        self.ffn = FFN(
            d_model, d_hidden, dropout, device=device, dtype=dtype,
        )
    def forward(self, x: Tensor, latent: Tensor, mask: Tensor|None=None) -> Tensor:
        B, T_x, C = x.shape

        T_latent = latent.size(1)
        _x = x
        _latent = latent

        if mask is not None:
           raise TypeError('Not implemented yet')

        kv: Tensor = self.qv_proj.forward(_latent)
        k, v = torch.split(kv, self.d_model, dim=2)
        q: Tensor = self.k_proj.forward(_x)

        q = q.reshape(B, T_x, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T_latent, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T_latent, self.n_heads, self.head_dim).transpose(1, 2)
        #print(q.shape, k.shape, v.shape)
        scores = F.softmax(
            (q @ k.transpose(-2, -1)) * self.attn_scale,
            dim=-1)
        #print(scores.shape, v.shape)
        attn = scores @ v
        #print(attn.shape, x.shape)

        attn = attn.transpose(1, 2).contiguous().view(B, T_x, C)
        #print(attn.shape, x.shape)
        attn = self.out_proj.forward(attn)

        x = x + attn
        x = self.ffn(nn.functional.rms_norm(x, (x.size(-1),)))
        return x

class ScorePoolReduce(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        n_heads: int,
        n_out: int,
        dropout: float,
        bias: bool,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_model = d_model
        self.attn_scale: float = 1 / self.head_dim

        self.q_proj = nn.Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = nn.Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = nn.Linear(d_model, d_model, device=device, dtype=dtype)

        self.score_proj = nn.Linear(d_model, n_out, device=device, dtype=dtype, bias=bias)

    def forward(self, x: Tensor, mask: Tensor|None=None) -> Tensor:
        B, T, C = x.shape

        if mask is not None:
           raise TypeError('Not implemented yet')

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = F.softmax(
            (q @ k.transpose(-2, -1)) * self.attn_scale,
            dim=-1)
        attn = scores @ v

        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        pool_scores = self.score_proj.forward(attn) # B, T, N

        out = x.transpose(-2, -1) @ pool_scores # B, C, T @ B, T, N -> B, C, N
        out = out.transpose(-2, -1) # B, N, C

        return out

@component
class RetrievalForecastB3(nn.Module, Model[RetrievalForecastConfigB3, TokenBatch, Output]):
    def __init__(self,
        cfg: RetrievalForecastConfigB3,
        db: Tensor,
        store_dates: Tensor | None,
        delta_years,
        device,
        dtype,
    ):
        super().__init__()
        self.cfg: RetrievalForecastConfigB3 = cfg
        self.device = device
        self.dtype = dtype

        self.mem_x = nn.Parameter(torch.rand(1, 1, cfg.d_model).to(device=device, dtype=dtype))
        self.mem_r = nn.Parameter(torch.rand(1, 1, cfg.d_model).to(device=device, dtype=dtype))

        self.query_generator = QueryGenerator(
                    cfg.n_query_vectors,
                    cfg.d_model,
                    cfg.d_hidden,
                    cfg.n_heads,
                    cfg.dropout,
                    device=device,
                    dtype=dtype
                )

        self.retriever = VectorRetriever(
            db, cfg.top_k, device,
            dates=store_dates, delta_years=delta_years, dtype=dtype,
            candidate_strategy=cfg.candidate_strategy,
            gumbel_tau=cfg.gumbel_tau,
        )


        self.cross_layers_a = nn.ModuleList(
            [
                CrossTransformerBlock(cfg.d_model, cfg.d_hidden, cfg.n_heads, cfg.dropout, cfg.bias, device=device, dtype=dtype)
                for _ in range(cfg.n_layers)
            ]
        )

        self.cross_layers_b = nn.ModuleList(
            [
                CrossTransformerBlock(cfg.d_model, cfg.d_hidden, cfg.n_heads, cfg.dropout, cfg.bias, device=device, dtype=dtype)
                for _ in range(cfg.n_layers)
            ]
        )

        self.t_layers = nn.ModuleList(
            [
                TransformerBlock(cfg.d_model, cfg.d_hidden, cfg.n_heads, cfg.dropout, cfg.bias, device=device, dtype=dtype)
                for _ in range(cfg.n_layers)
            ]
        )

        self.score_pool_reducers = nn.ModuleList(
            [
                ScorePoolReduce(cfg.d_model, cfg.d_hidden, cfg.n_heads, cfg.n_query_vectors, cfg.dropout, cfg.bias, device=device, dtype=dtype)
                for _ in range(len(cfg.retrieve_layers))
            ]
        )

        self.head = nn.Linear(cfg.d_model, cfg.n_out, device=device, dtype=dtype)

    def forward(self, batch: TokenBatch) -> Output:
        """
        inputs:
            x: input tensor (embedding vector) (B, C)

        outputs:
            out: class logits (B, n_out)
        """
        x = batch.x.to(dtype=self.dtype)
        B, _, C = x.shape
        mem_x = self.mem_x.expand(B, 1, C)
        mem_r = self.mem_r.expand(B, 1, C)

        query_vectors = self.query_generator(x) # B,N,C
        retrieved_vectors = self.retriever(
                            query_vectors, self.cfg.scale, batch.date, n_candidates=self.cfg.n_candidates
                        ) # B, K, N, C
        retrieved_vectors = retrieved_vectors.view(B, self.cfg.n_query_vectors * self.cfg.top_k, C) # B, K*N, C

        retrieved_vectors = torch.cat([mem_r, retrieved_vectors], dim=1)
        out = torch.concat([x, mem_x], dim=1)
        retrieved_i = 0
        for i,layers in enumerate(zip(self.t_layers, self.cross_layers_a, self.cross_layers_b)):
            (t_layer, cross_a, cross_b) = layers
            retrieved_vectors = cross_a(retrieved_vectors, out)
            retrieved_vectors = t_layer(retrieved_vectors)
            if i in self.cfg.retrieve_layers:
                query_vectors = self.score_pool_reducers[retrieved_i](retrieved_vectors)
                retrieved = self.retriever.forward(
                            query_vectors, self.cfg.scale, batch.date, n_candidates=self.cfg.n_candidates
                        ) # B, K, N, C
                retrieved = retrieved.view(B, self.cfg.n_query_vectors * self.cfg.top_k, C) # B, K*N, C
                retrieved_vectors = retrieved
                retrieved_vectors = torch.cat([retrieved_vectors, retrieved], dim=1)
                retrieved_i += 1

            out = cross_b(out, retrieved_vectors)

        out = self.head(out)

        return Output(
            logits=out[:, 0, :]
        )
