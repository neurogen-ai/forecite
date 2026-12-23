"""Rotary-position self-attention shared by the builtin models.

The model modules keep their own feed-forward networks and Transformer blocks
inline; this module owns only the RoPE tables and the attention layer they use.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class RoPE(nn.Module):
    """Precomputed rotary position tables for positions ``[0, max_len)``.

    ``scale`` is the RoPE base (theta); the conventional value is ``10_000.0``.
    Larger bases rotate more slowly and stretch the effective context. Tables
    are kept in float32 as non-persistent buffers and cast to the activation
    dtype when applied.
    """

    def __init__(
        self,
        head_dim: int,
        max_len: int,
        scale: float,
        device: torch.device,
    ):
        super().__init__()
        assert head_dim % 2 == 0, "RoPE requires an even head dimension"
        self.max_len = max_len
        inv_freq = 1.0 / (
            scale
            ** (
                torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
                / head_dim
            )
        )
        t = torch.arange(max_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # (max_len, head_dim // 2)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, seq_len: int) -> tuple[Tensor, Tensor]:
        return self.cos[:seq_len], self.sin[:seq_len]


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate ``(B, H, T, head_dim)`` with ``(T, head_dim // 2)`` tables."""
    x1, x2 = x.chunk(2, dim=-1)
    c = cos.to(x.dtype)[None, None]
    s = sin.to(x.dtype)[None, None]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class RoPEAttention(nn.Module):
    """Multi-head self-attention with RoPE, run through SDPA.

    The attention is bidirectional: only the key-padding mask is applied, so
    every real token can attend to every other real token.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        rope: RoPE,
        bias: bool,
        device: torch.device,
        dtype: torch.dtype,
        n_out: int | None = None,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must split evenly across heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.rope = rope
        self.qkv_proj = nn.Linear(
            d_model, d_model * 3, device=device, dtype=dtype, bias=bias
        )
        self.out_proj = nn.Linear(
            d_model,
            d_model if n_out is None else n_out,
            device=device,
            dtype=dtype,
            bias=bias,
        )

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        B, T, C = x.shape
        qkv: Tensor = self.qkv_proj(x)
        q, k, v = torch.split(qkv, self.d_model, dim=2)
        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(T)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # mask is (B, T) key-padding, True where a token is real; broadcast
        # to (B, 1, 1, T) for SDPA. No causal mask: attention is bidirectional.
        attn_mask = None if mask is None else mask[:, None, None, :]

        out = nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)
