from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# from mamba_ssm import Mamba2
from pydantic import BaseModel, NonNegativeInt, PositiveFloat, PositiveInt
from torch import Tensor

from data.datasets.types import TextSequenceBatch
from utils import component

from .protocols import Model
from .rhlm_shape import aligned_length, output_shape_for
from .rhlm_tokenizer import RHLMTokenizer


class RHAEGenBaseConfig(BaseModel):
    n_cycles: PositiveInt
    n_heads: PositiveInt
    block_widths: list[PositiveInt]  # chunk widths per layer
    gen_layers: PositiveInt
    layers: list[list[str]]
    mamba_cfg: dict[str, int]
    n_out: PositiveInt
    d_model: PositiveInt
    d_hidden: PositiveInt
    bias: bool
    dropout: float
    max_len: PositiveInt  # padded token length of the target sequence
    vocab_size: PositiveInt
    pad_id: NonNegativeInt
    # Training target shift (``y = x[target_offset:]``). Recorded for
    # reference; inference pads only for block alignment and slices that
    # padding back off, so the output length is unchanged.
    target_offset: NonNegativeInt = 0
    output_hidden: bool = False  # include the full hidden_states tuple on inference
    hidden_cutoff: PositiveInt = 1  # how many trailing states selected_hidden keeps
    output: str = "last_hidden_state"  # which inference output the embedder stores
    tokenizer_name: str = "openai/gpt-oss-120b"


class Output(NamedTuple):
    """Logits only. Probabilities are derived by consumers (softmax)."""

    logits: Tensor


class GRU_Wrapper(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        self.gru = nn.GRU(**cfg)

    def forward(self, x: Tensor) -> Tensor:
        out, _ = self.gru(x)
        return out


class FFN(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        dropout: float,
        device: torch.device,
        dtype: torch.dtype,
        d_out: int | None = None,
    ):
        super().__init__()
        self.d_out: int = d_model
        if d_out is not None:
            self.d_out = d_out
        self.ffn = nn.Sequential(
            *[
                nn.Linear(d_model, d_hidden, device=device, dtype=dtype),
                nn.GELU(),
                nn.Linear(d_hidden, self.d_out, device=device, dtype=dtype),
                nn.Dropout(p=dropout),
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.ffn(x)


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
    """Multi-head self-attention with RoPE, run through SDPA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        rope: RoPE,
        bias: bool,
        device: torch.device,
        dtype: torch.dtype,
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
            d_model, d_model, device=device, dtype=dtype, bias=bias
        )

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        B, T, C = x.shape
        qkv: Tensor = self.qkv_proj.forward(x)
        q, k, v = torch.split(qkv, self.d_model, dim=2)
        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(T)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # mask is (B, T) key-padding, True where a token is real; broadcast
        # to (B, 1, 1, T) for SDPA.

        causal_mask = torch.tril(torch.ones(T, T, device=q.device, dtype=torch.bool))

        attn_mask = causal_mask[None, None, :, :]

        if mask is not None:
            attn_mask = attn_mask & mask[:, None, None, :]

        out = nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj.forward(out)


class RoPETransformerBlock(nn.Module):
    """Pre-norm Transformer block with RoPE self-attention.

    Attention runs through ``scaled_dot_product_attention``. Both sublayers
    are RMSNorm-ed and added back onto the residual stream with
    ``out = out +``. The feed-forward half reuses the shared :class:`FFN`.
    """

    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        n_heads: int,
        dropout: float,
        bias: bool,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
        rope_scale: float = 10_000.0,
    ):
        super().__init__()
        self.attn = RoPEAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            rope=RoPE(
                head_dim=d_model // n_heads,
                max_len=max_len,
                scale=rope_scale,
                device=device,
            ),
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.ffn = FFN(
            d_model,
            d_hidden,
            dropout,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        out = x
        out = out + self.attn(nn.functional.rms_norm(out, (out.size(-1),)), mask)
        out = out + self.ffn(nn.functional.rms_norm(out, (out.size(-1),)))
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
        self.attn = MultiHeadSelfAttn(
            d_model,
            n_heads,
            d_model,
            dropout,
            device,
            dtype,
            bias,
        )
        self.ffn = FFN(
            d_model,
            d_hidden,
            dropout,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        B, T, C = x.shape

        # ``mask`` is (B, T) key-padding: True where a token is real.
        # Build the causal + padding mask once here; SDPA consumes it as-is.
        causal_mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        attn_mask = causal_mask[None, None, :, :]
        if mask is not None:
            attn_mask = attn_mask & mask[:, None, None, :]

        x = x + self.attn(x, attn_mask)
        x = self.ffn(nn.functional.layer_norm(x, (x.size(-1),)))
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
        bias: bool = True,
    ):
        super().__init__()
        assert embed_dim % n_heads == 0, "Embed dim must split evenly across n heads"
        self.embed_dim: int = embed_dim
        self.n_heads: int = n_heads
        self.dropout: float = dropout
        self.head_dim: int = embed_dim // n_heads
        self.QKV_proj: nn.Linear = nn.Linear(
            embed_dim, embed_dim * 3, device=device, dtype=dtype, bias=bias
        )
        self.out_proj: nn.Linear = nn.Linear(
            embed_dim, n_out, device=device, dtype=dtype, bias=bias
        )

    def forward(self, x: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        B, T, C = x.shape
        qkv: Tensor = self.QKV_proj.forward(x)
        q, k, v = torch.split(qkv, self.embed_dim, dim=2)
        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # attn_mask must already broadcast to (B, n_heads, T, T), e.g. the
        # (B, 1, T, T) bool mask built by TransformerBlock. True = keep.
        out = nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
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

        self.neg_inf: Tensor = torch.tensor(-1e9, device=device, dtype=dtype)

        self.qv_proj = nn.Linear(
            d_model, d_model * 2, device=device, dtype=dtype, bias=bias
        )
        self.k_proj = nn.Linear(d_model, d_model, device=device, dtype=dtype, bias=bias)
        self.out_proj = nn.Linear(
            d_model, d_model, device=device, dtype=dtype, bias=bias
        )

        self.ffn = FFN(
            d_model,
            d_hidden,
            dropout,
            device=device,
            dtype=dtype,
        )

    def forward(
        self, x: Tensor, latent: Tensor, x_mask: Tensor | None = None
    ) -> Tensor:
        B, T_x, C = x.shape

        T_latent = latent.size(1)
        _x = x
        _latent = latent

        kv: Tensor = self.qv_proj.forward(_latent)
        k, v = torch.split(kv, self.d_model, dim=2)
        q: Tensor = self.k_proj.forward(_x)

        q = q.reshape(B, T_x, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T_latent, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T_latent, self.n_heads, self.head_dim).transpose(1, 2)

        score_logits = (q @ k.transpose(-2, -1)) * self.attn_scale
        if x_mask is not None:
            x_mask = (
                x_mask[:, :, None, None]
                .expand(B, T_x, self.n_heads, T_latent)
                .transpose(1, 2)
            )
            x_mask = ~x_mask * self.neg_inf
            score_logits = score_logits + x_mask

        scores = F.softmax(score_logits, dim=-1)
        attn = scores @ v

        attn = attn.transpose(1, 2).contiguous().view(B, T_x, C)
        attn = self.out_proj.forward(attn)

        x = attn
        x = self.ffn(x)
        return x


class ScorePoolReduce(nn.Module):
    def __init__(
        self,
        block_size: int,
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
        self.block_size = block_size
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_model = d_model
        self.attn_scale: float = 1 / self.head_dim
        self.neg_inf: Tensor = torch.tensor(-1e9, device=device, dtype=dtype)

        self.q_proj = nn.Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = nn.Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = nn.Linear(d_model, d_model, device=device, dtype=dtype)

        self.score_proj = nn.Linear(
            d_model, n_out, device=device, dtype=dtype, bias=bias
        )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:

        B, T, C = x.shape
        N = T // self.block_size
        BN = B * N
        x = x.view(BN, self.block_size, C)

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.reshape(BN, self.block_size, self.n_heads, self.head_dim).transpose(
            -2, -3
        )
        k = k.reshape(BN, self.block_size, self.n_heads, self.head_dim).transpose(
            -2, -3
        )
        v = v.reshape(BN, self.block_size, self.n_heads, self.head_dim).transpose(
            -2, -3
        )

        attn_logits: Tensor = (q @ k.transpose(-2, -1)) * self.attn_scale
        if mask is not None:
            mask = (~mask.view(BN, self.block_size)) * self.neg_inf
            mask = (
                mask[:, :, None, None]
                .transpose(-2, -3)
                .expand(BN, 1, self.block_size, self.block_size)
            )
            attn_logits = attn_logits + mask

        scores = F.softmax(attn_logits, dim=-1)
        scores = self.dropout(scores)

        attn = scores @ v

        attn = attn.transpose(-2, -3).contiguous().view(BN, self.block_size, C)
        pool_scores = self.score_proj.forward(attn)  # B, T, N

        out = x.transpose(-2, -1) @ pool_scores  # B, C, T @ B, T, N -> B, C, N
        out = out.transpose(-2, -1)  # B, N, C
        out = out.view(B, -1, C).contiguous()
        return out


class EncoderBlock(nn.Module):
    def __init__(
        self,
        layers: list[str],
        block_size: int,
        d_model: int,
        n_heads: int,
        mamba_cfg: dict[str, int],
        dropout: float,
        bias: bool,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.block_size = block_size

        _layers: list[nn.Module] = []
        for layer in layers:
            l = layer.lower()
            if l == "transformer" or l == "t":
                _layers.append(
                    TransformerBlock(
                        d_model=d_model,
                        d_hidden=d_model * 4,
                        n_heads=n_heads,
                        dropout=dropout,
                        bias=bias,
                        device=device,
                        dtype=dtype,
                    )
                )

            elif l == "rope" or l == "r":
                _layers.append(
                    RoPETransformerBlock(
                        d_model=d_model,
                        d_hidden=d_model * 4,
                        n_heads=n_heads,
                        dropout=dropout,
                        bias=bias,
                        max_len=block_size,
                        device=device,
                        dtype=dtype,
                    )
                )

            elif l == "gru" or l == "g":
                _layers.append(
                    GRU_Wrapper(
                        input_size=d_model,
                        hidden_size=d_model,
                        num_layers=2,
                        bias=bias,
                        dropout=dropout,
                        device=device,
                        dtype=dtype,
                        batch_first=True,
                    )
                )

            elif l == "mamba" or l == "m":
                _layers.append(
                    nn.Sequential(
                        Mamba2(**mamba_cfg, device=device, dtype=dtype),
                        nn.Dropout(p=dropout),
                    )
                )

        self.layers = nn.ModuleList(_layers)
        self.reduce = ScorePoolReduce(
            block_size=block_size,
            d_model=d_model,
            d_hidden=d_model * 4,
            n_out=1,
            n_heads=n_heads,
            bias=bias,
            dropout=dropout,
            device=device,
            dtype=dtype,
        )

    def transform(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        B, T, C = x.shape
        N = T // self.block_size
        BN = B * N
        out = x.view(B, N, self.block_size, C)
        out = out.view(BN, self.block_size, C)
        if mask is not None:
            mask = mask.view(BN, self.block_size)

        for layer in self.layers:
            if isinstance(layer, (TransformerBlock, RoPETransformerBlock)):
                out = out + layer(out, mask)
            else:
                out = out + layer(out)

        out = out.reshape(B, T, C)
        out = nn.functional.rms_norm(out, (out.size(-1),))

        return out

    def forward(
        self, x: Tensor, mask: Tensor | None = None, emb: Tensor | None = None
    ) -> Tensor:
        out = x + self.transform(x)
        out = self.reduce(out)
        return out


class DecoderBlock(nn.Module):
    def __init__(
        self,
        layers: list[str],
        n_heads: int,
        d_model: int,
        mamba_cfg: dict[str, int],
        block_size: int,
        dropout: float,
        bias: bool,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.block_size = block_size
        self.t_transforms = nn.ModuleList(
            [
                FFN(
                    d_model=d_model,
                    d_hidden=d_model * 4,
                    dropout=dropout,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(block_size)
            ]
        )
        _layers: list[nn.Module] = []
        for layer in layers:
            l = layer.lower()
            if l == "transformer" or l == "t":
                _layers.append(
                    TransformerBlock(
                        d_model=d_model,
                        d_hidden=d_model * 4,
                        n_heads=n_heads,
                        dropout=dropout,
                        bias=bias,
                        device=device,
                        dtype=dtype,
                    )
                )

            elif l == "rope" or l == "r":
                _layers.append(
                    RoPETransformerBlock(
                        d_model=d_model,
                        d_hidden=d_model * 4,
                        n_heads=n_heads,
                        dropout=dropout,
                        bias=bias,
                        max_len=block_size,
                        device=device,
                        dtype=dtype,
                    )
                )

            elif l == "gru" or l == "g":
                _layers.append(
                    GRU_Wrapper(
                        input_size=d_model,
                        hidden_size=d_model,
                        num_layers=2,
                        bias=bias,
                        dropout=dropout,
                        device=device,
                        dtype=dtype,
                        batch_first=True,
                    )
                )

            elif l == "mamba" or l == "m":
                _layers.append(
                    nn.Sequential(
                        Mamba2(**mamba_cfg, device=device, dtype=dtype),
                        nn.Dropout(p=dropout),
                    )
                )

        self.layers = nn.ModuleList(_layers)

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        B, T, C = x.shape
        BT = B * T
        out = x.unsqueeze(2)  # .expand(B, T, self.block_size, C)
        expanded = [transform(out) for transform in self.t_transforms]
        out = torch.cat(expanded, dim=2)

        out = out.view(BT, -1, C)
        for layer in self.layers:
            out = out + layer(out)

        out = out.contiguous().view(B, T * self.block_size, C)
        out = nn.functional.rms_norm(out, (out.size(-1),))

        return out


@component
class RHAEGenBase(nn.Module, Model[RHAEGenBaseConfig, TextSequenceBatch, Output]):
    def __init__(
        self,
        cfg: RHAEGenBaseConfig,
        device: torch.device,
        dtype: torch.dtype,
        *,
        output: str | None = None,
        hidden_cutoff: int | None = None,
    ):
        super().__init__()
        self.cfg: RHAEGenBaseConfig = cfg
        self.device = device
        self.dtype = dtype
        self._tokenizer: RHLMTokenizer | None = None
        # Inference-output selection. These override the config defaults and
        # drive the dynamic ``output_shape`` used to build the polars dtype.
        self.output: str = cfg.output if output is None else output
        self.target_offset: int = int(cfg.target_offset)
        self.n_cycles: int = len(cfg.block_widths)
        assert cfg.n_out == cfg.vocab_size, "Vocab size should == n_out"
        assert len(cfg.layers) == len(cfg.block_widths), (
            "Width/layer config must specify same n. of layers"
        )
        self.embed = nn.Embedding(
            cfg.vocab_size, cfg.d_model, cfg.pad_id, device=device, dtype=dtype
        )
        self.encoder_cycles = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        EncoderBlock(
                            layers=cfg.layers[i],
                            block_size=width,
                            d_model=cfg.d_model,
                            n_heads=cfg.n_heads,
                            mamba_cfg=cfg.mamba_cfg,
                            dropout=cfg.dropout,
                            bias=cfg.bias,
                            device=device,
                            dtype=dtype,
                        )
                        for i, width in enumerate(cfg.block_widths)
                    ]
                )
                for _ in range(cfg.n_cycles)
            ]
        )

        self.decoder_cycles = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        DecoderBlock(
                            cfg.layers[i],
                            cfg.n_heads,
                            cfg.d_model,
                            cfg.mamba_cfg,
                            width,
                            cfg.dropout,
                            cfg.bias,
                            device=device,
                            dtype=dtype,
                        )
                        for i, width in enumerate(cfg.block_widths)
                    ]
                )
                for _ in range(cfg.n_cycles)
            ]
        )

        self.head = nn.Linear(cfg.d_model, cfg.n_out, device=device, dtype=dtype)

        self.gen_layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        RoPETransformerBlock(
                            d_model=cfg.d_model,
                            d_hidden=cfg.d_model * 4,
                            n_heads=cfg.n_heads,
                            dropout=cfg.dropout,
                            bias=cfg.bias,
                            max_len=cfg.max_len,
                            device=device,
                            dtype=dtype,
                        )
                        for _ in range(cfg.gen_layers)
                    ]
                )
                for _ in cfg.block_widths
            ]
        )

    @property
    def output_shape(self) -> tuple[int, ...]:
        """Stored-value shape for ``self.output`` and ``self.hidden_cutoff``.

        Derived from the config (``d_model``, ``max_len``, ``block_widths``,
        ``n_cycles``) without running the model, so the embedding pipeline can
        build a static polars ``Array`` dtype before ``encode`` is called.
        """
        return output_shape_for(
            output=self.output,
            hidden_cutoff=self.hidden_cutoff,
            n_cycles=self.cfg.n_cycles,
            d_model=self.cfg.d_model,
            max_len=self.cfg.max_len,
            block_widths=self.cfg.block_widths,
        )

    def _encode(self, x: Tensor, masks: list[Tensor | None], i: int = 0) -> Tensor:
        "input sequence -> embedding, sequence is either token or residual"

        latent: list[Tensor] = [x]
        for j, layer in enumerate(self.encoder_cycles[i]):
            latent[j] = latent[j] + layer.transform(latent[j], masks[j])
            latent.append(layer.reduce(latent[j], masks[j]))

        return latent[-1]

    def encode(
        self, x: Tensor, mask: Tensor | None = None, return_out: bool = False
    ) -> tuple[list[Tensor], Tensor] | list[Tensor]:
        b, t, _ = x.shape
        masks: list[Tensor | None] = [mask]
        if mask is not None:
            for width in self.cfg.block_widths:
                n = t // width
                prev = masks[-1]
                if prev is None:
                    # An all-real level stays all-real when pooled, so None
                    # propagates to every coarser level.
                    msk: Tensor | None = None
                else:
                    msk = torch.any(prev.view(b, n, width), dim=2)
                    if torch.all(msk):
                        msk = None
                masks.append(msk)
                t = n

        else:
            masks = [None for _ in self.cfg.block_widths]

        latent: Tensor = x
        emb: list[Tensor] = []
        out: Tensor = torch.zeros_like(x)

        for i in range(len(self.encoder_cycles)):
            _emb = self._encode(latent, masks, i)
            emb.append(_emb)
            _out = self._decode(_emb, i)
            out = out + _out
            residual = x - out
            latent = residual

        if return_out:
            return emb, out
        else:
            return emb

    def _decode(self, emb: Tensor, i: int) -> Tensor:
        "encoded embedding -> output sequence with weights from cycle [i]"
        latent: list[Tensor] = [emb]
        for j, layer in enumerate(self.decoder_cycles[i]):
            latent.append(layer(latent[j]))
        return latent[-1]

    def decode(self, emb: list[Tensor]) -> Tensor:
        out = self._decode(emb[0], 0)

        for i in range(1, len(self.decoder_cycles)):
            out = out + self._decode(emb[i], i)

        return out

    def _get_tokenizer(self, tokenizer: RHLMTokenizer | None) -> RHLMTokenizer:
        if tokenizer is not None:
            return tokenizer
        if self._tokenizer is None:
            self._tokenizer = RHLMTokenizer(
                model_name=self.cfg.tokenizer_name,
                max_len=self.cfg.max_len,
                pad_token_id=self.cfg.pad_id,
            )
        return self._tokenizer

    def _run_body(self, batch: TextSequenceBatch) -> Tensor:
        """Token logits for ``batch``, before any inference-length trimming."""
        x = self.embed(batch.x)

        emb, _ = self.encode(x, batch.mask, return_out=True)
        for layer in range(self.n_cycles):
            for level in range(len(self.gen_layers)):
                emb[layer] = self.gen_layers[level][layer].forward(emb[layer])

        out = self.decode(emb)

        return self.head(out)

    def _pad_for_inference(
        self, batch: TextSequenceBatch, aligned: int
    ) -> TextSequenceBatch:
        """Right-pad ``batch`` to ``aligned`` with ``pad_id`` and a False mask."""
        pad = aligned - int(batch.x.shape[1])
        if pad <= 0:
            return batch
        padded_x = torch.cat(
            [
                batch.x,
                batch.x.new_full((batch.x.shape[0], pad), self.cfg.pad_id),
            ],
            dim=1,
        )
        mask = batch.mask
        if mask is None:
            padded_mask: Tensor | None = None
        else:
            padded_mask = torch.cat(
                [mask, mask.new_zeros((mask.shape[0], pad))], dim=1
            )
        return TextSequenceBatch(
            id=batch.id,
            x=padded_x,
            y=batch.y,
            mask=padded_mask,
            target_mask=batch.target_mask,
        )

    def forward(self, batch: TextSequenceBatch) -> Output:
        """Token logits for ``batch``.

        Training runs the teacher-forced body unchanged. At inference the batch
        is first right-padded to the smallest block-aligned length (``encode``
        reshapes by each block width), then exactly that padding is sliced off
        again so the returned logits keep the input length (the eval loss
        needs that) and the last real position is the next-token prediction.
        """
        if self.training:
            return Output(logits=self._run_body(batch))

        orig_len = int(batch.x.shape[1])
        aligned = aligned_length(orig_len, self.cfg.block_widths)
        logits = self._run_body(self._pad_for_inference(batch, aligned))
        # Slice off exactly the padding added above. The logits keep the input
        # length so the eval loss compares like-for-like, and the last real
        # position is the next-token prediction.
        return Output(logits=logits[:, :orig_len])
