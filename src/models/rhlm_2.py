from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
# from mamba_ssm import Mamba2
from pydantic import BaseModel, NonNegativeInt, PositiveFloat, PositiveInt
from torch import Tensor
from transformers.models.camembert.tokenization_camembert_fast import CamembertTokenizer

from data.datasets.types import TextSequenceBatch
from utils import component

from .protocols import Model
from .rhlm_shape import output_shape_for
from .rhlm_tokenizer import RHLMTokenizer


class RHLMConfig(BaseModel):
    n_cycles: PositiveInt
    n_heads: PositiveInt
    block_widths: list[PositiveInt]  # chunk widths per layer
    layers: list[list[str]]
    mamba_cfg: dict[str, int]
    n_out: PositiveInt
    d_model: PositiveInt
    d_hidden: PositiveInt
    bias: bool
    scale_max: float
    scale_init: float
    dropout: float
    max_len: PositiveInt  # padded token length of the target sequence
    vocab_size: PositiveInt
    pad_id: NonNegativeInt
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
        self.qkv_proj = nn.Linear(
            d_model, d_model * 3, device=device, dtype=dtype, bias=bias
        )
        self.attn = nn.MultiheadAttention(
            d_model,
            n_heads,
            dropout,
            bias,
            batch_first=True,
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
        B, T, C = x.shape
        qkv: Tensor = self.qkv_proj.forward(x)
        q, k, v = torch.split(qkv, self.d_model, dim=2)
        x = x + self.attn.forward(q, k, v, attn_mask=mask)[0]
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


class FFNAttn(nn.Module):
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
        self.Q_proj = FFN(
            embed_dim,
            embed_dim * 4,
            dropout,
            device=device,
            dtype=dtype,
        )
        self.K_proj = FFN(
            embed_dim,
            embed_dim * 4,
            dropout,
            device=device,
            dtype=dtype,
        )
        self.V_proj = FFN(
            embed_dim,
            embed_dim * 4,
            dropout,
            device=device,
            dtype=dtype,
        )

        self.out_proj: nn.Linear = nn.Linear(
            embed_dim, n_out, device=device, dtype=dtype
        )

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        B, T, C = x.shape
        q: Tensor = self.Q_proj.forward(x)
        k: Tensor = self.K_proj.forward(x)
        v: Tensor = self.V_proj.forward(x)

        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # mask is (B, T) key-padding; broadcast to (B, 1, 1, T) for SDPA.
        if mask is None:
            out = nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=self.dropout
            )
        else:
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


class TRNN_Block(nn.Module):
    "Transformer Recurrent Neural Network - uses attention to update hidden state"

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        bias: bool,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.attn = FFNAttn(
            d_model,
            n_heads=n_heads,
            n_out=d_model,
            dropout=dropout,
            device=device,
            dtype=dtype,
        )
        self.attn_b = FFNAttn(
            d_model,
            n_heads=n_heads,
            n_out=d_model,
            dropout=dropout,
            device=device,
            dtype=dtype,
        )

    def forward(self, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        cat = torch.concat([a, b], dim=1)
        a = a + self.attn(cat)
        b = b + self.attn_b(cat)
        return a, b


class TRNN(nn.Module):
    "Transformer Recurrent Neural Network - uses attention to update hidden state"

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        bias: bool,
        return_hidden: bool,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.return_hidden = return_hidden
        self.block = TRNN_Block(
            d_model, n_heads, dropout, bias, device=device, dtype=dtype
        )
        self.hidden = nn.Parameter(torch.rand(d_model, 1))

    def forward(self, x: Tensor, hidden: Tensor | None = None) -> Tensor:
        if hidden is None:
            hidden = self.hidden
        _out = []
        B, T, C = x.shape
        for i in range(T):
            t, hidden = self.block(x[:, i, :], hidden)
            _out.append(t)
        out = torch.cat(_out, dim=1)
        if self.return_hidden:
            return out, hidden
        else:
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
        self.mem_embedding = nn.Parameter(
            torch.empty(
                d_model,
            )
        )
        nn.init.normal_(self.mem_embedding, mean=0.0, std=0.2)

        self.ffn = FFN(
            d_model=d_model,
            d_hidden=d_model * 4,
            dropout=dropout,
            device=device,
            dtype=dtype,
        )

        self.block_size = block_size
        self.cross_transformer = CrossTransformerBlock(
            d_model,
            d_model * 4,
            n_heads,
            dropout,
            bias,
            device=device,
            dtype=dtype,
        )
        self.layers: list[nn.Module] = []
        self.layer_names = layers
        for layer in layers:
            l = layer.lower()
            if l == "trnn":
                self.layers.append(
                    TRNN(
                        d_model=d_model,
                        n_heads=n_heads,
                        dropout=dropout,
                        bias=bias,
                        return_hidden=True,
                        device=device,
                        dtype=dtype,
                    )
                )
            else:
                raise ValueError(f"unrecognized layer name-tag used: {l}")

        self.layers = nn.ModuleList(self.layers)  # pyright: ignore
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

    def transform(
        self, x: Tensor, mask: Tensor | None = None, emb: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        B, T, C = x.shape
        N = T // self.block_size
        BN = B * N

        # self.mem_embed = Transformer on emb if emb is not None

        # FFN on x

        # concat self.mem_embed with x (self.mem_embed last)

        # apply layers

        # self.mem_embed vector acts as pooling vector

        out = x.view(B, N, self.block_size, C)
        out = out.view(BN, self.block_size, C)
        if mask is not None:
            mask = mask.view(BN, self.block_size)

        if emb is None:
            emb = self.mem_embed
        _, E, _ = emb.shape  # B, E, C
        emb = emb.unsqueeze(1).expand(B, N, E, C).reshape(BN, E, C)

        for layer in self.layers:
            out, emb = layer(out, emb)

        out = out.reshape(B, T, C)

        return out, emb

    def forward(
        self, x: Tensor, mask: Tensor | None = None, emb: Tensor | None = None
    ) -> Tensor:
        x, emb = self.transform(x, emb)
        return emb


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

        self.cross_transformer = CrossTransformerBlock(
            d_model,
            d_model * 4,
            n_heads,
            dropout,
            bias,
            device=device,
            dtype=dtype,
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
        prev: Tensor | None = None,
        emb: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        B, T, C = x.shape
        BT = B * T
        out = x.unsqueeze(2).expand(B, T, self.block_size, C)

        out = out.view(BT, -1, C)
        for layer in self.layers:
            out = layer(out)

        out = out.contiguous().view(B, T * self.block_size, C)

        if prev is not None:
            out = out + self.cross_transformer(out, prev)

        return out


@component
class RH_LM_2(nn.Module, Model[RHLMConfig, TextSequenceBatch, Output]):
    def __init__(
        self,
        cfg: RHLMConfig,
        device: torch.device,
        dtype: torch.dtype,
        *,
        output: str | None = None,
        hidden_cutoff: int | None = None,
    ):
        super().__init__()
        self.cfg: RHLMConfig = cfg
        self.device = device
        self.dtype = dtype
        self._tokenizer: RHLMTokenizer | None = None
        # Inference-output selection. These override the config defaults and
        # drive the dynamic ``output_shape`` used to build the polars dtype.
        self.output: str = cfg.output if output is None else output
        self.hidden_cutoff: int = (
            cfg.hidden_cutoff if hidden_cutoff is None else hidden_cutoff
        )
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

        self.encode_scales = [
            nn.Parameter(torch.tensor(cfg.scale_init)) for _ in cfg.block_widths
        ]
        # self.decode_scales = [1 for _ in cfg.block_widths]
        self.scale_max = cfg.scale_max

    def scale_clamp(self, value: Tensor) -> Tensor:
        return torch.sigmoid(value) * self.scale_max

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

    def _encode(self, x: Tensor, mask: Tensor | None = None) -> list[Tensor]:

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

        latent: list[Tensor] = [x.clone()]
        emb: list[Tensor] | None = None
        for i, cycle in enumerate(self.encoder_cycles):
            for j, layer in enumerate(cycle):
                if i == 0:
                    lower, higher = layer(latent[j], mask=masks[j])
                    latent[j] = lower
                    latent.append(higher)
                elif i > 0:
                    lower, higher = layer(
                        latent[j], mask=masks[j], emb=emb if emb is None else emb[-1]
                    )
                    latent[j] = lower

                    lower = nn.functional.layer_norm(lower, (lower.size(-1),))

                    lower = lower * self.scale_clamp(self.encode_scales[j])

                    higher = nn.functional.layer_norm(higher, (higher.size(-1),))

                    higher = higher * self.scale_clamp(self.encode_scales[j])

                    latent[j] = latent[j] + lower
                    latent[j + 1] = latent[j + 1] + higher

                # latent[j] = nn.functional.layer_norm(latent[j], (latent[j].size(-1),))

            if emb is None:
                emb = latent[-1:]
            else:
                emb.append(latent[-1])
                # straight through residual stream
                # emb.append(latent[-1] + (emb[-1] - emb[-1].detach()))

        if emb is None:
            raise TypeError("Failed to overwrite emb from None")

        emb.reverse()
        return emb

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

    def encode(
        self,
        texts: list[str],
        *,
        hidden_cutoff: int | None = None,
        output_hidden: bool | None = None,
        tokenizer: RHLMTokenizer | None = None,
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        """Inference-time text encoder following the transformers output shape.

        Returns one dict per input text with ``last_hidden_state``,
        ``selected_hidden`` and, when ``output_hidden`` is true,
        ``hidden_states``. States are ordered least-refined first so index -1
        is the final/most-refined state, matching ``output_hidden_states``.
        """
        cutoff = self.hidden_cutoff if hidden_cutoff is None else hidden_cutoff
        want_hidden = self.cfg.output_hidden if output_hidden is None else output_hidden
        if not 1 <= cutoff <= self.cfg.n_cycles:
            raise ValueError(
                f"hidden_cutoff must satisfy 1 <= cutoff <= {self.cfg.n_cycles}, "
                f"got {cutoff}"
            )

        tok = self._get_tokenizer(tokenizer)
        device = self.embed.weight.device
        was_training = self.training
        self.eval()
        try:
            results: list[dict[str, Any]] = []
            with torch.inference_mode():
                for start in range(0, len(texts), batch_size):
                    chunk = texts[start : start + batch_size]
                    input_ids, attention_mask = tok.tokenize(chunk)
                    ids = torch.tensor(input_ids, dtype=torch.long, device=device)
                    mask = torch.tensor(attention_mask, dtype=torch.bool, device=device)
                    states = self._encode(self.embed(ids), mask)
                    ordered = list(reversed(states))  # least refined first
                    selected = ordered[-cutoff:]
                    for i in range(len(chunk)):
                        entry: dict[str, Any] = {
                            "last_hidden_state": ordered[-1][i]
                            .reshape(-1)
                            .float()
                            .cpu()
                            .tolist(),
                            "selected_hidden": [
                                state[i].reshape(-1).float().cpu().tolist()
                                for state in selected
                            ],
                        }
                        if want_hidden:
                            entry["hidden_states"] = [
                                state[i].reshape(-1).float().cpu().tolist()
                                for state in ordered
                            ]
                        results.append(entry)
            return results
        finally:
            if was_training:
                self.train()

    def decode(self, emb: list[Tensor]) -> Tensor:
        latent: list[Tensor] = []
        for i, cycle in enumerate(self.decoder_cycles):
            for j, layer in enumerate(cycle):
                if i == 0 and j == 0:
                    latent.append(layer(emb[i]))
                elif i == 0 and j > 0:
                    latent.append(layer(latent[j - 1]))
                elif i > 0 and j == 0:
                    tmp = layer(emb[i], prev=latent[j])

                    tmp = nn.functional.layer_norm(tmp, (tmp.size(-1),))
                    latent[j] = latent[j] + tmp

                elif i > 0 and j > 0:
                    tmp = layer(latent[j - 1], prev=latent[j])

                    tmp = nn.functional.layer_norm(tmp, (tmp.size(-1),))

                    latent[j] = latent[j] + tmp

                # latent[j] = nn.functional.layer_norm(latent[j], (latent[j].size(-1),))

        logits = self.head(latent[-1])
        return logits

    def forward(self, batch: TextSequenceBatch) -> Output:
        """
        inputs:
            x: input tensor (text token sequence ) (B, T, C)

        outputs:
            out: class logits (B, T, C)
        """
        x = self.embed(batch.x)

        emb = self._encode(x, batch.mask)
        # print("emb", [x.shape for x in emb])

        logits = self.decode(emb)

        # print("logits", logits.shape)
        # print("logits sum", torch.sum(logits))

        # print("model done")
        return Output(logits=logits)
