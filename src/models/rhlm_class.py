"""RHLM classification variant: the RHLM encoder with an attention-pool head.

This is a copy of :mod:`models.rhlm` with the decoder removed. Instead of
reconstructing the token sequence, the encoder's final pooled hidden states
(all ``n_cycles`` by default, or the last ``pool_states`` when configured) are
stacked and collapsed to ``(B, n_out)`` logits by :class:`AttentionPool`. Everything upstream of the read-out (the cycle/block
encoder stack, the cycle scales and the inference ``encode`` helper) is
identical to the autoencoder, so the two are directly comparable.
"""

from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba2
from pydantic import BaseModel, NonNegativeInt, PositiveFloat, PositiveInt
from torch import Tensor
from transformers.models.camembert.tokenization_camembert_fast import CamembertTokenizer

from data.datasets.types import TokenBatch
from utils import component

from .protocols import Model
from .rhlm_shape import output_shape_for
from .rhlm_tokenizer import RHLMTokenizer


class RHLMClassConfig(BaseModel):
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
    # How many final (most-refined) encoder-cycle states the attention pool
    # aggregates. ``None`` keeps every state, i.e. all ``n_cycles``.
    pool_states: PositiveInt | None = None
    tokenizer_name: str = "openai/gpt-oss-120b"


class Output(NamedTuple):
    """Logits only, shaped ``(B, n_out)``.

    Probabilities are derived by consumers (sigmoid) for binary targets.
    """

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
        for layer in layers:
            l = layer.lower()
            if l == "transformer" or l == "t":
                self.layers.append(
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
                self.layers.append(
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
                self.layers.append(
                    nn.Sequential(
                        Mamba2(**mamba_cfg, device=device, dtype=dtype),
                        nn.Dropout(p=dropout),
                    )
                )

        self.layers = nn.ModuleList(self.layers)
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
    ) -> Tensor:
        B, T, C = x.shape
        N = T // self.block_size
        BN = B * N
        out = x.view(B, N, self.block_size, C)
        out = out.view(BN, self.block_size, C)
        if mask is not None:
            mask = mask.view(BN, self.block_size)

        if emb is not None:
            _, E, _ = emb.shape  # B, E, C
            emb = emb.unsqueeze(1).expand(B, N, E, C).reshape(BN, E, C)
            out = out + self.cross_transformer.forward(out, emb, mask)
            # out = torch.cat([emb, out], dim=1)

        for layer in self.layers:
            out = layer(out)

        if emb is not None:
            pass
            # out = out[:, E:, :]

        out = out.reshape(B, T, C)
        # out = nn.functional.layer_norm(out, (out.size(-1),))
        return out

    def forward(
        self, x: Tensor, mask: Tensor | None = None, emb: Tensor | None = None
    ) -> Tensor:
        out = x + self.transform(x)
        out = self.reduce(out)
        return out


class AttentionPool(nn.Module):
    """Attention pooling over a hidden-state sequence.

    Scores every position with a learned multi-head scorer, softmax-es the
    scores across the sequence (padding masked out) and returns the
    score-weighted sum of per-position ``n_out`` logits. This collapses
    ``(B, S, d_model)`` to ``(B, n_out)`` in place of the RHLM decoder.

    The read-out mirrors the pooling head in :class:`~models.transformerClass.
    TransformerClass`: a one-channel :class:`MultiHeadSelfAttn` produces the
    attention scores and a separate linear layer produces the class logits.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_out: int,
        dropout: float,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.scorer = MultiHeadSelfAttn(
            d_model, n_heads, 1, dropout, device, dtype
        )
        self.head = nn.Linear(d_model, n_out, device=device, dtype=dtype)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        raw_scores = self.scorer(x, mask)  # (B, S, 1)
        raw_scores = raw_scores.masked_fill(mask.unsqueeze(-1) == 0, float("-inf"))
        scores = torch.softmax(raw_scores, dim=1)
        return torch.sum(self.head(x) * scores, dim=1)


@component
class RHLMClass(nn.Module, Model[RHLMClassConfig, TokenBatch, Output]):
    def __init__(
        self,
        cfg: RHLMClassConfig,
        device: torch.device,
        dtype: torch.dtype,
        *,
        output: str | None = None,
        hidden_cutoff: int | None = None,
        pool_states: int | None = None,
    ):
        super().__init__()
        self.cfg: RHLMClassConfig = cfg
        self.device = device
        self.dtype = dtype
        self._tokenizer: RHLMTokenizer | None = None
        # Inference-output selection. These override the config defaults and
        # drive the dynamic ``output_shape`` used to build the polars dtype.
        self.output: str = cfg.output if output is None else output
        self.hidden_cutoff: int = (
            cfg.hidden_cutoff if hidden_cutoff is None else hidden_cutoff
        )
        # Number of final encoder-cycle states the attention pool aggregates.
        # ``None`` aggregates every state. Kept separate from ``hidden_cutoff``
        # so the read-out does not change when the embedding output does.
        self.pool_states: int | None = (
            cfg.pool_states if pool_states is None else pool_states
        )
        if self.pool_states is not None and not 1 <= self.pool_states <= cfg.n_cycles:
            raise ValueError(
                f"pool_states must satisfy 1 <= pool_states <= {cfg.n_cycles}, "
                f"got {self.pool_states}"
            )
        # Unlike the autoencoder, n_out is the number of class labels, not the
        # vocabulary, so no ``n_out == vocab_size`` invariant applies here.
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

        # No decoder: the final encoder states are read out by attention
        # pooling instead of being reconstructed token-by-token.
        self.pool = AttentionPool(
            cfg.d_model,
            cfg.n_heads,
            cfg.n_out,
            cfg.dropout,
            device=device,
            dtype=dtype,
        )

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
                    latent[j] = layer.transform(latent[j], masks[j])
                    latent.append(layer.reduce(latent[j], masks[j]))
                elif i > 0:
                    tmp = layer.transform(
                        latent[j], masks[j], emb=emb if emb is None else emb[-1]
                    )
                    tmp = nn.functional.layer_norm(tmp, (tmp.size(-1),))

                    tmp = tmp * self.scale_clamp(self.encode_scales[j])

                    rdce = layer.reduce(latent[j], masks[j])
                    rdce = nn.functional.layer_norm(rdce, (rdce.size(-1),))

                    rdce = rdce * self.scale_clamp(self.encode_scales[j])

                    latent[j] = latent[j] + tmp
                    latent[j + 1] = latent[j + 1] + rdce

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
        want_hidden = (
            self.cfg.output_hidden if output_hidden is None else output_hidden
        )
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
                    mask = torch.tensor(
                        attention_mask, dtype=torch.bool, device=device
                    )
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

    def _pool_mask(self, mask: Tensor, n_states: int) -> Tensor:
        """Reduce a ``(B, T)`` token mask to the pooling sequence ``(B, N*T')``.

        Mirrors ``_encode``'s block reduction so the attention pool ignores
        positions that only survive on padded tokens, then tiles the reduced
        mask across the ``n_states`` stacked hidden states.
        """
        b, t = mask.shape
        reduced = mask
        for width in self.cfg.block_widths:
            n = t // width
            reduced = torch.any(reduced.view(b, n, width), dim=2)
            t = n
        return (
            reduced.unsqueeze(1)
            .expand(b, n_states, t)
            .reshape(b, n_states * t)
        )

    def forward(self, batch: TokenBatch) -> Output:
        """Classify a padded token sequence into ``(B, n_out)`` logits.

        Runs the RHLM encoder cycles and attention-pools the final
        ``pool_states`` pooled hidden states (all ``n_cycles`` when unset).
        There is no decoder: the read-out is :class:`AttentionPool` over the
        stacked states.
        """
        x = self.embed(batch.x)
        emb = self._encode(x, batch.mask)

        # ``_encode`` returns the per-cycle pooled states, most refined first,
        # each ``(B, T', d_model)``. Keep only the final ``pool_states`` states
        # when configured, stack them on a state axis and flatten states +
        # remaining token positions into one pooling sequence, then pool to
        # (B, n_out).
        if self.pool_states is not None:
            emb = emb[: self.pool_states]
        b, _, c = emb[0].shape
        states = torch.stack(emb, dim=1).reshape(b, -1, c)
        states = nn.functional.layer_norm(states, (c,))
        mask = self._pool_mask(batch.mask, len(emb))
        logits = self.pool(states, mask)
        return Output(logits=logits)
