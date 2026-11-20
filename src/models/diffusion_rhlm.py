import math
from typing import Any, Literal, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
# from mamba_ssm import Mamba2
from pydantic import BaseModel, NonNegativeInt, PositiveFloat, PositiveInt
from torch import Tensor
from transformers.models.camembert.tokenization_camembert_fast import CamembertTokenizer

from data.datasets.types import TextSequenceBatch
from utils import component

from .diffusion_rhlm_shape import diffusion_output_shape_for
from .diffusion_rhlm_tokenizer import DiffusionRHLMTokenizer
from .protocols import Model


if __name__ == "__main__" and __package__:
    # ``python -m models.diffusion_rhlm`` imports the ``models`` package (which
    # imports this file once) and then re-executes the file as ``__main__``.
    # The ``@component`` decorator needs a package-qualified module name, so
    # the re-execution delegates to the already-imported module instead of
    # redefining the class. The ``if __name__`` block at the bottom of the file
    # is the normal entry point.
    import sys as _sys

    _imported = _sys.modules.get(f"{__package__}.diffusion_rhlm")
    if _imported is not None and _imported is not _sys.modules.get("__main__"):
        _imported._smoke_test()
        raise SystemExit(0)


class DiffusionRHLMConfig(BaseModel):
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
    # Diffusion settings. Time index 0 is clean, n_steps - 1 is maximum noise.
    n_steps: PositiveInt
    t_first: int | None = None  # first-pass conditioning time; defaults to n_steps - 1
    time_schedule: Literal["linear", "cosine"] = "cosine"
    n_sampling_steps: PositiveInt | None = None  # inference steps; defaults to n_steps
    sampling_schedule: Literal["linear", "cosine"] = "cosine"
    sampling_eta: float = 0.0  # 0.0 is deterministic DDIM


class Output(NamedTuple):
    """Logits plus the optional diffusion denoising term."""

    logits: Tensor
    diffusion_loss: Tensor | None = None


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
        self,
        x: Tensor,
        mask: Tensor | None = None,
        emb: Tensor | None = None,
        time_emb: Tensor | None = None,
    ) -> Tensor:
        B, T, C = x.shape
        N = T // self.block_size
        BN = B * N
        out = x.view(B, N, self.block_size, C)
        out = out.view(BN, self.block_size, C)
        if mask is not None:
            mask = mask.view(BN, self.block_size)
        if time_emb is not None:
            out = out + time_emb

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
        self,
        x: Tensor,
        mask: Tensor | None = None,
        emb: Tensor | None = None,
        time_emb: Tensor | None = None,
    ) -> Tensor:
        out = x + self.transform(x, mask, emb, time_emb)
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
        time_emb: Tensor | None = None,
    ) -> Tensor:
        B, T, C = x.shape
        BT = B * T
        out = x.unsqueeze(2).expand(B, T, self.block_size, C)

        out = out.view(BT, -1, C)
        if time_emb is not None:
            out = out + time_emb
        for layer in self.layers:
            out = layer(out)

        out = out.contiguous().view(B, T * self.block_size, C)

        if prev is not None:
            out = out + self.cross_transformer(out, prev)

        return out


@component
class DiffusionRHLM(nn.Module, Model[DiffusionRHLMConfig, TextSequenceBatch, Output]):
    def __init__(
        self,
        cfg: DiffusionRHLMConfig,
        device: torch.device,
        dtype: torch.dtype,
        *,
        output: str | None = None,
        hidden_cutoff: int | None = None,
    ):
        super().__init__()
        self.cfg: DiffusionRHLMConfig = cfg
        self.device = device
        self.dtype = dtype
        self._tokenizer: DiffusionRHLMTokenizer | None = None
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

        # Diffusion state. t_first is the highest step distance used by the
        # first pass; sampling steps default to the full schedule.
        self.t_first: int = cfg.t_first if cfg.t_first is not None else cfg.n_steps - 1
        self.n_sampling_steps: int = (
            cfg.n_sampling_steps if cfg.n_sampling_steps is not None else cfg.n_steps
        )
        self.register_buffer(
            "alpha_bar",
            self._build_alpha_bar(cfg.n_steps, cfg.time_schedule).to(device=device),
            persistent=False,
        )
        # One time embedding table per cycle, for the encoder and decoder.
        self.encoder_time_emb = nn.ModuleList(
            [
                nn.Embedding(cfg.n_steps, cfg.d_model, device=device, dtype=dtype)
                for _ in range(cfg.n_cycles)
            ]
        )
        self.decoder_time_emb = nn.ModuleList(
            [
                nn.Embedding(cfg.n_steps, cfg.d_model, device=device, dtype=dtype)
                for _ in range(cfg.n_cycles)
            ]
        )

    def scale_clamp(self, value: Tensor) -> Tensor:
        return torch.sigmoid(value) * self.scale_max

    @staticmethod
    def _build_alpha_bar(n_steps: int, schedule: str) -> Tensor:
        """Monotone alpha_bar of shape (n_steps,), alpha_bar[0] = 1 (clean)."""
        denom = max(n_steps - 1, 1)
        steps = torch.arange(n_steps, dtype=torch.float64)
        if schedule == "cosine":
            s = 0.008
            f = torch.cos((steps / denom + s) / (1 + s) * math.pi / 2) ** 2
            alpha_bar = f / f[0]
        else:
            alpha_bar = 1.0 - steps / denom
        return alpha_bar.clamp(min=1e-8, max=1.0).float()

    def _alpha_bar_at(self, t: int | Tensor, ref: Tensor) -> Tensor:
        return self.alpha_bar[t].to(dtype=ref.dtype)

    @staticmethod
    def _time_embedding(table: nn.Embedding, t: int | Tensor) -> Tensor:
        """Embed one timestep, accepting an int or a 0-dim tensor index."""
        idx = t if isinstance(t, Tensor) else torch.tensor(int(t), dtype=torch.long)
        return table(idx.to(device=table.weight.device, dtype=torch.long))

    def _distort(self, x: Tensor, t: int | Tensor) -> Tensor:
        """DDPM forward noising: x_t = sqrt(a) x + sqrt(1 - a) eps."""
        a = self._alpha_bar_at(t, x)
        eps = torch.randn_like(x)
        return a.sqrt() * x + (1.0 - a).sqrt() * eps

    @property
    def output_shape(self) -> tuple[int, ...]:
        """Stored-value shape for ``self.output`` and ``self.hidden_cutoff``.

        Derived from the config (``d_model``, ``max_len``, ``block_widths``,
        ``n_cycles``) without running the model, so the embedding pipeline can
        build a static polars ``Array`` dtype before ``encode`` is called.
        """
        return diffusion_output_shape_for(
            output=self.output,
            hidden_cutoff=self.hidden_cutoff,
            n_cycles=self.cfg.n_cycles,
            d_model=self.cfg.d_model,
            max_len=self.cfg.max_len,
            block_widths=self.cfg.block_widths,
        )

    def _encode_cycles(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        times: Tensor | list[int] | None = None,
        cross_inputs: list[Tensor | None] | None = None,
    ) -> list[Tensor]:
        """Run the encoder cycles, one top-level hidden per cycle.

        ``times`` is one value per cycle; ``cross_inputs[i]`` overrides the
        cross-attention context for cycle ``i > 0`` (cycle 0 reads ``x``).
        """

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
        states: list[Tensor] = []
        for i, cycle in enumerate(self.encoder_cycles):
            time_emb = None
            if times is not None:
                time_emb = self._time_embedding(self.encoder_time_emb[i], times[i])
            for j, layer in enumerate(cycle):
                if i == 0:
                    latent[j] = layer.transform(latent[j], masks[j], time_emb=time_emb)
                    latent.append(layer.reduce(latent[j], masks[j]))
                elif i > 0:
                    if cross_inputs is not None and cross_inputs[i] is not None:
                        context = cross_inputs[i]
                    else:
                        context = states[i - 1]
                    tmp = layer.transform(
                        latent[j], masks[j], emb=context, time_emb=time_emb
                    )
                    tmp = nn.functional.layer_norm(tmp, (tmp.size(-1),))

                    tmp = tmp * self.scale_clamp(self.encode_scales[j])

                    rdce = layer.reduce(latent[j], masks[j])
                    if time_emb is not None:
                        # Condition the pooled state as well. Cycle 0 reduces
                        # the time-conditioned transform, but this branch
                        # reduces the pre-update state, so the cycle's time
                        # embedding would never reach the returned hidden.
                        rdce = rdce + time_emb
                    rdce = nn.functional.layer_norm(rdce, (rdce.size(-1),))

                    rdce = rdce * self.scale_clamp(self.encode_scales[j])

                    latent[j] = latent[j] + tmp
                    latent[j + 1] = latent[j + 1] + rdce

            states.append(latent[-1])

        return states

    def _encode(self, x: Tensor, mask: Tensor | None = None) -> list[Tensor]:
        return list(reversed(self._encode_cycles(x, mask)))

    def _get_tokenizer(
        self, tokenizer: DiffusionRHLMTokenizer | None
    ) -> DiffusionRHLMTokenizer:
        if tokenizer is not None:
            return tokenizer
        if self._tokenizer is None:
            self._tokenizer = DiffusionRHLMTokenizer(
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
        tokenizer: DiffusionRHLMTokenizer | None = None,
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

    def _decode_cycles(
        self,
        emb: list[Tensor],
        times: Tensor | list[int] | None = None,
        cross_inputs: list[Tensor | None] | None = None,
    ) -> list[Tensor]:
        """Run the decoder cycles, one top-level hidden per cycle."""
        latent: list[Tensor] = []
        states: list[Tensor] = []
        for i, cycle in enumerate(self.decoder_cycles):
            time_emb = None
            if times is not None:
                time_emb = self._time_embedding(self.decoder_time_emb[i], times[i])
            for j, layer in enumerate(cycle):
                if cross_inputs is not None and cross_inputs[i] is not None:
                    prev = cross_inputs[i]
                elif i > 0:
                    prev = latent[j]
                else:
                    prev = None
                if i == 0 and j == 0:
                    latent.append(layer(emb[i], time_emb=time_emb))
                elif i == 0 and j > 0:
                    latent.append(layer(latent[j - 1], time_emb=time_emb))
                elif i > 0 and j == 0:
                    tmp = layer(emb[i], prev=prev, time_emb=time_emb)

                    tmp = nn.functional.layer_norm(tmp, (tmp.size(-1),))
                    latent[j] = latent[j] + tmp

                elif i > 0 and j > 0:
                    tmp = layer(latent[j - 1], prev=prev, time_emb=time_emb)

                    tmp = nn.functional.layer_norm(tmp, (tmp.size(-1),))

                    latent[j] = latent[j] + tmp

            states.append(latent[-1])

        return states

    def decode(self, emb: list[Tensor]) -> Tensor:
        states = self._decode_cycles(emb)
        logits = self.head(states[-1])
        return logits

    def forward(
        self,
        batch: TextSequenceBatch,
        times: Tensor | None = None,
        step_sizes: list[int] | None = None,
    ) -> Output:
        """Branch between the training and inference pathways.

        ``times`` is one diffusion step per cycle and is required for
        training. ``step_sizes`` overrides the inference timestep schedule.
        """
        if self.training:
            return self._train_forward(batch, times)
        return self._inference_forward(batch, step_sizes=step_sizes)

    def _train_forward(
        self, batch: TextSequenceBatch, times: Tensor | None
    ) -> Output:
        if times is None:
            raise ValueError("times is required for the training forward pass")
        n = self.cfg.n_cycles
        first_times = [self.t_first] * n
        x = self.embed(batch.x)

        # First pass: clean targets and the logits for the cross-entropy loss.
        enc_targets = self._encode_cycles(x, batch.mask, times=first_times)
        emb_clean = list(reversed(enc_targets))
        dec_targets = self._decode_cycles(emb_clean, times=first_times)
        logits = self.head(dec_targets[-1])

        # Second pass: teacher-forced denoising, inputs only.
        distorted_x = self._distort(x, times[0])
        enc_cross: list[Tensor | None] = [None] * n
        for i in range(1, n):
            enc_cross[i] = self._distort(enc_targets[i - 1].detach(), times[i - 1])
        enc_preds = self._encode_cycles(
            distorted_x, batch.mask, times=times, cross_inputs=enc_cross
        )

        enc_loss: Tensor | None = None
        for i in range(n):
            term = F.mse_loss(enc_preds[i], enc_targets[i].detach())
            enc_loss = term if enc_loss is None else enc_loss + term

        dec_cross: list[Tensor | None] = [None] * n
        for i in range(1, n):
            dec_cross[i] = self._distort(dec_targets[i - 1].detach(), times[i - 1])
        # Detach the first-pass encoder states feeding the second pass so the
        # denoising loss trains the denoiser, not the first pass.
        emb_second = [e.detach() for e in emb_clean]
        dec_preds = self._decode_cycles(
            emb_second, times=times, cross_inputs=dec_cross
        )

        dec_loss: Tensor | None = None
        for i in range(n):
            term = F.mse_loss(dec_preds[i], dec_targets[i].detach())
            dec_loss = term if dec_loss is None else dec_loss + term

        if enc_loss is None or dec_loss is None:
            raise RuntimeError("Diffusion loss needs at least one cycle")
        return Output(logits=logits, diffusion_loss=enc_loss + dec_loss)

    def _sampling_timesteps(self, step_sizes: list[int] | None = None) -> list[int]:
        """Descending timestep subsequence from n_steps - 1 down to 0.

        ``step_sizes`` overrides the subsequence when supplied. The default
        comes from ``n_sampling_steps``; ``sampling_schedule`` chooses between
        even spacing in time (linear) and even spacing in alpha_bar (cosine).
        """
        if step_sizes is not None:
            return [int(s) for s in step_sizes]
        n = min(self.n_sampling_steps, self.cfg.n_steps)
        if n <= 1:
            return [self.cfg.n_steps - 1, 0]
        if self.cfg.sampling_schedule == "cosine":
            a = self.alpha_bar.detach().to("cpu", dtype=torch.float64)
            targets = torch.linspace(float(a[0]), float(a[-1]), n)
            raw = torch.searchsorted(-a, -targets).clamp(0, self.cfg.n_steps - 1)
            raw_list = [int(v) for v in raw.long().tolist()]
        else:
            raw_list = [
                int(v)
                for v in torch.linspace(self.cfg.n_steps - 1, 0, n)
                .round()
                .long()
                .tolist()
            ]
        schedule = sorted(set(raw_list), reverse=True)
        if schedule[0] != self.cfg.n_steps - 1:
            schedule.insert(0, self.cfg.n_steps - 1)
        if schedule[-1] != 0:
            schedule.append(0)
        return schedule

    def _denoise_estimate(self, x_t: Tensor, mask: Tensor | None, t: int) -> Tensor:
        """Clean token-level estimate for the DDIM update.

        ASSUMPTION: the estimate is the final decoder hidden produced by
        running the cycle stacks at timestep ``t``. It is shape-compatible
        with the token-level ``x_t`` that DDIM updates.
        """
        n = self.cfg.n_cycles
        times = [t] * n
        enc_states = self._encode_cycles(x_t, mask, times=times)
        dec_states = self._decode_cycles(list(reversed(enc_states)), times=times)
        return dec_states[-1]

    def _inference_forward(
        self, batch: TextSequenceBatch, step_sizes: list[int] | None = None
    ) -> Output:
        x = self.embed(batch.x)
        schedule = self._sampling_timesteps(step_sizes)
        a = self.alpha_bar.to(dtype=x.dtype)

        t0 = schedule[0]
        eps = torch.randn_like(x)
        x_t = a[t0].sqrt() * x + (1.0 - a[t0]).sqrt() * eps

        # DDIM update, scaled by the schedule step size. eta = 0 is the
        # deterministic update; eta > 0 adds the DDPM variance term.
        eta = float(self.cfg.sampling_eta)
        for k in range(len(schedule) - 1):
            t = schedule[k]
            t_prev = schedule[k + 1]
            a_t = a[t]
            a_prev = a[t_prev]
            x0_hat = self._denoise_estimate(x_t, batch.mask, t)
            eps = (x_t - a_t.sqrt() * x0_hat) / (1.0 - a_t).sqrt()
            sigma = (
                eta
                * ((1.0 - a_prev) / (1.0 - a_t)).sqrt()
                * (1.0 - a_t / a_prev).sqrt()
            )
            noise = torch.randn_like(x_t) if eta > 0.0 else torch.zeros_like(x_t)
            x_t = (
                a_prev.sqrt() * x0_hat
                + (1.0 - a_prev - sigma * sigma).clamp(min=0.0).sqrt() * eps
                + sigma * noise
            )

        # Final decode of the denoised token-level state.
        n = self.cfg.n_cycles
        emb_final = list(
            reversed(self._encode_cycles(x_t, batch.mask, times=[schedule[-1]] * n))
        )
        logits = self.decode(emb_final)
        return Output(logits=logits)


def _smoke_test() -> None:
    """Tiny CPU forward checks for training and inference.

    Call this directly, or via ``python -m models.diffusion_rhlm``: the
    module-level guard handles runpy re-execution around the ``@component``
    decorator.
    """
    cfg = DiffusionRHLMConfig(
        n_cycles=2,
        n_heads=2,
        block_widths=[2, 2],
        layers=[["GRU", "T"], ["GRU", "T"]],
        mamba_cfg={"d_model": 16, "d_state": 4, "d_conv": 2, "expand": 2},
        n_out=32,
        d_model=16,
        d_hidden=32,
        bias=True,
        scale_max=1.0,
        scale_init=0.0,
        dropout=0.0,
        max_len=8,
        vocab_size=32,
        pad_id=0,
        n_steps=8,
    )
    device = torch.device("cpu")
    dtype = torch.float32
    model = DiffusionRHLM(cfg=cfg, device=device, dtype=dtype)
    b, t = 2, 8
    batch = TextSequenceBatch(
        id=torch.zeros(b),
        x=torch.randint(0, cfg.vocab_size, (b, t)),
        y=torch.randint(0, cfg.vocab_size, (b, t)),
        mask=torch.ones(b, t, dtype=torch.bool),
    )
    times = torch.randint(1, cfg.n_steps, (cfg.n_cycles,))
    model.train()
    out = model.forward(batch, times)
    assert out.logits.shape == (b, t, cfg.n_out), out.logits.shape
    assert out.diffusion_loss is not None, "missing diffusion_loss"
    assert torch.isfinite(out.diffusion_loss).all(), "non-finite diffusion_loss"
    # Both objectives share one backward: the strategy sums the reconstruction
    # loss and the model's diffusion term before calling backward.
    ce = F.cross_entropy(out.logits.reshape(-1, cfg.n_out), batch.y.reshape(-1))
    (ce + out.diffusion_loss).backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no gradients flowed through the summed loss"
    assert all(torch.isfinite(g).all() for g in grads), "non-finite gradient"
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        out_inf = model.forward(batch)
    assert out_inf.logits.shape == (b, t, cfg.n_out), out_inf.logits.shape
    print(
        "diffusion_rhlm smoke ok",
        tuple(out.logits.shape),
        float(out.diffusion_loss.detach()),
    )


if __name__ == "__main__":
    _smoke_test()
