"""Canonical-batch conformance for the surviving ``@component`` classifiers.

Each model migrated to the protocol contract (plan 1.4.1) must accept a
synthetic :class:`TokenBatch` and return an output exposing ``.logits`` of
shape ``(B, n_out)``. This replaces the coverage the pre-1.0 batch-conformance
module provided for :class:`TransformerClass` and :class:`RHLMClass`; that
module was deleted with the removed retrieval/LM models, so only the surviving
classifiers are asserted here.
"""

from __future__ import annotations

import torch
from torch import Tensor

from neurogen.data.datasets.types import TokenBatch
from neurogen.models.rhlm_class import RHLMClass, RHLMClassConfig
from neurogen.models.transformer_class import ModelConfig, TransformerClass

B = 4
T = 8
VOCAB = 64


def synthetic_token_batch() -> TokenBatch:
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(0, VOCAB, (B, T), generator=generator)
    # Left-pad half of each row so the key-padding mask is exercised.
    lengths = torch.randint(T // 2, T + 1, (B,), generator=generator)
    mask = torch.arange(T)[None, :] < lengths[:, None]
    x = x * mask  # pad positions become id 0
    return TokenBatch(
        id=torch.arange(B),
        x=x,
        y=torch.randint(0, 2, (B, 1), generator=generator).float(),
        mask=mask,
        weight=None,
    )


def check_logits(out: object, n_out: int) -> None:
    logits = getattr(out, "logits", None)
    assert isinstance(logits, Tensor), f"expected .logits tensor, got {type(out)}"
    assert logits.shape == (B, n_out), f"bad logits shape {tuple(logits.shape)}"


def test_transformer_class_conforms() -> None:
    config = ModelConfig(
        n_heads=2,
        n_layers=2,
        vocab_size=VOCAB,
        embed_dim=16,
        hidden_dim=32,
        n_out=1,
        dropout=0.01,
    )
    model = TransformerClass(config, torch.device("cpu"), torch.float32)
    model.eval()
    with torch.no_grad():
        out = model.forward(synthetic_token_batch())
    check_logits(out, config.n_out)


def test_rhlm_class_conforms() -> None:
    """The RHLM classifier on the canonical batch contract: a synthetic
    TokenBatch in, (B, n_out) logits out (no decoder, attention pool only)."""
    config = RHLMClassConfig(
        n_cycles=2,
        n_heads=2,
        block_widths=[2, 2],
        layers=[["GRU", "T"], ["GRU", "T"]],
        mamba_cfg={"d_model": 16, "d_state": 8, "d_conv": 2, "expand": 2},
        n_out=1,
        d_model=16,
        d_hidden=32,
        bias=True,
        scale_max=1.0,
        scale_init=0.0,
        dropout=0.01,
        max_len=T,
        vocab_size=VOCAB,
        pad_id=0,
    )
    model = RHLMClass(cfg=config, device=torch.device("cpu"), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        out = model.forward(synthetic_token_batch())
    check_logits(out, config.n_out)
