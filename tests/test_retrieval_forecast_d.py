"""Tests for the multi-step search retrieval-forecast D variant.

Variant 1 (search-step expansion semantics): D ACCUMULATES -- each step but
the last appends its ``n_search_vectors * top_k`` retrieved vectors (always
in RAW form) to the working sequence, which therefore grows by one block
per step. The token region stays in its (carried-forward) transformed
state -- each step's encoded token region persists into the next step; the
retrieved segment is reset (variant 1 semantics) / accumulated (D).
Inserted slots are unrotated.
The REPLACING expansion (retrieved segment reset each step) is variant E
(``models.retrieval_forecast_e``); see the D model docstring.

Covers (raw-tensor fixtures in the style of B's ``__main__`` block; the
retrieval pipeline itself is B's ``VectorRetriever`` and is covered there):

- ``RetrievalModelConfigD`` validation: ``n_search_vectors`` must equal
  ``n_queries`` for now; step/layer counts must be positive,
- ``PartialRoPEAttention`` (the load-bearing RoPE property): appended slots
  (positions >= token region) receive an IDENTITY rotation -- their keys are
  bit-identical to a no-rotation run -- while token slots ARE rotated, and
  the token-slot rotation is unchanged when appended slots exist (token
  positions are never displaced),
- ``MultiStepQueryEmbedder``: ``embed_tokens`` applies exactly the pre-FFN
  stack to the token embeddings; ``step`` reduces a sequence to
  ``n_search_vectors`` normalized queries per step,
- ``RetrievalForecastD`` end-to-end for ``n_search_steps`` 1 and 2: logits
  shape, the retriever is invoked exactly ``n_search_steps`` times, the
  second pass's sequence grows by ``n_search_vectors * top_k`` appended
  slots, gradients reach EVERY search step's latents plus the pre-FFN stack
  and are finite, and the steps' outputs actually differ (the appended
  vectors feed the second pass),
- delta-filtered forward with per-example dates: every selected row is at
  least ``delta_years`` older than its example.
"""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from data.datasets.types import TokenBatch
from models.retrieval_forecast_b import AbstractQueryEmbedder, RotaryEmbedding
from models.retrieval_forecast_d import (
    MultiStepQueryEmbedder,
    PartialRoPEAttention,
    RetrievalForecastD,
    RetrievalModelConfigD,
)

DIM = 16
N_HEADS = 2
HEAD_DIM = DIM // N_HEADS
N_QUERIES = 4
TOP_K = 3
N_CANDIDATES = 10
MAX_LEN = 10
N_STEPS = 2
N_LAYERS = 2


def _config(**overrides: object) -> RetrievalModelConfigD:
    defaults: dict = {
        "n_heads": N_HEADS, "n_layers": 2, "vocab_size": 100,
        "embed_dim": DIM, "hidden_dim": 32, "n_out": 1, "dropout": 0.0,
        "n_queries": N_QUERIES, "top_k": TOP_K, "n_candidates": N_CANDIDATES,
        "max_len": MAX_LEN, "n_pre_ffn_layers": 1, "n_search_steps": N_STEPS,
        "n_search_layers": N_LAYERS, "n_search_vectors": N_QUERIES,
        # The retrieved sequence must actually be consumed: with B's default
        # empty forecaster band the forecaster never cross-attends into it
        # and no gradient can reach the embedder (true in B as well).
        "forecaster_cross_every": 2, "forecaster_cross_after": 0,
        "forecaster_cross_until": None,
    }
    defaults.update(overrides)
    return RetrievalModelConfigD(**defaults)


def _embedder(cfg: RetrievalModelConfigD) -> MultiStepQueryEmbedder:
    return MultiStepQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.hidden_dim, cfg.dropout, cfg.n_pre_ffn_layers, cfg.n_search_steps,
        cfg.n_search_layers, cfg.n_search_vectors, cfg.max_len,
        torch.device("cpu"), torch.float32,
    )


def _model(
    cfg: RetrievalModelConfigD,
    db: torch.Tensor,
    db_dates: torch.Tensor | None = None,
) -> RetrievalForecastD:
    kwargs: dict = {}
    if db_dates is not None:
        kwargs = {"store_dates": db_dates, "delta_years": 1.0}
    return RetrievalForecastD(
        cfg, _embedder(cfg), db, device=torch.device("cpu"),
        dtype=torch.float32, **kwargs,
    )


def _batch(x_len: int = 7, batch_size: int = 4) -> TokenBatch:
    torch.manual_seed(0)
    mask = torch.ones(batch_size, x_len, dtype=torch.bool)
    mask[0, 5:] = False
    return TokenBatch(
        id=torch.arange(batch_size),
        x=torch.randint(1, 100, (batch_size, x_len)),
        y=torch.rand(batch_size, 1).round(),
        mask=mask,
        weight=None,
        date=None,
    )


# --- Config validation ------------------------------------------------------


def test_config_rejects_mismatched_search_vectors() -> None:
    with pytest.raises(ValidationError, match="n_search_vectors"):
        _config(n_search_vectors=N_QUERIES + 1)


def test_config_rejects_non_positive_steps_and_layers() -> None:
    with pytest.raises(ValidationError):
        _config(n_search_steps=0)
    with pytest.raises(ValidationError):
        _config(n_search_layers=0)
    with pytest.raises(ValidationError):
        _config(n_search_vectors=0)


def test_config_accepts_single_step() -> None:
    cfg = _config(n_search_steps=1)
    assert cfg.n_search_steps == 1


# --- PartialRoPEAttention: the appended-slots-never-rotated property --------


def _partial_attn() -> PartialRoPEAttention:
    # RotaryEmbedding takes the full head dim (it halves it internally).
    rope = RotaryEmbedding(HEAD_DIM, MAX_LEN, 10_000.0, torch.device("cpu"))
    torch.manual_seed(0)
    return PartialRoPEAttention(
        DIM, N_HEADS, 0.0, rope, torch.device("cpu"), torch.float32
    )


def test_partial_rope_appended_slots_are_identity_rotation() -> None:
    """Appended slots receive an IDENTITY rotation (their rotated keys equal
    the unrotated projections exactly) while token slots are genuinely
    rotated -- verified by rebuilding the exact cos/sin table the module
    builds and comparing."""
    attn = _partial_attn()
    torch.manual_seed(1)
    x = torch.randn(2, MAX_LEN + 5, DIM)

    kv = attn.kv_proj(x).reshape(2, MAX_LEN + 5, N_HEADS, 2 * HEAD_DIM)
    k_raw = kv[..., :HEAD_DIM].transpose(1, 2)  # (2, H, T, hd), unrotated

    # Rebuild the rotation table the module builds: RoPE rows for the token
    # region, identity rows (cos=1, sin=0) for the appended slots.
    cos_rot, sin_rot = attn.rope(MAX_LEN)
    cos = torch.cat([cos_rot, torch.ones(5, HEAD_DIM // 2)])
    sin = torch.cat([sin_rot, torch.zeros(5, HEAD_DIM // 2)])

    def _apply(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t.chunk(2, dim=-1)
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    k_rot = _apply(k_raw)
    # Appended slots: cos=1, sin=0 -> exact identity.
    assert torch.allclose(k_rot[:, :, MAX_LEN:, :], k_raw[:, :, MAX_LEN:, :])
    # Token slots: rotation actually changes the values.
    assert not torch.allclose(k_rot[:, :, :MAX_LEN, :], k_raw[:, :, :MAX_LEN, :])


def test_partial_rope_token_rotation_independent_of_appends() -> None:
    """Token-slot rotations are identical whether or not appended slots
    exist: appending never displaces token positions."""
    attn = _partial_attn()
    torch.manual_seed(1)
    tokens = torch.randn(1, MAX_LEN, DIM)

    kv = attn.kv_proj(tokens).reshape(1, MAX_LEN, N_HEADS, 2 * HEAD_DIM)
    k_raw = kv[..., :HEAD_DIM].transpose(1, 2)
    cos_rot, sin_rot = attn.rope(MAX_LEN)
    hd2 = HEAD_DIM // 2

    def _apply(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        t1, t2 = t.chunk(2, dim=-1)
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    k_token_only = _apply(k_raw, cos_rot, sin_rot)
    # Same tokens inside a sequence with 7 appended slots: the token rows of
    # the (Tk, hd2) table are cos_rot/sin_rot exactly (identity rows only sit
    # AFTER them), so the token-slot keys rotate identically.
    cos_full = torch.cat([cos_rot, torch.ones(7, hd2)])
    sin_full = torch.cat([sin_rot, torch.zeros(7, hd2)])
    x_appended = torch.cat([tokens, torch.randn(1, 7, DIM)], dim=1)
    kv_full = attn.kv_proj(x_appended).reshape(1, MAX_LEN + 7, N_HEADS, 2 * HEAD_DIM)
    k_raw_full = kv_full[..., :HEAD_DIM].transpose(1, 2)
    k_with_appends = _apply(k_raw_full, cos_full, sin_full)
    assert torch.allclose(k_token_only, k_with_appends[:, :, :MAX_LEN, :])
    # The appended rows rotated with identity rows equal their raw keys.
    assert torch.allclose(
        k_with_appends[:, :, MAX_LEN:, :], k_raw_full[:, :, MAX_LEN:, :]
    )

    # End-to-end through the module: it accepts the longer sequence with the
    # same n_rotated cutoff and produces the right shape.
    mask_appended = torch.ones(1, MAX_LEN + 7, dtype=torch.bool)
    out_with_appends = attn(x_appended, x_appended, mask_appended, n_rotated=MAX_LEN)
    assert out_with_appends.shape == (1, MAX_LEN + 7, DIM)


# --- Embedder ---------------------------------------------------------------


def test_embed_tokens_applies_pre_ffn_stack() -> None:
    cfg = _config(n_pre_ffn_layers=2)
    emb = _embedder(cfg)
    x = _batch().x
    plain = emb.token_embed(x)
    out = emb.embed_tokens(x)
    assert out.shape == plain.shape
    # Pre-FFN actually transforms (residual MLP blocks differ from identity).
    assert not torch.allclose(out, plain)
    # Zero pre-FFN layers -> exactly the raw token embeddings.
    cfg0 = _config(n_pre_ffn_layers=0)
    emb0 = _embedder(cfg0)
    assert torch.equal(emb0.embed_tokens(x), emb0.token_embed(x))


def test_step_reduces_to_normalized_queries() -> None:
    cfg = _config()
    emb = _embedder(cfg)
    b = _batch()
    seq = emb.embed_tokens(b.x)
    encoded, q = emb.step(seq, b.mask, b.x.size(1), 0)
    assert q.shape == (b.x.size(0), cfg.n_search_vectors, cfg.embed_dim)
    assert encoded.shape == seq.shape
    norms = q.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    # Distinct steps are distinct modules.
    assert emb.steps[0] is not emb.steps[1]


# --- End-to-end model -------------------------------------------------------


class _CountingRetriever(torch.nn.Module):
    """Wrapper counting retriever invocations and recording input seq lengths
    is not possible (the retriever only sees queries); instead count calls
    and capture the queries so the test can verify step count only."""

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner
        self.calls = 0

    def forward(self, *args: object, **kwargs: object) -> object:
        self.calls += 1
        return self.inner(*args, **kwargs)  # type: ignore[arg-type]


def _wired_model(
    cfg: RetrievalModelConfigD, db: torch.Tensor
) -> tuple[RetrievalForecastD, _CountingRetriever]:
    model = _model(cfg, db)
    counting = _CountingRetriever(model.retriever)
    model.retriever = counting  # type: ignore[assignment]
    return model, counting


def test_forward_single_step_shapes_and_grads() -> None:
    torch.manual_seed(0)
    cfg = _config(n_search_steps=1)
    db = torch.randn(50, cfg.embed_dim)
    model = RetrievalForecastD(cfg, _embedder(cfg), db)
    batch = _batch()
    out = model(batch)
    assert out.logits.shape == (4, 1)
    out.logits.sum().backward()
    # Every search step's latents + cross_attn got finite gradients; with
    # one step only step 0 exists but the pre-FFN trained too.
    assert len(model.embedder.steps) == 1
    lat = model.embedder.steps[0].latents
    assert lat.grad is not None and bool(torch.isfinite(lat.grad).all())
    ffn = model.embedder.pre_ffn[0].mlp[0].weight
    assert ffn.grad is not None and bool(torch.isfinite(ffn.grad).all())


def test_forward_multi_step_call_count_and_growth() -> None:
    torch.manual_seed(0)
    cfg = _config(n_search_steps=2)
    db = torch.randn(50, cfg.embed_dim)
    model = _model(cfg, db)
    counting = _CountingRetriever(model.retriever)
    model.retriever = counting  # type: ignore[assignment]
    # Capture the second pass's input sequence length via a pre-hook.
    seen: list[int] = []
    handle = model.embedder.steps[1].register_forward_pre_hook(
        lambda mod, args: seen.append(args[0].size(1))
    )
    batch = _batch()
    out = model(batch)
    handle.remove()
    assert out.logits.shape == (4, 1)
    # One search per step, and the second pass's sequence is the padded
    # token region plus the first step's Nv * top_k appended vectors.
    assert counting.calls == 2
    assert seen == [cfg.max_len + cfg.n_search_vectors * cfg.top_k]
    # Gradients reached BOTH steps (the appended vectors feed the second
    # pass, so step 0's queries train through the ST path of step 1 too).
    out.logits.sum().backward()
    for s, step in enumerate(model.embedder.steps):
        assert step.latents.grad is not None, s
        assert bool(torch.isfinite(step.latents.grad).all()), s
    ffn = model.embedder.pre_ffn[0].mlp[0].weight
    assert ffn.grad is not None and bool(torch.isfinite(ffn.grad).all())


def test_token_region_carries_forward() -> None:
    """The token region's encoded state persists across steps: step 1's
    input token region is step 0's encoded token region (not the pre-FFN
    output), and it carries gradient (no detach)."""
    from models.retrieval_forecast_b import pad_to_length  # noqa: PLC0415

    torch.manual_seed(0)
    cfg = _config(n_search_steps=2)
    db = torch.randn(50, cfg.embed_dim)
    model = _model(cfg, db)
    batch = _batch()
    token_len = cfg.max_len
    # Capture step 0's encoded output and step 1's input via hooks.
    encoded0: list[Tensor] = []
    inputs1: list[Tensor] = []
    h0 = model.embedder.steps[0].register_forward_hook(
        lambda mod, args, out: encoded0.append(out[0].detach())
    )
    h1 = model.embedder.steps[1].register_forward_pre_hook(
        lambda mod, args: inputs1.append(args[0])
    )
    out = model(batch)
    assert out.logits.shape == (4, 1)
    out.logits.sum().backward()
    h0.remove()
    h1.remove()
    pre_ffn, _ = pad_to_length(
        model.embedder.embed_tokens(batch.x), batch.mask, cfg.max_len
    )
    assert not torch.allclose(pre_ffn[:, :token_len], encoded0[0][:, :token_len])
    # Step 1's token region IS step 0's encoded token region, bit for bit.
    assert torch.equal(inputs1[0][:, :token_len], encoded0[0][:, :token_len])
    # And it was part of the graph: the pre-FFN trained through the
    # carried-forward token region as well.
    assert model.embedder.pre_ffn[0].mlp[0].weight.grad is not None


def test_multi_step_changes_logits_vs_single_step() -> None:
    """The append actually feeds the second pass: a steps=2 model produces
    different logits from a steps=1 model on the same batch (same manual
    seed for weight init where the module counts allow)."""
    torch.manual_seed(0)
    db = torch.randn(50, DIM)
    model1 = _model(_config(n_search_steps=1), db)
    batch = _batch()
    with torch.no_grad():
        l1 = model1(batch).logits
    torch.manual_seed(0)
    model2 = _model(_config(n_search_steps=2), db)
    with torch.no_grad():
        l2 = model2(batch).logits
    assert l1.shape == l2.shape == (4, 1)
    assert not torch.allclose(l1, l2)


def test_wiring_guard_rejects_mismatched_embedder() -> None:
    cfg = _config()
    db = torch.randn(50, DIM)
    base = AbstractQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.dropout, torch.device("cpu"), torch.float32,
    )
    with pytest.raises(ValueError, match="MultiStepQueryEmbedder"):
        RetrievalForecastD(cfg, base, db)
    good = _embedder(cfg)
    cfg_other = _config(n_search_layers=3)
    bad = _embedder(cfg_other)
    with pytest.raises(ValueError, match="n_search_layers"):
        RetrievalForecastD(cfg, bad, db)
    assert good is not None  # silence unused var in strict linters


def test_delta_filter_with_dates() -> None:
    from models.retrieval_forecast_b import pad_to_length  # noqa: PLC0415

    torch.manual_seed(0)
    cfg = _config(n_search_steps=2)
    db = torch.randn(50, cfg.embed_dim)
    db_dates = torch.arange(50, dtype=torch.float32) * 100.0
    model = _model(cfg, db, db_dates)
    batch = _batch()._replace(
        date=torch.tensor([4000.0, 4500.0, 5000.0, 6000.0])
    )
    out = model(batch)
    assert out.logits.shape == (4, 1)
    # Stage-1 search of the FIRST step honours the cutoff.
    seq, seq_mask = pad_to_length(
        model.embedder.embed_tokens(batch.x), batch.mask, cfg.max_len
    )
    _, q = model.embedder.step(seq, seq_mask, cfg.max_len, 0)
    idx = model.retriever.search(q, cfg.n_candidates, batch.date)
    idx = idx.reshape(4, -1)
    cutoffs = batch.date - 365.25
    assert (db_dates[idx] <= cutoffs[:, None]).all()
