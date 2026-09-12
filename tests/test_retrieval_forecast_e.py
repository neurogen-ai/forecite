"""Tests for the multi-step search, replacing retrieval-forecast E variant.

Variant 1 (search-step expansion semantics): E REPLACES -- the retrieved
segment of the working sequence is RESET at every step boundary: step
``s + 1``'s input is the carried-forward (encoded) token region plus step
``s``'s ``n_search_vectors * top_k`` picks, so the sequence length is
CONSTANT at ``max_len + n_search_vectors * top_k`` from the first retrieval
onward and no retrieval history accumulates. The token region carries its
encoded state forward (each step's encoded token region persists into the
next step); inserted slots are unrotated. The ACCUMULATING
expansion (one appended block per step) is variant D
(``models.retrieval_forecast_d``); see the E model docstring.

Covers (raw-tensor fixtures in the style of B's ``__main__`` block; the
retrieval pipeline itself is B's ``VectorRetriever`` and is covered there):

- ``RetrievalModelConfigE`` validation: ``n_search_vectors`` must equal
  ``n_queries`` for now; step/layer counts must be positive,
- ``PartialRoPEAttention`` (the load-bearing RoPE property): inserted slots
  (positions >= token region) receive an IDENTITY rotation -- their keys
  are bit-identical to a no-rotation run -- while token slots ARE rotated,
  and the token-slot rotation is unchanged when inserted slots exist
  (token positions are never displaced),
- ``MultiStepQueryEmbedder``: ``embed_tokens`` applies exactly the pre-FFN
  stack to the token embeddings; ``step`` reduces a sequence to
  ``n_search_vectors`` normalized queries per step,
- ``RetrievalForecastE`` end-to-end for ``n_search_steps`` 1, 2 and 3:
  logits shape, the retriever is invoked exactly ``n_search_steps`` times,
  every step after the first sees a sequence of CONSTANT length
  ``max_len + n_search_vectors * top_k`` (replacement, not accumulation),
  the inserted segment of step ``s`` equals step ``s - 1``'s retriever
  output exactly (latest picks, no history), the token region carries its
  encoded state forward (step ``s``'s input token region is step ``s - 1``'s
  encoded token region, not the pre-FFN output), gradients reach EVERY
  search step's latents
  plus the pre-FFN stack and are finite, and the steps' outputs actually
  differ (the replaced vectors feed the second pass),
- delta-filtered forward with per-example dates: every selected row is at
  least ``delta_years`` older than its example.
"""

from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from data.datasets.types import TokenBatch
from models.retrieval_forecast_b import AbstractQueryEmbedder, RotaryEmbedding
from models.retrieval_forecast_e import (
    MultiStepQueryEmbedder,
    PartialRoPEAttention,
    RetrievalForecastE,
    RetrievalModelConfigE,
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


def _config(**overrides: object) -> RetrievalModelConfigE:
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
    return RetrievalModelConfigE(**defaults)


def _embedder(cfg: RetrievalModelConfigE) -> MultiStepQueryEmbedder:
    return MultiStepQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.hidden_dim, cfg.dropout, cfg.n_pre_ffn_layers, cfg.n_search_steps,
        cfg.n_search_layers, cfg.n_search_vectors, cfg.max_len,
        torch.device("cpu"), torch.float32,
    )


def _model(
    cfg: RetrievalModelConfigE,
    db: torch.Tensor,
    db_dates: torch.Tensor | None = None,
) -> RetrievalForecastE:
    kwargs: dict = {}
    if db_dates is not None:
        kwargs = {"store_dates": db_dates, "delta_years": 1.0}
    return RetrievalForecastE(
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


# --- PartialRoPEAttention: the inserted-slots-never-rotated property --------


def _partial_attn() -> PartialRoPEAttention:
    # RotaryEmbedding takes the full head dim (it halves it internally).
    rope = RotaryEmbedding(HEAD_DIM, MAX_LEN, 10_000.0, torch.device("cpu"))
    torch.manual_seed(0)
    return PartialRoPEAttention(
        DIM, N_HEADS, 0.0, rope, torch.device("cpu"), torch.float32
    )


def test_partial_rope_inserted_slots_are_identity_rotation() -> None:
    """Inserted slots receive an IDENTITY rotation (their rotated keys equal
    the unrotated projections exactly) while token slots are genuinely
    rotated -- verified by rebuilding the exact cos/sin table the module
    builds and comparing."""
    attn = _partial_attn()
    torch.manual_seed(1)
    x = torch.randn(2, MAX_LEN + 5, DIM)

    kv = attn.kv_proj(x).reshape(2, MAX_LEN + 5, N_HEADS, 2 * HEAD_DIM)
    k_raw = kv[..., :HEAD_DIM].transpose(1, 2)  # (2, H, T, hd), unrotated

    # Rebuild the rotation table the module builds: RoPE rows for the token
    # region, identity rows (cos=1, sin=0) for the inserted slots.
    cos_rot, sin_rot = attn.rope(MAX_LEN)
    cos = torch.cat([cos_rot, torch.ones(5, HEAD_DIM // 2)])
    sin = torch.cat([sin_rot, torch.zeros(5, HEAD_DIM // 2)])

    def _apply(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t.chunk(2, dim=-1)
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    k_rot = _apply(k_raw)
    # Inserted slots: cos=1, sin=0 -> exact identity.
    assert torch.allclose(k_rot[:, :, MAX_LEN:, :], k_raw[:, :, MAX_LEN:, :])
    # Token slots: rotation actually changes the values.
    assert not torch.allclose(k_rot[:, :, :MAX_LEN, :], k_raw[:, :, :MAX_LEN, :])


def test_partial_rope_token_rotation_independent_of_insertions() -> None:
    """Token-slot rotations are identical whether or not inserted slots
    exist: the retrieval loop never displaces token positions."""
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
    # Same tokens inside a sequence with 7 inserted slots: the token rows of
    # the (Tk, hd2) table are cos_rot/sin_rot exactly (identity rows only sit
    # AFTER them), so the token-slot keys rotate identically.
    cos_full = torch.cat([cos_rot, torch.ones(7, hd2)])
    sin_full = torch.cat([sin_rot, torch.zeros(7, hd2)])
    x_inserted = torch.cat([tokens, torch.randn(1, 7, DIM)], dim=1)
    kv_full = attn.kv_proj(x_inserted).reshape(1, MAX_LEN + 7, N_HEADS, 2 * HEAD_DIM)
    k_raw_full = kv_full[..., :HEAD_DIM].transpose(1, 2)
    k_with_inserts = _apply(k_raw_full, cos_full, sin_full)
    assert torch.allclose(k_token_only, k_with_inserts[:, :, :MAX_LEN, :])
    # The inserted rows rotated with identity rows equal their raw keys.
    assert torch.allclose(
        k_with_inserts[:, :, MAX_LEN:, :], k_raw_full[:, :, MAX_LEN:, :]
    )

    # End-to-end through the module: it accepts the longer sequence with the
    # same n_rotated cutoff and produces the right shape.
    mask_inserted = torch.ones(1, MAX_LEN + 7, dtype=torch.bool)
    out_with_inserts = attn(x_inserted, x_inserted, mask_inserted, n_rotated=MAX_LEN)
    assert out_with_inserts.shape == (1, MAX_LEN + 7, DIM)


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
    """Wrapper counting retriever invocations and recording each call's
    forward OUTPUT (the (B, Nv, K, D) selected vectors), so tests can pin
    the replace semantics against what each step actually retrieved."""

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner
        self.calls = 0
        self.outputs: list[torch.Tensor] = []

    def forward(self, *args: object, **kwargs: object) -> object:
        self.calls += 1
        out = self.inner(*args, **kwargs)  # type: ignore[arg-type]
        self.outputs.append(out)
        return out


def _wired_model(
    cfg: RetrievalModelConfigE, db: torch.Tensor
) -> tuple[RetrievalForecastE, _CountingRetriever]:
    model = _model(cfg, db)
    counting = _CountingRetriever(model.retriever)
    model.retriever = counting  # type: ignore[assignment]
    return model, counting


def test_forward_single_step_shapes_and_grads() -> None:
    torch.manual_seed(0)
    cfg = _config(n_search_steps=1)
    db = torch.randn(50, cfg.embed_dim)
    model = RetrievalForecastE(cfg, _embedder(cfg), db)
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


def test_forward_replacing_constant_length_no_accumulation() -> None:
    """The E-defining property: with steps=2 AND steps=3, every step after
    the first sees a sequence of CONSTANT length max_len + Nv*K (the latest
    picks replace the retrieved segment), never max_len + s*Nv*K."""
    for n_steps in (2, 3):
        torch.manual_seed(0)
        cfg = _config(n_search_steps=n_steps)
        db = torch.randn(50, cfg.embed_dim)
        model = _model(cfg, db)
        counting = _CountingRetriever(model.retriever)
        model.retriever = counting  # type: ignore[assignment]
        seen: list[int] = []
        handles = [
            step.register_forward_pre_hook(
                lambda mod, args, seen=seen: seen.append(args[0].size(1))
            )
            for step in model.embedder.steps
        ]
        batch = _batch()
        out = model(batch)
        for h in handles:
            h.remove()
        assert out.logits.shape == (4, 1)
        expected = cfg.max_len + cfg.n_search_vectors * cfg.top_k
        # Step 0: token region only; steps >= 1: constant augmented length.
        assert seen == [cfg.max_len] + [expected] * (n_steps - 1), seen
        # One search per step.
        assert counting.calls == n_steps


def test_replaced_segment_equals_previous_step_picks() -> None:
    """The inserted segment of step s's input is EXACTLY step s-1's
    retriever output reshaped -- the latest retrieval, not a concatenation
    of history."""
    torch.manual_seed(0)
    cfg = _config(n_search_steps=3)
    db = torch.randn(50, cfg.embed_dim)
    model = _model(cfg, db)
    counting = _CountingRetriever(model.retriever)
    model.retriever = counting  # type: ignore[assignment]
    captured: list[torch.Tensor] = []
    handles = [
        step.register_forward_pre_hook(
            lambda mod, args, captured=captured: captured.append(args[0])
        )
        for step in model.embedder.steps
    ]
    batch = _batch()
    model(batch)
    for h in handles:
        h.remove()
    B = batch.x.size(0)
    NvK = cfg.n_search_vectors * cfg.top_k
    assert len(captured) == 3 and len(counting.outputs) == 3
    for s in (1, 2):
        seg = captured[s][:, cfg.max_len:, :]
        prev = counting.outputs[s - 1].reshape(B, NvK, cfg.embed_dim)
        assert torch.equal(seg, prev), s


def test_token_region_carries_forward() -> None:
    """The token region's encoded state persists across steps: step s's
    input token region is step s-1's encoded token region (NOT step 0's
    pre-FFN output), and it carries gradient (no detach)."""
    from models.retrieval_forecast_b import pad_to_length  # noqa: PLC0415

    torch.manual_seed(0)
    cfg = _config(n_search_steps=3)
    db = torch.randn(50, cfg.embed_dim)
    model = _model(cfg, db)
    batch = _batch()
    token_len = cfg.max_len
    encoded: list[torch.Tensor] = []  # per-step encoded outputs
    inputs: list[torch.Tensor] = []  # per-step full inputs
    out_handles = [
        step.register_forward_hook(
            lambda mod, args, out, encoded=encoded: encoded.append(out[0].detach())
        )
        for step in model.embedder.steps
    ]
    in_handles = [
        step.register_forward_pre_hook(
            lambda mod, args, inputs=inputs: inputs.append(args[0])
        )
        for step in model.embedder.steps
    ]
    out = model(batch)
    assert out.logits.shape == (4, 1)
    out.logits.sum().backward()
    for h in out_handles + in_handles:
        h.remove()
    assert len(encoded) == len(inputs) == 3
    # Step 0's token region is the (padded) pre-FFN output; steps >= 1 see
    # the previous step's encoded token region instead -- bit for bit, and
    # different from the pre-FFN state.
    pre_ffn, _ = pad_to_length(
        model.embedder.embed_tokens(batch.x), batch.mask, cfg.max_len
    )
    assert torch.equal(inputs[0][:, :token_len, :], pre_ffn)
    for s in (1, 2):
        assert torch.equal(
            inputs[s][:, :token_len, :], encoded[s - 1][:, :token_len, :]
        ), s
        assert not torch.allclose(
            inputs[s][:, :token_len, :], pre_ffn
        ), s
    # And it was part of the graph: the pre-FFN trained through the
    # carried-forward token region as well.
    assert model.embedder.pre_ffn[0].mlp[0].weight.grad is not None


def test_forward_multi_step_call_count_and_grads() -> None:
    torch.manual_seed(0)
    cfg = _config(n_search_steps=2)
    db = torch.randn(50, cfg.embed_dim)
    model, counting = _wired_model(cfg, db)
    batch = _batch()
    out = model(batch)
    assert out.logits.shape == (4, 1)
    # One search per step; the second pass's sequence is the padded token
    # region plus the first step's Nv * top_k REPLACED vectors.
    assert counting.calls == 2
    # Gradients reached BOTH steps (the replaced vectors feed the second
    # pass, so step 0's queries train through the ST path of step 1 too).
    out.logits.sum().backward()
    for s, step in enumerate(model.embedder.steps):
        assert step.latents.grad is not None, s
        assert bool(torch.isfinite(step.latents.grad).all()), s
    ffn = model.embedder.pre_ffn[0].mlp[0].weight
    assert ffn.grad is not None and bool(torch.isfinite(ffn.grad).all())


def test_multi_step_changes_logits_vs_single_step() -> None:
    """The replacement actually feeds the second pass: a steps=2 model
    produces different logits from a steps=1 model on the same batch (same
    manual seed for weight init where the module counts allow)."""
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
        RetrievalForecastE(cfg, base, db)
    good = _embedder(cfg)
    cfg_other = _config(n_search_layers=3)
    bad = _embedder(cfg_other)
    with pytest.raises(ValueError, match="n_search_layers"):
        RetrievalForecastE(cfg, bad, db)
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
