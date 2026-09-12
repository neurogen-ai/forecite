"""Tests for the v2.6.0 retrieval-forecast C variant (text retrieval).

Covers:

- ``VectorStoreDataset`` with ``text_cols``: texts equal the fixture rows'
  concatenated tokens (same concat semantics as TextTokenDataset),
  head-truncation + padding, row alignment with the db after ``max_rows``
  subsampling (sample seed 0), and the ``text_cols``/``text_max_len``
  pairing validator,
- ``TextVectorRetriever.pick``: hard picks equal the picks implied by B's
  ``VectorRetriever`` forward on the same fixture (each returned vector
  matched back to its nearest pool row, as
  ``tests/test_retrieval_store.py::_picks_of`` does), the delta recency
  filter holds (including the ladder-relaxed case), and picks are distinct
  per query,
- ``RetrievalModelConfigC`` defaults/validation and the model's
  store_texts-shape + dim guards,
- ``RetrievedTextEncoder``: output shape, all-pad doc -> zeroed slots and no
  NaN, gradient flow to the token embedding and blocks,
- ``RetrievalForecastC`` end-to-end: logits shape, gradients reach the text
  encoder and forecaster while the embedder intentionally receives NO grad
  through retrieval (text gather is non-differentiable; pinned property),
  forecaster cross-attention schedule placement, kv length
  ``N * top_k * contract_len`` and its validity mask,
- end-to-end delta-filtered forward with per-example dates: every pick is at
  least ``delta_years`` older than its example, and the encoder consumes the
  gathered texts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl
import pytest
import torch
from pydantic import ValidationError

from data.datasets.retrieval_dataset import (
    VectorStoreDataset,
    VectorStoreDatasetConfig,
)
from data.datasets.types import TokenBatch
from models.retrieval_forecast_b import DeepQueryEmbedder, VectorRetriever
from models.retrieval_forecast_c import (
    RetrievalForecastC,
    RetrievalModelConfigC,
    RetrievedTextEncoder,
    TextVectorRetriever,
)

DIM = 8
_TOP_K = 3


@dataclass(frozen=True)
class _LocalSource:
    """Minimal DataSource resolving to a prepared directory."""

    path: Path

    @property
    def backend(self) -> str:
        return "local"

    def resolve(self) -> Path:
        return self.path


def _write_store_parquet(path: Path, n: int = 24) -> None:
    """24 rows, dim-8 embeddings, token texts, dates spaced 90 days from
    2000-01-01. Title tokens are 3, abstract tokens 5 per row, so the
    concatenated text is 8 tokens (truncation and padding both exercisable)."""
    path.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(0)
    emb = torch.randn(n, DIM, generator=gen)
    start = date(2000, 1, 1)
    rows = {
        "id": list(range(n)),
        "title_tokens": [[1 + i, 2 + i, 3 + i] for i in range(n)],
        "abstract_tokens": [
            [10 + i, 11 + i, 12 + i, 13 + i, 14 + i] for i in range(n)
        ],
        "abstract_embedding": [emb[i].tolist() for i in range(n)],
        "publication_date": [
            date.fromordinal(start.toordinal() + i * 90) for i in range(n)
        ],
        "cited_by_count": [float(i + 1) for i in range(n)],
    }
    pl.DataFrame(rows).write_parquet(path / "part_0.parquet")


def _write_fixture(path: Path, n: int = 24) -> None:
    """24 rows, dim-8 embeddings, 3+5 token texts, dates spaced 90 days."""
    path.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(0)
    emb = torch.randn(n, DIM, generator=gen)
    start = date(2000, 1, 1)
    pl.DataFrame(
        {
            "id": list(range(n)),
            "title_tokens": [[1 + i, 2 + i, 3 + i] for i in range(n)],
            "abstract_tokens": [
                [10 + i, 11 + i, 12 + i, 13 + i, 14 + i] for i in range(n)
            ],
            "abstract_embedding": [emb[i].tolist() for i in range(n)],
            "publication_date": [
                date.fromordinal(start.toordinal() + i * 90) for i in range(n)
            ],
            "cited_by_count": [float(i + 1) for i in range(n)],
        }
    ).write_parquet(path / "part_0.parquet")


def _store(path: Path, **overrides: object) -> VectorStoreDataset:
    config = VectorStoreDatasetConfig(
        loc="unused",
        embedding_col="abstract_embedding",
        filter=pl.col("cited_by_count") >= 1,
        normalize=True,
        name="store-test",
        **overrides,  # type: ignore[arg-type]
    )
    return VectorStoreDataset(config=config, source=_LocalSource(path))


def _text_store(path: Path, text_max_len: int = 6, **overrides: object) -> VectorStoreDataset:
    return _store(
        path,
        text_cols=["title_tokens", "abstract_tokens"],
        text_max_len=text_max_len,
        pad_token_id=0,
        **overrides,
    )


# ---------------------------------------------------------------------------
# Store text loading
# ---------------------------------------------------------------------------


def test_store_texts_match_fixture_rows(tmp_path: Path) -> None:
    path = tmp_path / "store"
    _write_fixture(path)
    # Concat order as configured: title (3 tokens) then abstract, padded to
    # text_max_len=6 -> head-truncated to [title..., abstract[0:3]].
    store = _text_store(path)
    assert store.texts is not None
    assert store.texts.shape == (24, 6)
    assert store.texts.dtype == torch.int32
    for i in (0, 7, 23):
        assert store.texts[i].tolist() == [1 + i, 2 + i, 3 + i, 10 + i, 11 + i, 12 + i]


def test_store_texts_truncation_and_padding(tmp_path: Path) -> None:
    # text_max_len=10 > concat length 8: padding shows up.
    path = tmp_path / "store"
    _write_fixture(path)
    store = _text_store(path, text_max_len=10)
    assert store.texts is not None
    assert store.texts.shape == (24, 10)
    assert store.texts[0].tolist() == [1, 2, 3, 10, 11, 12, 13, 14, 0, 0]


def test_store_texts_stay_aligned_after_max_rows_sample(tmp_path: Path) -> None:
    path = tmp_path / "store"
    _write_fixture(path)
    store = _text_store(path, max_rows=10)
    assert store.db.shape == (10, DIM)
    assert store.texts is not None
    assert store.texts.shape == (10, 6)
    # Each surviving text row must be the concat of SOME fixture row, and
    # rows must stay distinct (sample without replacement, seed 0).
    seen = {tuple(store.texts[i].tolist()) for i in range(10)}
    assert len(seen) == 10
    for i in range(10):
        first = store.texts[i, 0].item()
        assert store.texts[i].tolist()[:3] == [first, first + 1, first + 2]


def test_null_text_rows_dropped_from_corpus(tmp_path: Path) -> None:
    """A row with a null in any text col is dropped entirely, keeping text
    retrieval total (every db row has a text) and db/texts row-aligned."""
    path = tmp_path / "store"
    # One null-text row among 6.
    n = 6
    gen = torch.Generator().manual_seed(0)
    start = date(2000, 1, 1)
    path.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "id": list(range(n)),
            "title_tokens": [
                [1 + i, 2 + i, 3 + i] if i != 3 else None for i in range(n)
            ],
            "abstract_tokens": [[10 + i, 11 + i] for i in range(n)],
            "abstract_embedding": [
                torch.randn(DIM, generator=gen).tolist() for _ in range(n)
            ],
            "publication_date": [
                date.fromordinal(start.toordinal() + i * 90) for i in range(n)
            ],
            "cited_by_count": [1.0] * n,
        }
    ).write_parquet(path / "part_0.parquet")
    store = _text_store(path)
    assert store.db.shape[0] == n - 1  # row 3 (null title) dropped
    assert store.texts is not None
    assert store.texts.shape == (n - 1, 6)


def test_text_cols_without_max_len_rejected() -> None:
    with pytest.raises(ValidationError, match="text_max_len"):
        VectorStoreDatasetConfig(
            loc="x", embedding_col="e", name="t", text_cols=["title_tokens"]
        )
    with pytest.raises(ValidationError, match="text_cols"):
        VectorStoreDatasetConfig(
            loc="x", embedding_col="e", name="t", text_max_len=6
        )


# ---------------------------------------------------------------------------
# TextVectorRetriever: picks equal B's hard picks, delta filter, distinctness
# ---------------------------------------------------------------------------


def _b_forward_picks(
    retriever: VectorRetriever,
    q: torch.Tensor,
    scale: float,
    dates: torch.Tensor | None,
    n_candidates: int,
    ids: torch.Tensor | None,
    pool_width: int,
) -> torch.Tensor:
    """Recompute B's CLaRa hard picks (corpus rows) from VectorRetriever's
    forward: match each returned vector to its nearest pool row, then map
    pool slots back through the same masked-argmax loop the tests in
    tests/test_retrieval_store.py use."""
    B, N, _ = q.shape
    selected = retriever(q, scale, dates, n_candidates=n_candidates, ids=ids)
    out = torch.zeros(B, N, retriever.top_k, dtype=torch.long)
    for b in range(B):
        for n in range(N):
            q_bn = q[b, n]
            idx = retriever.search(
                q[b : b + 1, n : n + 1].detach(), pool_width,
                None if dates is None else dates[b : b + 1],
                None if ids is None else ids[b : b + 1],
            )  # (1, 1, pool)
            pool = retriever.db[idx[0, 0]]  # (pool, DIM)
            for j in range(retriever.top_k):
                d = (pool - selected[b, n, j].detach()).abs().sum(-1).argmin()
                out[b, n, j] = idx[0, 0, d]
    return out


def test_pick_equals_b_forward_hard_picks(tmp_path: Path) -> None:
    torch.manual_seed(30)
    path = tmp_path / "store"
    _write_fixture(path)
    store = _text_store(path)
    b_ret = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"), dates=store.dates,
        delta_years=1.0, candidate_strategy="mixed",
    )
    c_ret = TextVectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"), dates=store.dates,
        delta_years=1.0, candidate_strategy="mixed",
    )
    q = torch.nn.functional.normalize(
        torch.randn(3, 2, DIM, generator=torch.Generator().manual_seed(31)),
        dim=-1,
    )
    dates = torch.tensor([store.dates.max().item() + 400.0] * 3)
    ids = torch.tensor([5.0, 11.0, 42.0])
    picks = c_ret.pick(q, 0.07, dates, n_candidates=8, ids=ids)
    expected = _b_forward_picks(b_ret, q, 0.07, dates, 8, ids, 8)
    assert torch.equal(picks, expected)


def test_pick_respects_delta_cutoff(tmp_path: Path) -> None:
    """No pick newer than example_date - delta_years * 365.25, including the
    ladder-relaxed case (example older than every row -> filter dropped)."""
    torch.manual_seed(31)
    path = tmp_path / "store"
    _write_fixture(path)
    store = _text_store(path)
    retriever = TextVectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"), dates=store.dates,
        delta_years=1.0, candidate_strategy="mixed",
    )
    q = torch.nn.functional.normalize(
        torch.randn(2, 2, DIM, generator=torch.Generator().manual_seed(32)),
        dim=-1,
    )
    example_dates = torch.tensor([
        store.dates.max().item(),          # full delta applies
        store.dates.min().item() - 10.0,   # ladder 2 drops the filter
    ])
    picks = retriever.pick(q, 0.07, example_dates, n_candidates=8,
                           ids=torch.tensor([1.0, 2.0]))
    cutoff = example_dates[0] - 365.25
    row0 = picks[0].reshape(-1)
    assert (store.dates[row0] <= cutoff).all()
    # Relaxed example: picks are valid corpus rows (filter dropped).
    assert bool(((picks[1] >= 0) & (picks[1] < store.db.size(0))).all())


def test_pick_distinct_per_query(tmp_path: Path) -> None:
    torch.manual_seed(32)
    path = tmp_path / "store"
    _write_fixture(path)
    store = _text_store(path)
    retriever = TextVectorRetriever(
        store.db, 3, None, torch.device("cpu"),
        candidate_strategy="mixed",
    )
    q = torch.nn.functional.normalize(
        torch.randn(1, 2, DIM, generator=torch.Generator().manual_seed(33)),
        dim=-1,
    )
    picks = retriever.pick(q, 0.07, None, n_candidates=8,
                           ids=torch.tensor([1.0]))
    assert picks.shape == (1, 2, 3)
    for n in range(2):
        assert len(set(picks[0, n].tolist())) == 3


# ---------------------------------------------------------------------------
# Config / model guards
# ---------------------------------------------------------------------------


def test_config_c_defaults() -> None:
    cfg = RetrievalModelConfigC(
        n_heads=2, n_layers=1, vocab_size=64, embed_dim=DIM, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=2, top_k=2, max_len=8,
        text_max_len=6,
    )
    assert cfg.n_encoder_layers == 2
    assert cfg.contract_len == 8


def test_model_rejects_store_texts_width_mismatch() -> None:
    cfg = RetrievalModelConfigC(
        n_heads=2, n_layers=1, vocab_size=64, embed_dim=DIM, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=2, top_k=2, max_len=8,
        text_max_len=6,
    )
    from models.retrieval_forecast_b import AbstractQueryEmbedder

    embedder = AbstractQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.dropout, torch.device("cpu"), torch.float32,
    )
    db = torch.randn(20, DIM)
    wrong_texts = torch.zeros(20, 5, dtype=torch.int32)
    with pytest.raises(ValueError, match="store_texts"):
        RetrievalForecastC(cfg, embedder, db, wrong_texts, pad_token_id=0)
    wrong_rows = torch.zeros(19, 6, dtype=torch.int32)
    with pytest.raises(ValueError, match="store_texts"):
        RetrievalForecastC(cfg, embedder, db, wrong_rows, pad_token_id=0)


def test_model_dim_guard() -> None:
    cfg = RetrievalModelConfigC(
        n_heads=2, n_layers=1, vocab_size=64, embed_dim=DIM, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=2, top_k=2, max_len=8,
        text_max_len=6,
    )
    from models.retrieval_forecast_b import AbstractQueryEmbedder

    embedder = AbstractQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.dropout, torch.device("cpu"), torch.float32,
    )
    with pytest.raises(ValueError, match="RetrievalModelConfigC"):
        RetrievalForecastC(
            cfg, embedder, torch.randn(20, 768),
            torch.zeros(20, 6, dtype=torch.int32), pad_token_id=0,
        )


# ---------------------------------------------------------------------------
# RetrievedTextEncoder
# ---------------------------------------------------------------------------


def test_encoder_shape_and_all_pad_doc() -> None:
    torch.manual_seed(40)
    enc = RetrievedTextEncoder(
        vocab_size=64, embed_dim=DIM, hidden_dim=32, n_heads=2, dropout=0.0,
        n_encoder_layers=2, contract_len=4, text_max_len=6,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    texts = torch.randint(1, 64, (4, 6))
    mask = torch.ones(4, 6, dtype=torch.bool)
    texts[2] = 0
    mask[2] = False
    out = enc(texts, mask)
    assert out.shape == (4, 4, DIM)
    assert bool(torch.isfinite(out).all())
    assert bool((out[2] == 0).all()), "all-pad doc must produce zeroed slots"
    assert bool((out[0] != 0).any())


def test_encoder_grad_flow() -> None:
    torch.manual_seed(41)
    enc = RetrievedTextEncoder(
        vocab_size=64, embed_dim=DIM, hidden_dim=32, n_heads=2, dropout=0.0,
        n_encoder_layers=2, contract_len=3, text_max_len=6,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    texts = torch.randint(1, 64, (2, 6))
    mask = torch.ones(2, 6, dtype=torch.bool)
    enc(texts, mask).sum().backward()
    assert enc.token_embed.weight.grad is not None
    assert all(b.attn.out_proj.weight.grad is not None for b in enc.blocks)


# ---------------------------------------------------------------------------
# RetrievalForecastC end-to-end
# ---------------------------------------------------------------------------


def _tiny_model(
    n_layers: int = 4,
    store_dates: torch.Tensor | None = None,
) -> tuple[RetrievalModelConfigC, RetrievalForecastC, torch.Tensor]:
    torch.manual_seed(0)
    device, dtype = torch.device("cpu"), torch.float32
    cfg = RetrievalModelConfigC(
        n_heads=2, n_layers=n_layers, vocab_size=64, embed_dim=DIM,
        hidden_dim=32, n_out=1, dropout=0.0, n_queries=2, top_k=2,
        n_candidates=8, max_len=8, embedder_n_layers=1,
        forecaster_cross_every=2, forecaster_cross_after=1,
        forecaster_cross_until=None,
        text_max_len=6, n_encoder_layers=2, contract_len=3,
    )
    embedder = DeepQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.hidden_dim, cfg.dropout, cfg.embedder_schedule, device, dtype,
    )
    db = torch.randn(30, DIM)
    texts = torch.randint(1, 64, (30, cfg.text_max_len), dtype=torch.int32)
    texts[5] = 0  # one all-pad doc: exercises the NaN guards
    model = RetrievalForecastC(
        cfg, embedder, db, texts, pad_token_id=0, device=device, dtype=dtype,
        store_dates=store_dates, delta_years=1.0,
    )
    return cfg, model, db


def _tiny_batch(cfg: RetrievalModelConfigC, dates: torch.Tensor | None):
    B, T = 3, 6
    x = torch.randint(1, cfg.vocab_size, (B, T))
    mask = torch.ones(B, T, dtype=torch.bool)
    return TokenBatch(
        id=torch.arange(B), x=x, y=torch.rand(B, 1).round(),
        mask=mask, weight=None, date=dates,
    )


def test_c_variant_end_to_end_grad_flow_and_schedule() -> None:
    cfg, model, _ = _tiny_model()
    # Schedule placement: band [1, 4) every 2 -> blocks 1 and 3 cross.
    assert [l.with_cross for l in model.layers] == [False, True, False, True]

    batch = _tiny_batch(cfg, dates=None)
    out = model(batch)
    assert out.logits.shape == (3, 1)
    out.logits.sum().backward()

    # Text encoder + forecaster grads present and finite.
    enc_params = list(model.text_encoder.parameters())
    assert all(p.grad is not None for p in enc_params)
    assert all(bool(torch.isfinite(p.grad).all()) for p in enc_params)
    assert model.layers[1].cross_attn.q_proj.weight.grad is not None
    assert model.head.weight.grad is not None

    # Pinned property: the embedder receives NO grad through retrieval
    # (text gather by index is non-differentiable; see module docstring).
    assert model.embedder.latents.grad is None


def test_c_variant_kv_length_and_mask() -> None:
    """kv sequence is N*K*contract_len long, and its mask marks exactly the
    docs with real tokens (all-pad docs masked out, NaN-guard slot for a
    fully-empty example admitted)."""
    cfg, model, _ = _tiny_model()
    batch = _tiny_batch(cfg, dates=None)

    q = model.embedder(batch.x, batch.mask)
    picks = model.retriever.pick(
        q, cfg.scale, None, n_candidates=cfg.n_candidates, ids=batch.id
    )
    assert picks.shape == (3, cfg.n_queries, cfg.top_k)
    kv_len = cfg.n_queries * cfg.top_k * cfg.contract_len
    # Force one doc all-pad so the mask has a False somewhere.
    model.store_texts[picks[0, 0, 0]] = 0
    contracted, kv_mask = model._contracted_kv(picks)
    assert contracted.shape == (3, kv_len, cfg.embed_dim)
    # Recompute the expected mask after the forced all-pad doc.
    texts = model.store_texts[picks.reshape(3, -1)].long()
    doc_mask = texts != 0
    expected_mask = (
        doc_mask.any(-1)[:, :, None]
        .expand(3, cfg.n_queries * cfg.top_k, cfg.contract_len)
        .reshape(3, kv_len)
    )
    if not expected_mask.any(-1).all():
        row = int((~expected_mask.any(-1)).nonzero()[0])
        expected_mask[row, 0] = True  # NaN-guard slot
    assert torch.equal(kv_mask, expected_mask)
    # The all-pad doc's contracted slots must be zeroed (inert kv).
    all_pad_slot = int(picks[0, 0, 0].item())
    slot_rows = (picks[0].reshape(-1) == all_pad_slot).nonzero()[:, 0]
    for r in slot_rows.tolist():
        assert bool((contracted[0, r * cfg.contract_len : (r + 1) * cfg.contract_len] == 0).all())


def test_all_pad_doc_keeps_gradients_finite_on_backward() -> None:
    """Regression (review finding): an all-pad doc must not poison gradients.

    The forward NaN guard alone is not enough: an all-False SDPA mask yields
    NaN forward values, and ``0 * NaN = NaN`` on backward would contaminate
    every text-encoder parameter when a picked all-pad doc rides in a
    training batch. The encoder therefore skips invalid docs entirely; this
    test forces a picked row all-pad, backprops, and requires finite grads
    everywhere in the encoder.
    """
    cfg, model, _ = _tiny_model()
    batch = _tiny_batch(cfg, dates=None)
    q = model.embedder(batch.x, batch.mask)
    picks = model.retriever.pick(
        q, cfg.scale, None, n_candidates=cfg.n_candidates, ids=batch.id
    )
    # Deterministically force one picked doc all-pad.
    model.store_texts[picks[0, 0, 0]] = 0
    out = model(batch)
    out.logits.sum().backward()
    enc_params = list(model.text_encoder.parameters())
    assert all(p.grad is not None for p in enc_params)
    assert all(bool(torch.isfinite(p.grad).all()) for p in enc_params), (
        "an all-pad doc must not produce NaN gradients through the encoder"
    )


def test_c_variant_with_delta_filter(tmp_path: Path) -> None:
    """End-to-end forward with per-example dates: every pick satisfies its
    example's cutoff and the encoder consumes the gathered texts."""
    path = tmp_path / "store"
    _write_fixture(path)
    store = _text_store(path)
    assert store.texts is not None
    cfg = RetrievalModelConfigC(
        n_heads=2, n_layers=2, vocab_size=64, embed_dim=DIM, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=2, top_k=2, n_candidates=8,
        max_len=8, embedder_n_layers=1,
        forecaster_cross_every=2, forecaster_cross_after=1,
        forecaster_cross_until=None,
        text_max_len=6, n_encoder_layers=1, contract_len=2,
    )
    embedder = DeepQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.hidden_dim, cfg.dropout, cfg.embedder_schedule,
        torch.device("cpu"), torch.float32,
    )
    model = RetrievalForecastC(
        cfg, embedder, store.db, store.texts, pad_token_id=0,
        store_search=None, device=torch.device("cpu"),
        dtype=torch.float32, store_dates=store.dates, delta_years=1.0,
    )
    B, T = 3, 6
    x = torch.randint(1, cfg.vocab_size, (B, T))
    mask = torch.ones(B, T, dtype=torch.bool)
    dates = torch.tensor([
        store.dates.max().item(),
        store.dates.max().item() - 300.0,
        store.dates.min().item() + 100.0,  # ladder-relaxed
    ])
    batch = TokenBatch(
        id=torch.arange(B), x=x, y=torch.rand(B, 1).round(),
        mask=mask, weight=None, date=dates,
    )
    out = model(batch)
    assert out.logits.shape == (B, 1)
    out.logits.sum().backward()

    # Every pick (example 0 and 1) is at least delta_years old.
    picks = model.retriever.pick(
        model.embedder(x, mask), cfg.scale, dates,
        n_candidates=cfg.n_candidates, ids=batch.id,
    )
    cutoffs = dates - 365.25
    for b in range(2):
        assert (store.dates[picks[b].reshape(-1)] <= cutoffs[b]).all()
    # Example 2 lacks a full-delta-old candidate (ladder 1 relaxes delta to
    # 0 for it), so its bound is its own date, not the full-delta cutoff
    # (mirrors tests/test_retrieval_store.py's ladder-1 branch test).
    assert (store.dates[picks[2].reshape(-1)] <= dates[2]).all()
    assert bool(
        ((picks[2] >= 0) & (picks[2] < store.db.size(0))).all()
    )
    assert all(
        p.grad is not None
        for p in model.text_encoder.parameters()
    )
