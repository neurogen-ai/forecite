"""Tests for the retrieval vector store and its delta recency filter.

Covers:

- the FAISS code path is actually used when an index is present (spied via a
  stub implementing exact inner-product search in pure torch), and matches
  the matmul fallback exactly on toy data (the real-faiss assertion skips
  when faiss is not installed; the stubbed path is still exercised),
- the matmul fallback tolerates non-contiguous / grad-requiring queries and
  keeps the query on the db's device (``query.to(self.db.device)``); CUDA
  itself cannot be exercised on this machine, so the device line is asserted
  indirectly through correctness,
- the delta recency filter in ``VectorRetriever`` never selects a db row
  published after ``example_date - delta_years * 365.25`` days (in neither
  the stage-1 pool nor the CLaRa hard picks), and relaxes gracefully when
  an example has no candidate old enough,
- the CLaRa straight-through top-k (He et al., 2026, Algorithm 1): the
  forward output equals the hard gather exactly (no soft contamination),
  the k hard picks are distinct, and the autograd gradient through the ST
  path matches a hand-derived gradient on a tiny fixture,
- the v2.4.0 ``candidate_strategy`` pool selection (random = seeded
  Gumbel-perturbed top-k, mixed = one nearest-majority pool with a fixed
  random minority): pool purity holds under random/mixed, pools are a
  pure function of (batch ids, corpus state), the nearest path is
  byte-identical to the pre-2.4 behaviour, and the no-dates path ignores
  the strategy,
- ``return_date=True`` plumbing through ``RetrievalDataset`` and
  ``token_batch_collate``,
- the ``RetrievalForecast`` dim guard and end-to-end gradient flow with the
  masked search path active.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl
import pytest
import torch

from data.datasets.retrieval_dataset import (
    _HAS_FAISS,
    RetrievalDataset,
    VectorStoreDataset,
    VectorStoreDatasetConfig,
)
from data.datasets.text_token_dataset import (
    TextTokenDatasetConfig,
    token_batch_collate,
)
from data.datasets.types import TokenBatch
from models.retrieval_forecast import (
    AbstractQueryEmbedder,
    RetrievalForecast,
    RetrievalModelConfig,
    VectorRetriever,
)
from models.retrieval_forecast_b import RetrievalForecastB, RetrievalModelConfigB

DIM = 8
_TOP_K = 4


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
    """24 rows, dim-8 embeddings, dates spaced 90 days from 2000-01-01."""
    path.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(0)
    emb = torch.randn(n, DIM, generator=gen)
    start = date(2000, 1, 1)
    rows = {
        "id": list(range(n)),
        "abstract_embedding": [emb[i].tolist() for i in range(n)],
        "publication_date": [
            date.fromordinal(start.toordinal() + i * 90) for i in range(n)
        ],
        "cited_by_count": [float(i + 1) for i in range(n)],
    }
    pl.DataFrame(rows).write_parquet(path / "part_0.parquet")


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


class _StubFaissIndex:
    """Exact inner-product index over normalised rows, pure torch.

    Mirrors the faiss ``IndexFlatIP.search`` signature (numpy in, numpy out)
    and counts calls so tests can assert the faiss path was taken.
    """

    def __init__(self, db: torch.Tensor) -> None:
        self.db = db.clone()
        self.calls = 0

    def search(self, query: object, k: int) -> tuple[object, object]:
        self.calls += 1
        q = torch.from_numpy(query)  # type: ignore[attr-defined]
        scores = q.float() @ self.db.T
        k_eff = min(k, scores.size(-1))
        _, idx = torch.topk(scores, k=k_eff, dim=-1)
        return None, idx.numpy()


def test_faiss_path_used_when_index_present(tmp_path: Path) -> None:
    if not _HAS_FAISS:
        pytest.skip("faiss not installed; stubbed path covered by other tests")
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    assert store.faiss_index is not None  # real faiss when installed

    stub = _StubFaissIndex(store.db)
    store.faiss_index = stub
    q = torch.nn.functional.normalize(
        torch.randn(3, DIM, generator=torch.Generator().manual_seed(1)), dim=-1
    )
    idx = store.search(q, _TOP_K)

    assert stub.calls == 1, "search must go through the faiss index"
    scores = q @ store.db.T
    _, expected = torch.topk(scores, k=_TOP_K, dim=-1)
    assert torch.equal(idx, expected)


def test_faiss_path_matches_matmul_fallback(tmp_path: Path) -> None:
    _write_store_parquet(path := tmp_path / "store")
    store_faiss = _store(path)
    store_faiss.faiss_index = _StubFaissIndex(store_faiss.db)
    store_matmul = _store(path)
    store_matmul.faiss_index = None

    q = torch.nn.functional.normalize(
        torch.randn(5, DIM, generator=torch.Generator().manual_seed(2)), dim=-1
    )
    stub = store_faiss.faiss_index
    assert isinstance(stub, _StubFaissIndex)
    assert torch.equal(store_faiss.search(q, _TOP_K), store_matmul.search(q, _TOP_K))
    assert stub.calls == 1, "stubbed faiss path must be the one exercised"


def test_fallback_tolerates_noncontiguous_grad_query(tmp_path: Path) -> None:
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    store.faiss_index = None

    base = torch.randn(4, 3, DIM, generator=torch.Generator().manual_seed(3))
    q = base.transpose(0, 1).requires_grad_(True)  # (3, 4, DIM), non-contiguous
    idx = store.search(q, _TOP_K)

    flat = q.detach().reshape(-1, DIM).to(store.db.device)
    _, expected = torch.topk(flat @ store.db.T, k=_TOP_K, dim=-1)
    assert torch.equal(idx, expected.reshape(idx.shape))


def test_delta_filter_never_retrieves_too_recent_rows(tmp_path: Path) -> None:
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    retriever = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"),
        dates=store.dates, delta_years=1.0,
    )

    q = torch.nn.functional.normalize(
        torch.randn(2, 2, DIM, generator=torch.Generator().manual_seed(4)), dim=-1
    )
    # Cutoffs land inside the db's date range: rows newer than the cutoff
    # exist and must never be retrieved (keeps this test non-vacuous).
    example_dates = torch.tensor(
        [store.dates.max().item() - 200.0, store.dates.max().item() - 400.0]
    )
    cutoffs = example_dates - 365.25
    assert bool((store.dates[None, :] > cutoffs[:, None]).any()), (
        "fixture must contain rows newer than the cutoff"
    )
    idx = retriever.search(q, _TOP_K, example_dates)

    retrieved_dates = store.dates[idx.reshape(2, -1)]
    assert (retrieved_dates <= cutoffs[:, None]).all()


def test_delta_filter_relaxes_delta_to_zero_not_filter(tmp_path: Path) -> None:
    """Ladder 1, both branches.

    Example A sits 100 days after the oldest row: no row is a full delta
    older, so its cutoff relaxes to its own date (delta -> 0), and rows 0
    and 1 (the only rows <= A) remain the eligible set. Example B is the
    newest row: it has delta-old candidates, so ladder 1 does not fire and
    its cutoff keeps the full delta.
    Uses top_k=2 because exactly two rows are old enough for A, so the
    assertions are deterministic.
    """
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    retriever = VectorRetriever(
        store.db, 2, None, torch.device("cpu"),
        dates=store.dates, delta_years=1.0,
    )

    example_dates = torch.tensor([
        store.dates.min().item() + 100.0,  # A: relaxes to delta=0
        store.dates.max().item(),          # B: keeps the full delta
    ])
    # A's query aligns with row 1 (allowed for A); B's query aligns with
    # row 23, which is too recent for B's delta cutoff.
    q = torch.nn.functional.normalize(
        torch.stack([store.db[1], store.db[23]]), dim=-1
    ).unsqueeze(1)  # (2, 1, DIM)
    idx = retriever.search(q, 2, example_dates)

    assert idx.shape == (2, 1, 2)
    # Branch 1 (A): relaxation keeps the example-date bound (delta -> 0);
    # the aligned row 2 (110 days newer than A) must not be retrieved.
    a_dates = store.dates[idx[0, 0]]
    assert (a_dates <= example_dates[0]).all(), (
        "relaxation must keep the example-date bound (delta -> 0), not drop "
        "the filter"
    )
    assert not bool((idx[0, 0] == 2).any())
    # Branch 2 (B): no relaxation - the full delta cutoff holds.
    assert (store.dates[idx[1, 0]] <= example_dates[1] - 365.25).all()


def test_delta_filter_relaxes_when_no_old_candidate(tmp_path: Path) -> None:
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    retriever = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"),
        dates=store.dates, delta_years=1.0,
    )

    q = torch.nn.functional.normalize(
        torch.randn(1, 2, DIM, generator=torch.Generator().manual_seed(5)), dim=-1
    )
    # Example older than every db row: even delta=0 has no candidate, so it
    # has 0 < top_k eligible rows and ladder 2 drops the filter entirely
    # for it rather than returning garbage.
    example_dates = torch.tensor([store.dates.min().item() - 10.0])
    idx = retriever.search(q, _TOP_K, example_dates)
    assert idx.shape == (1, 2, _TOP_K)
    assert bool((idx >= 0).all() and (idx < store.db.size(0)).all())


def test_eligible_below_topk_drops_filter(tmp_path: Path) -> None:
    """Ladder 2 with a partially eligible example: an example with fewer
    than top_k eligible rows even at delta=0 gets the filter dropped (its
    picks may include rows newer than itself), while another example in the
    same batch keeps its delta filter."""
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    retriever = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"),
        dates=store.dates, delta_years=1.0,
    )

    # A: 100 days after the oldest row -> only rows 0 and 1 are <= A, fewer
    # than top_k=4 even at delta=0 -> filter dropped. Its query aligns with
    # row 5 (newer than A), so a dropped filter retrieves it.
    # B: newest row -> 19 delta-eligible rows >= top_k -> filter kept.
    example_dates = torch.tensor([
        store.dates.min().item() + 100.0,
        store.dates.max().item(),
    ])
    q = torch.nn.functional.normalize(
        torch.stack([store.db[5], store.db[23]]), dim=-1
    ).unsqueeze(1)  # (2, 1, DIM)
    idx = retriever.search(q, _TOP_K, example_dates)

    assert idx.shape == (2, 1, _TOP_K)
    assert bool((idx[0, 0] == 5).any()), (
        "ladder 2 must drop the filter for examples with fewer than top_k "
        "eligible rows"
    )
    # Contrast: B keeps the filter - nothing newer than its delta cutoff.
    cutoff_b = example_dates[1] - 365.25
    assert (store.dates[idx[1, 0]] <= cutoff_b).all()


def test_stage1_pool_excludes_disallowed_rows(tmp_path: Path) -> None:
    """Pool purity: when an example's eligible count is below n_candidates
    (but >= top_k), the stage-1 pool shrinks to the eligible count and no
    disallowed row enters via a -inf slot."""
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    retriever = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"),
        dates=store.dates, delta_years=1.0,
    )

    # Cutoff lands between row 4 and row 5: exactly 5 delta-eligible rows,
    # below n_candidates=8 but above top_k=4, so neither ladder fires.
    example_dates = torch.tensor([store.dates.min().item() + 750.0])
    cutoff = example_dates[0] - 365.25
    n_eligible = int((store.dates <= cutoff).sum())
    assert n_eligible == 5, "fixture must yield exactly 5 eligible rows"

    q = torch.nn.functional.normalize(
        torch.randn(1, 2, DIM, generator=torch.Generator().manual_seed(6)),
        dim=-1,
    )
    idx = retriever.search(q, 8, example_dates)

    assert idx.shape == (1, 2, 5), "pool must shrink to the eligible count"
    assert (store.dates[idx.reshape(-1)] <= cutoff).all(), (
        "every pool row must satisfy the example's delta cutoff"
    )


def _all_eligible_date(store: VectorStoreDataset) -> torch.Tensor:
    """An example date making every store row delta-eligible (no ladder)."""
    assert store.dates is not None
    return torch.tensor([store.dates.max().item() + 400.0])


def test_random_pool_excludes_disallowed_rows(tmp_path: Path) -> None:
    """Pool purity under candidate_strategy='random': the Gumbel-perturbed
    topk keeps every masked slot at -inf, so the pool still shrinks to the
    eligible count and never contains a too-recent row."""
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    retriever = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"),
        dates=store.dates, delta_years=1.0, candidate_strategy="random",
    )

    # Same fixture as test_stage1_pool_excludes_disallowed_rows: exactly 5
    # eligible rows, below n_candidates=8 but above top_k=4.
    example_dates = torch.tensor([store.dates.min().item() + 750.0])
    cutoff = example_dates[0] - 365.25
    n_eligible = int((store.dates <= cutoff).sum())
    assert n_eligible == 5, "fixture must yield exactly 5 eligible rows"

    q = torch.nn.functional.normalize(
        torch.randn(1, 2, DIM, generator=torch.Generator().manual_seed(16)),
        dim=-1,
    )
    idx = retriever.search(q, 8, example_dates, ids=torch.tensor([7.0]))

    assert idx.shape == (1, 2, 5), "pool must shrink to the eligible count"
    assert (store.dates[idx.reshape(-1)] <= cutoff).all(), (
        "random pools must satisfy the example's delta cutoff"
    )


def test_random_pool_is_a_pure_function_of_ids(tmp_path: Path) -> None:
    """Determinism: same batch ids + same corpus -> identical pool, across
    repeat calls and across retriever instances (the Gumbel generator is
    folded from the ids, not from global RNG state, so a resumed run whose
    checkpoint carries no RNG state still reproduces the same pools)."""
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    kwargs = dict(
        db=store.db, top_k=_TOP_K, store_search=None,
        device=torch.device("cpu"), dates=store.dates, delta_years=1.0,
        candidate_strategy="random",
    )
    r1 = VectorRetriever(**kwargs)  # type: ignore[arg-type]
    r2 = VectorRetriever(**kwargs)  # type: ignore[arg-type]

    q = torch.nn.functional.normalize(
        torch.randn(3, 2, DIM, generator=torch.Generator().manual_seed(17)),
        dim=-1,
    )
    dates = _all_eligible_date(store).expand(3)
    ids = torch.tensor([3.0, 11.0, 42.0])
    assert torch.equal(r1.search(q, 8, dates, ids), r1.search(q, 8, dates, ids))
    assert torch.equal(r1.search(q, 8, dates, ids), r2.search(q, 8, dates, ids))


def test_random_pool_varies_with_ids(tmp_path: Path) -> None:
    """Different batch ids -> (probabilistically) different random pools.
    With 24 eligible rows and a pool of 8, two independent Gumbel draws
    colliding on the whole pool is vanishingly unlikely."""
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    retriever = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"),
        dates=store.dates, delta_years=1.0, candidate_strategy="random",
    )
    q = torch.nn.functional.normalize(
        torch.randn(1, 2, DIM, generator=torch.Generator().manual_seed(18)),
        dim=-1,
    )
    dates = _all_eligible_date(store)
    idx_a = retriever.search(q, 8, dates, ids=torch.tensor([1.0]))
    idx_b = retriever.search(q, 8, dates, ids=torch.tensor([2.0]))
    assert not torch.equal(idx_a, idx_b), (
        "different batch ids must (probabilistically) change the pool"
    )
    # ...but stay valid pools over the same corpus.
    for idx in (idx_a, idx_b):
        assert bool(((idx >= 0) & (idx < store.db.size(0))).all())


def test_mixed_pool_composition_at_fixed_ratio(tmp_path: Path) -> None:
    """AD4: 'mixed' is ONE pool of width n_candidates - the 1-ratio nearest
    majority plus a random minority drawn outside the nearest set, at the
    single fixed MIXED_RANDOM_RATIO (no knob)."""
    from models.retrieval_forecast import MIXED_RANDOM_RATIO

    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    nearest_r = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"),
        dates=store.dates, delta_years=1.0,
    )
    mixed_r = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"),
        dates=store.dates, delta_years=1.0, candidate_strategy="mixed",
    )

    n_cand = 8
    q = torch.nn.functional.normalize(
        torch.randn(1, 2, DIM, generator=torch.Generator().manual_seed(19)),
        dim=-1,
    )
    dates = _all_eligible_date(store)
    ids = torch.tensor([5.0])
    nearest_idx = nearest_r.search(q, n_cand, dates)  # (1, 2, 8)
    mixed_idx = mixed_r.search(q, n_cand, dates, ids=ids)  # (1, 2, 8)

    n_rand = int(n_cand * MIXED_RANDOM_RATIO)  # 2 of 8
    n_nearest = n_cand - n_rand  # 6 of 8
    for row in range(mixed_idx.size(1)):
        mixed_set = set(mixed_idx[0, row].tolist())
        majority = set(nearest_idx[0, row][:n_nearest].tolist())
        # The nearest majority of the mixed pool is exactly the top-6
        # nearest rows; the minority sits outside it (fill excludes it).
        assert majority <= mixed_set
        minority = mixed_set - majority
        assert len(minority) == n_rand
        assert not (minority & majority)
    # Every mixed row is eligible.
    cutoff = dates[0] - 365.25
    assert (store.dates[mixed_idx.reshape(-1)] <= cutoff).all()


def test_mixed_degrades_to_nearest_when_pool_equals_topk(tmp_path: Path) -> None:
    """With no room above top_k the mixed minority is 0 and the pool is
    exactly the nearest pool (the ST loop still has its top_k rows)."""
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    nearest_r = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"),
        dates=store.dates, delta_years=1.0,
    )
    mixed_r = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"),
        dates=store.dates, delta_years=1.0, candidate_strategy="mixed",
    )
    q = torch.nn.functional.normalize(
        torch.randn(1, 1, DIM, generator=torch.Generator().manual_seed(20)),
        dim=-1,
    )
    dates = _all_eligible_date(store)
    ids = torch.tensor([9.0])
    assert torch.equal(
        mixed_r.search(q, _TOP_K, dates, ids=ids),
        nearest_r.search(q, _TOP_K, dates),
    )


def test_nearest_path_is_byte_identical_with_ids(tmp_path: Path) -> None:
    """AD2: the default 'nearest' strategy is unchanged - passing example
    ids must not alter the pre-2.4 masked top-k at all."""
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    retriever = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"),
        dates=store.dates, delta_years=1.0,
    )
    q = torch.nn.functional.normalize(
        torch.randn(2, 2, DIM, generator=torch.Generator().manual_seed(21)),
        dim=-1,
    )
    example_dates = torch.tensor([
        store.dates.min().item() + 750.0,
        store.dates.max().item() + 400.0,
    ])
    with_ids = retriever.search(q, 8, example_dates, ids=torch.tensor([1.0, 2.0]))
    without_ids = retriever.search(q, 8, example_dates)
    assert torch.equal(with_ids, without_ids)


def test_random_and_mixed_require_ids(tmp_path: Path) -> None:
    """The Gumbel seed is folded from the batch ids; random/mixed without
    ids cannot be reproducible, so they raise instead of silently degrading."""
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    for strategy in ("random", "mixed"):
        retriever = VectorRetriever(
            store.db, _TOP_K, None, torch.device("cpu"),
            dates=store.dates, delta_years=1.0, candidate_strategy=strategy,
        )
        q = torch.randn(1, 1, DIM)
        with pytest.raises(ValueError, match="example ids"):
            retriever.search(q, _TOP_K, _all_eligible_date(store))


def test_no_dates_path_ignores_strategy(tmp_path: Path) -> None:
    """Strategy scope (AD1): without per-example dates there is no masked
    score matrix to perturb, so random/mixed fall back to the exact nearest
    top-k (warned once)."""
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    nearest_r = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"), dates=None,
    )
    random_r = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"), dates=None,
        candidate_strategy="random",
    )
    q = torch.nn.functional.normalize(
        torch.randn(2, 1, DIM, generator=torch.Generator().manual_seed(22)),
        dim=-1,
    )
    assert torch.equal(
        random_r.search(q, _TOP_K, None, ids=torch.tensor([1.0, 2.0])),
        nearest_r.search(q, _TOP_K, None),
    )


def test_candidate_strategy_config_validation() -> None:
    """AD5: only nearest/random/mixed are valid config values - there is no
    'furthest' strategy to opt into."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="candidate_strategy"):
        RetrievalModelConfig(
            n_heads=2, n_layers=1, vocab_size=64, embed_dim=16, hidden_dim=32,
            n_out=1, dropout=0.0, n_queries=2, top_k=2, max_len=8,
            candidate_strategy="furthest",
        )
    # Default is nearest (AD2).
    cfg = RetrievalModelConfig(
        n_heads=2, n_layers=1, vocab_size=64, embed_dim=16, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=2, top_k=2, max_len=8,
    )
    assert cfg.candidate_strategy == "nearest"


def test_st_forward_random_pool_respects_delta_filter() -> None:
    """The CLaRa ST loop composes with random/mixed pools: the forward hard
    picks still come from the (perturbed) pool, stay inside the example's
    eligible rows, and gradients still reach the embedder."""
    torch.manual_seed(23)
    db = torch.nn.functional.normalize(
        torch.randn(24, DIM, generator=torch.Generator().manual_seed(24)), dim=-1
    )
    db_dates = torch.arange(24, dtype=torch.float32) * 90.0
    for strategy in ("random", "mixed"):
        retriever = VectorRetriever(
            db, 3, None, torch.device("cpu"), dates=db_dates, delta_years=1.0,
            candidate_strategy=strategy,
        )
        q = torch.nn.functional.normalize(
            torch.randn(2, 2, DIM, generator=torch.Generator().manual_seed(25)),
            dim=-1,
        ).requires_grad_(True)
        example_dates = torch.tensor([
            db_dates.max().item(), db_dates.max().item() - 300.0
        ])
        cutoffs = example_dates - 365.25
        ids = torch.tensor([3.0, 8.0])
        selected = retriever(q, 0.07, example_dates, n_candidates=8, ids=ids)
        assert selected.shape == (2, 2, 3, DIM)
        for b in range(2):
            pool_idx = retriever.search(
                q[b : b + 1], 8, example_dates[b : b + 1], ids=ids[b : b + 1]
            )
            pool = retriever.db[pool_idx]  # (1, 2, 8, DIM)
            for n in range(2):
                d = (pool[0, n] - selected[b, n].detach()).abs().sum(-1).argmin()
                assert db_dates[pool_idx[0, n, d]] <= cutoffs[b].item()
        selected.sum().backward()
        assert q.grad is not None and bool(torch.isfinite(q.grad).all())


def test_delta_filter_requires_store_dates(tmp_path: Path) -> None:
    _write_store_parquet(path := tmp_path / "store")
    store = _store(path)
    retriever = VectorRetriever(
        store.db, _TOP_K, None, torch.device("cpu"), dates=None, delta_years=1.0,
    )
    q = torch.randn(1, 1, DIM)
    with pytest.raises(ValueError, match="time_col"):
        retriever.search(q, _TOP_K, torch.tensor([5000.0]))


def _write_token_parquet(path: Path, n: int = 6) -> None:
    path.mkdir(parents=True, exist_ok=True)
    start = date(2000, 1, 1)
    pl.DataFrame(
        {
            "id": list(range(n)),
            "title_tokens": [[1 + i, 2 + i, 3 + i] for i in range(n)],
            "cited_by_count": [float(i + 1) for i in range(n)],
            "publication_date": [
                date.fromordinal(start.toordinal() + i * 30) for i in range(n)
            ],
        }
    ).write_parquet(path / "part_0.parquet")


def test_retrieval_dataset_emits_and_collates_date(tmp_path: Path) -> None:
    _write_token_parquet(path := tmp_path / "tokens")
    config = TextTokenDatasetConfig(
        loc="unused",
        x=["title_tokens"],
        y=["cited_by_count"],
        max_len=8,
        pad_token_id=0,
        name="tokens",
        return_date=True,
    )
    dataset = RetrievalDataset(config=config, source=_LocalSource(path))

    first = dataset[0]
    assert first.date is not None
    assert first.date.dtype == torch.float32
    # Days since the Unix epoch: 2000-01-01 -> 10957 (NOT
    # date.toordinal(), which is the proleptic Gregorian ordinal 730120;
    # the store's polars Date physical repr is epoch days).
    assert first.date.item() == 10957.0

    collated = token_batch_collate([dataset[0], dataset[1]])
    assert collated.date is not None
    assert collated.date.shape == (2,)
    assert collated.date[1].item() == 10987.0  # 2000-01-31 -> 10957 + 30


def test_return_date_false_leaves_date_none(tmp_path: Path) -> None:
    _write_token_parquet(path := tmp_path / "tokens")
    config = TextTokenDatasetConfig(
        loc="unused",
        x=["title_tokens"],
        y=["cited_by_count"],
        max_len=8,
        pad_token_id=0,
        name="tokens",
    )
    dataset = RetrievalDataset(config=config, source=_LocalSource(path))
    assert dataset[0].date is None
    collated = token_batch_collate([dataset[0], dataset[1]])
    assert collated.date is None


def test_store_and_dataset_dates_share_encoding(tmp_path: Path) -> None:
    """Cross-encoding guard: store dates and batch dates must agree exactly.

    The store reads polars Date physical repr (days since Unix epoch); the
    dataset emits ``(python date - 1970-01-01).days``. If either side drifts
    to a different origin (e.g. back to ``date.toordinal()``), the delta
    filter silently becomes a no-op, so this test pins both to the same
    numbers for the same rows.
    """
    n = 6
    path = tmp_path / "combined"
    path.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(7)
    emb = torch.randn(n, DIM, generator=gen)
    start = date(2000, 1, 1)
    pl.DataFrame(
        {
            "id": list(range(n)),
            "title_tokens": [[1 + i, 2 + i, 3 + i] for i in range(n)],
            "cited_by_count": [float(i + 1) for i in range(n)],
            "abstract_embedding": [emb[i].tolist() for i in range(n)],
            "publication_date": [
                date.fromordinal(start.toordinal() + i * 90) for i in range(n)
            ],
        }
    ).write_parquet(path / "part_0.parquet")

    store = _store(path)
    dataset = RetrievalDataset(
        config=TextTokenDatasetConfig(
            loc="unused",
            x=["title_tokens"],
            y=["cited_by_count"],
            max_len=8,
            pad_token_id=0,
            name="combined",
            return_date=True,
        ),
        source=_LocalSource(path),
    )

    assert store.dates is not None
    for i in range(n):
        assert dataset[i].id.item() == float(i)
        assert dataset[i].date is not None
        assert dataset[i].date.item() == store.dates[i].item(), (
            "store and dataset date encodings diverged at row "
            f"{i}: {dataset[i].date.item()} != {store.dates[i].item()}"
        )
    # Sanity: the shared encoding really is epoch days, not ordinals.
    assert store.dates[0].item() == 10957.0


def test_store_t_bounds_applied_at_scan(tmp_path: Path) -> None:
    """t_start/t_end bounds on VectorStoreDatasetConfig apply to the time
    column during the lazy parquet scan: t_start inclusive, t_end exclusive
    (AD1/AD2), independent of the example datasets' windows."""
    _write_store_parquet(path := tmp_path / "store")
    start = date(2000, 1, 1)
    # Bounds land exactly on fixture row dates: row 5 (t_start, inclusive)
    # and row 20 (t_end, exclusive) -> rows 5..19 survive, 15 rows.
    t_start = date.fromordinal(start.toordinal() + 5 * 90)
    t_end = date.fromordinal(start.toordinal() + 20 * 90)
    store = _store(path, t_start=t_start, t_end=t_end)

    assert store.db.shape == (15, DIM)
    assert store.dates is not None
    epoch = date(1970, 1, 1)
    # t_start inclusive: the row dated exactly t_start is kept.
    assert store.dates.min().item() == float((t_start - epoch).days)
    # t_end exclusive: the row dated exactly t_end is dropped; the newest
    # kept row is one fixture step (90 days) before t_end.
    assert store.dates.max().item() == float((t_end - epoch).days - 90)
    assert float((t_end - epoch).days) not in store.dates.tolist()

    # Without bounds the same fixture yields all 24 rows, so the assertion
    # above is not vacuous.
    unbounded = _store(path)
    assert unbounded.db.shape == (24, DIM)


def test_startup_log_carries_corpus_row_count_and_window(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The 'vector db (M, D)' startup line also reports the pre-sampling
    corpus row count (so silent max_rows subsampling is visible) and the
    effective t-bounds window when one is configured."""
    _write_store_parquet(path := tmp_path / "store")
    start = date(2000, 1, 1)
    # Window spanning the whole fixture: all 24 rows are collected, then
    # max_rows subsamples them to 10 - exactly the silent path this line
    # must make visible.
    t_start = start
    t_end = date.fromordinal(start.toordinal() + 24 * 90)
    with caplog.at_level("INFO", logger="data.datasets.retrieval_dataset"):
        _store(path, t_start=t_start, t_end=t_end, max_rows=10)
    line = next(r.message for r in caplog.records if "vector db" in r.message)
    # 24 rows were collected; max_rows subsampled them to 10.
    assert "24 corpus rows" in line
    assert "max_rows=10" in line
    assert f"window [{t_start}, {t_end})" in line


def test_experiment_corpus_filter_is_independent_of_example_filter() -> None:
    """The experiment wires a separate corpus filter expression
    (cited_by_count >= 1, no field restriction) and pins the store window to
    1950-01-01 <= date < 2018-01-01, so corpus scope can differ from the
    example datasets' scope. The experiment module is imported here (not at
    module level) so the rest of this suite does not depend on its heavier
    import chain (checkpointing/tracking)."""
    from config.experiments import retrieval_forecast as exp

    assert set(exp._CORPUS_FILTER_EXPR.meta.root_names()) == {"cited_by_count"}
    assert set(exp._EXAMPLES_FILTER_EXPR.meta.root_names()) == {
        "cited_by_count",
        "field_name",
    }
    assert exp._STORE_T_START == date(1950, 1, 1)
    assert exp._STORE_T_END == date(2018, 1, 1)

    # Semantics on a toy frame: the corpus filter keeps every cited paper
    # regardless of field; the example filter keeps only Medicine.
    df = pl.DataFrame(
        {
            "cited_by_count": [1.0, 1.0, 0.0],
            "field_name": ["Chemistry", "Medicine", "Medicine"],
        }
    )
    assert df.filter(exp._CORPUS_FILTER_EXPR)["field_name"].to_list() == [
        "Chemistry",
        "Medicine",
    ]
    assert df.filter(exp._EXAMPLES_FILTER_EXPR)["field_name"].to_list() == [
        "Medicine"
    ]


def test_dim_guard_raises_on_embedding_mismatch() -> None:
    cfg = RetrievalModelConfig(
        n_heads=2, n_layers=1, vocab_size=64, embed_dim=16, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=2, top_k=2, max_len=8,
    )
    embedder = AbstractQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.dropout, torch.device("cpu"), torch.float32,
    )
    with pytest.raises(ValueError, match="768") as exc_info:
        RetrievalForecast(cfg, embedder, torch.randn(20, 768))
    assert "16" in str(exc_info.value)


def test_end_to_end_grad_flow_with_delta_filter() -> None:
    torch.manual_seed(0)
    device, dtype = torch.device("cpu"), torch.float32
    cfg = RetrievalModelConfig(
        n_heads=2, n_layers=1, vocab_size=64, embed_dim=DIM, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=2, top_k=2, n_candidates=8,
        max_len=8,
    )
    embedder = AbstractQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.dropout, device, dtype,
    )
    db = torch.randn(30, DIM)
    db_dates = torch.arange(30, dtype=torch.float32) * 100.0
    model = RetrievalForecast(
        cfg, embedder, db, store_search=None, device=device, dtype=dtype,
        store_dates=db_dates, delta_years=1.0,
    )

    B, T = 3, 6
    x = torch.randint(1, cfg.vocab_size, (B, T))
    mask = torch.ones(B, T, dtype=torch.bool)
    batch = TokenBatch(
        id=torch.arange(B), x=x, y=torch.rand(B, 1).round(),
        mask=mask, weight=None,
        date=torch.tensor([2500.0, 2700.0, 2900.0]),
    )
    out = model(batch)
    assert out.logits.shape == (B, 1)
    out.logits.sum().backward()
    assert all(p.grad is not None for p in model.embedder.parameters())

    # And the masked path really excluded too-recent rows from the pool.
    q = model.embedder(batch.x, batch.mask)
    idx = model.retriever.search(q, cfg.n_candidates, batch.date)
    cutoffs = batch.date - 365.25
    assert (db_dates[idx.reshape(B, -1)] <= cutoffs[:, None]).all()

    # CLaRa hard picks: distinct, and no selected row newer than cutoff.
    selected = model.retriever(
        q, cfg.scale, batch.date, n_candidates=cfg.n_candidates
    )
    assert selected.shape == (B, cfg.n_queries, cfg.top_k, DIM)
    for b in range(B):
        sel_dates = db_dates[
            _picks_of(model.retriever, q[b : b + 1], cfg, batch.date[b : b + 1])
        ]
        assert (sel_dates <= cutoffs[b].item()).all()


def _picks_of(
    retriever: VectorRetriever,
    q_single: torch.Tensor,
    cfg: RetrievalModelConfig,
    dates: torch.Tensor,
) -> torch.Tensor:
    """Recompute the hard picks for one example via the masked argmax loop."""
    idx = retriever.search(q_single, cfg.n_candidates, dates)
    pool = retriever.db[idx]
    s_hat = torch.einsum("bnd,bncd->bnc", q_single, pool) / max(cfg.scale, 1e-6)
    s_hat = s_hat.reshape(-1, cfg.n_candidates).float()
    cutoff = retriever._effective_cutoffs(dates, s_hat.size(0))
    allowed = retriever.dates_buf[idx.reshape(-1, cfg.n_candidates)] <= (
        cutoff[:, None]
    )
    taken = torch.zeros(s_hat.size(0), cfg.n_candidates, dtype=torch.bool)
    picks = torch.full((s_hat.size(0), cfg.top_k), -1, dtype=torch.long)
    for j in range(cfg.top_k):
        logits = s_hat + torch.log(((~taken) & allowed).float() + 1e-6)
        r = logits.argmax(dim=-1)
        picks[:, j] = r
        taken = taken.scatter(1, r[:, None], True)
    return picks.reshape(-1)


def test_st_forward_equals_hard_gather() -> None:
    """Algorithm 1 forward: the returned selection is exactly the hard-picked
    pool vectors, with no soft-weight contamination."""
    torch.manual_seed(11)
    retriever, q = _tiny_retriever()
    out = retriever(q, 0.07, None, n_candidates=6)

    idx = retriever.search(q.detach(), 6, None)  # (1, 1, 6)
    # Recompute Algorithm 1's hard picks by hand on the same pool.
    pool = retriever.db[idx[0, 0]]
    s_hat = (q.detach()[0, 0] @ pool.T) / max(0.07, 1e-6)
    taken = torch.zeros(pool.size(0), dtype=torch.bool)
    hard = []
    for _ in range(retriever.top_k):
        logits = s_hat + torch.log(((~taken).float()) + 1e-6)
        r = int(logits.argmax())
        hard.append(r)
        taken[r] = True
    expected = retriever.db[torch.tensor(hard)]
    assert torch.allclose(out[0, 0], expected, atol=1e-6)


def test_st_no_duplicate_selections() -> None:
    torch.manual_seed(12)
    retriever, q = _tiny_retriever()
    out = retriever(q, 0.07, None, n_candidates=6)
    idx = retriever.search(q.detach(), 6, None)
    pool = retriever.db[idx[0, 0]]
    # Match each returned row back to a pool row; all k rows must differ.
    matches = torch.stack(
        [(pool - out[0, 0, j].detach()).abs().sum(-1).argmin() for j in range(retriever.top_k)]
    )
    assert len(set(matches.tolist())) == retriever.top_k


def test_st_gradient_matches_manual_estimator() -> None:
    """Autograd through the ST path equals the hand-derived gradient:
    dL/dZ_soft_j = g_j with g_j[c] = sum_e pool[c, e], pushed through the
    softmax jacobian per round, then dL/dq via the score einsum."""
    torch.manual_seed(13)
    retriever, q = _tiny_retriever(n_candidates=4)
    tau = 0.07
    out = retriever(q, tau, None, n_candidates=4)
    loss = out.sum()
    loss.backward()

    with torch.no_grad():
        idx = retriever.search(q.detach(), 4, None)
        pool = retriever.db[idx[0, 0]].float()  # (4, DIM)
        s_hat = (q.detach()[0, 0].float() @ pool.T) / max(tau, 1e-6)  # (4,)
        g = pool.sum(-1)  # dL/dZ[b,j,c] = sum_e pool[c,e] (all candidates)
        d_s = torch.zeros(4)
        taken = torch.zeros(4, dtype=torch.bool)
        for _ in range(retriever.top_k):
            mask = ~taken
            logits = s_hat + torch.log(mask.float() + 1e-6)
            p = torch.softmax(logits, dim=-1)
            # softmax jacobian: dp/dlogits = p * (g - <p, g>) over ALL
            # candidates; masked ones keep a tiny p via log(0 + eps).
            d_logits = p * (g - (p * g).sum())
            d_s += d_logits / max(tau, 1e-6)
            taken[int(logits.argmax())] = True
        d_q = d_s @ pool  # ds/dq = pool (cosine scores are linear in q here)

    assert q.grad is not None
    assert torch.allclose(q.grad[0, 0], d_q, atol=1e-5), (
        f"autograd {q.grad[0, 0]} vs manual {d_q}"
    )
    assert bool(torch.isfinite(q.grad).all()) and q.grad.abs().sum() > 0


def test_clara_respects_delta_filter() -> None:
    """Neither the stage-1 pool nor the ST hard picks may contain rows
    newer than example_date - delta_years * 365.25."""
    torch.manual_seed(14)
    db = torch.nn.functional.normalize(
        torch.randn(24, DIM, generator=torch.Generator().manual_seed(14)), dim=-1
    )
    db_dates = torch.arange(24, dtype=torch.float32) * 90.0
    retriever = VectorRetriever(
        db, 3, None, torch.device("cpu"), dates=db_dates, delta_years=1.0
    )
    q = torch.nn.functional.normalize(
        torch.randn(2, 2, DIM, generator=torch.Generator().manual_seed(15)),
        dim=-1,
    )
    # Cutoffs inside the db range so too-recent rows exist.
    example_dates = torch.tensor([db_dates.max().item(), db_dates.max().item() - 300.0])
    cutoffs = example_dates - 365.25
    assert bool((db_dates[None, :] > cutoffs[:, None]).any())

    pool_idx = retriever.search(q, 8, example_dates)
    assert (db_dates[pool_idx.reshape(2, -1)] <=
            torch.repeat_interleave(cutoffs, 2)[:, None]).all()

    selected = retriever(q, 0.07, example_dates, n_candidates=8)
    assert selected.shape == (2, 2, 3, DIM)
    # Every selected row must sit inside the allowed pool of its example.
    for b in range(2):
        pool_idx_b = retriever.search(q[b : b + 1], 8, example_dates[b : b + 1])
        pool = retriever.db[pool_idx_b]  # (1, 2, 8, DIM)
        for n in range(2):
            d = (pool[0, n] - selected[b, n].detach()).abs().sum(-1).argmin()
            assert db_dates[pool_idx_b[0, n, d]] <= cutoffs[b].item()


def _tiny_retriever(
    n_candidates: int = 6,
) -> tuple[VectorRetriever, torch.Tensor]:
    """One query row (B=1, N=1) over a 12-row db, no dates."""
    db = torch.nn.functional.normalize(
        torch.randn(12, DIM, generator=torch.Generator().manual_seed(10)), dim=-1
    )
    retriever = VectorRetriever(db, 2, None, torch.device("cpu"))
    q = torch.nn.functional.normalize(
        torch.randn(1, 1, DIM, generator=torch.Generator().manual_seed(11)),
        dim=-1,
    ).requires_grad_(True)
    assert n_candidates >= retriever.top_k
    return retriever, q


# ---------------------------------------------------------------------------
# v2.5 "B" variant: interleaving schedules, deep embedder, forecaster blocks
# ---------------------------------------------------------------------------


def test_cross_layer_indices_semantics() -> None:
    """after is inclusionary, until exclusionary (Python range), the
    frequency anchors at after, and None until means the whole stack."""
    from models.retrieval_forecast_b import CrossSchedule, cross_layer_indices

    # Dense band: DETR/Q-Former style.
    assert cross_layer_indices(CrossSchedule(8, 1, 0, 8)) == list(range(8))
    # Every second block starting at 1: frequency anchored at after.
    assert cross_layer_indices(CrossSchedule(8, 2, 1, None)) == [1, 3, 5, 7]
    # Bounded band excludes until, and blocks after it stay pure self-attn.
    assert cross_layer_indices(CrossSchedule(8, 1, 0, 2)) == [0, 1]
    # Empty band (pre-2.5 forecaster default).
    assert cross_layer_indices(CrossSchedule(8, 1, 0, 0)) == []
    # after == until is empty too.
    assert cross_layer_indices(CrossSchedule(8, 1, 3, 3)) == []
    # Anchor: after=5, every=3 picks 5, then 8 (out of an 8-stack: just 5).
    assert cross_layer_indices(CrossSchedule(8, 3, 5, None)) == [5]


def test_schedule_band_exceeding_stack_rejected() -> None:
    with pytest.raises(ValueError, match="forecaster"):
        RetrievalModelConfigB(
            n_heads=2, n_layers=4, vocab_size=64, embed_dim=16, hidden_dim=32,
            n_out=1, dropout=0.0, n_queries=2, top_k=2, max_len=8,
            forecaster_cross_after=0, forecaster_cross_until=5,
        )
    with pytest.raises(ValueError, match="embedder"):
        RetrievalModelConfigB(
            n_heads=2, n_layers=4, vocab_size=64, embed_dim=16, hidden_dim=32,
            n_out=1, dropout=0.0, n_queries=2, top_k=2, max_len=8,
            embedder_n_layers=2, embedder_cross_after=1,
            embedder_cross_until=3,
        )


def test_b_config_defaults_build_the_a_architecture() -> None:
    """The B config's schedule defaults must reproduce the pre-2.5 stack:
    no cross sub-layers in any forecaster block, and the base embedder
    accepted unchanged."""
    from models.retrieval_forecast_b import (
        AbstractQueryEmbedder as BAbstractQueryEmbedder,
        InterleavedTransformerBlock,
    )

    cfg = RetrievalModelConfigB(
        n_heads=2, n_layers=3, vocab_size=64, embed_dim=DIM, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=2, top_k=2, max_len=8,
    )
    embedder = BAbstractQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.dropout, torch.device("cpu"), torch.float32,
    )
    model = RetrievalForecastB(
        cfg, embedder, torch.randn(20, DIM), device=torch.device("cpu"),
        dtype=torch.float32,
    )
    for layer in model.layers:
        assert isinstance(layer, InterleavedTransformerBlock)
        assert not layer.with_cross
        assert not hasattr(layer, "cross_attn")


def test_deep_embedder_requires_matching_config() -> None:
    from models.retrieval_forecast_b import CrossSchedule, DeepQueryEmbedder

    cfg = RetrievalModelConfigB(
        n_heads=2, n_layers=2, vocab_size=64, embed_dim=DIM, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=2, top_k=2, max_len=8,
        embedder_n_layers=2,
    )
    base = AbstractQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.dropout, torch.device("cpu"), torch.float32,
    )
    with pytest.raises(ValueError, match="DeepQueryEmbedder"):
        RetrievalForecastB(cfg, base, torch.randn(20, DIM))

    deep = DeepQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.hidden_dim, cfg.dropout, CrossSchedule(3, 1, 0, None),
        torch.device("cpu"), torch.float32,
    )
    with pytest.raises(ValueError, match="depth"):
        RetrievalForecastB(cfg, deep, torch.randn(20, DIM))


def test_b_variant_end_to_end_grad_flow() -> None:
    """Deep embedder + interleaved forecaster: shape contract, the schedule
    actually places cross sub-layers, and gradients still reach the embedder
    through the CLaRa straight-through path."""
    from models.retrieval_forecast_b import DeepQueryEmbedder

    torch.manual_seed(0)
    device, dtype = torch.device("cpu"), torch.float32
    cfg = RetrievalModelConfigB(
        n_heads=2, n_layers=4, vocab_size=64, embed_dim=DIM, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=2, top_k=2, n_candidates=8,
        max_len=8, embedder_n_layers=2,
        forecaster_cross_every=2, forecaster_cross_after=1,
        forecaster_cross_until=None,
    )
    embedder = DeepQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.hidden_dim, cfg.dropout, cfg.embedder_schedule, device, dtype,
    )
    db = torch.randn(30, DIM)
    model = RetrievalForecastB(
        cfg, embedder, db, store_search=None, device=device, dtype=dtype,
    )

    # Schedule placement: band [1, 4) every 2 -> blocks 1 and 3 cross.
    assert [getattr(l, "with_cross", False) for l in model.layers] == [
        False, True, False, True
    ]
    # Embedder: 2 latent blocks, both re-crossing (until=None).
    assert all(b.with_cross for b in model.embedder.blocks)

    B, T = 3, 6
    x = torch.randint(1, cfg.vocab_size, (B, T))
    mask = torch.ones(B, T, dtype=torch.bool)
    batch = TokenBatch(
        id=torch.arange(B), x=x, y=torch.rand(B, 1).round(),
        mask=mask, weight=None, date=None,
    )
    out = model(batch)
    assert out.logits.shape == (B, 1)
    out.logits.sum().backward()
    assert all(p.grad is not None for p in model.embedder.parameters())
    lat_grad = model.embedder.latents.grad
    assert lat_grad is not None and bool(torch.isfinite(lat_grad).all())


def test_b_embedder_is_position_free() -> None:
    """The deep embedder must not use RoPE: no rotary buffers and no
    RoPEAttention anywhere in its module tree (latents are position-free
    and the token sequence is consumed as a set, like the base embedder)."""
    from models.retrieval_forecast_b import DeepQueryEmbedder

    cfg = RetrievalModelConfigB(
        n_heads=2, n_layers=2, vocab_size=64, embed_dim=DIM, hidden_dim=32,
        n_out=1, dropout=0.0, n_queries=2, top_k=2, max_len=8,
        embedder_n_layers=2,
    )
    embedder = DeepQueryEmbedder(
        cfg.vocab_size, cfg.embed_dim, cfg.n_queries, cfg.n_heads,
        cfg.hidden_dim, cfg.dropout, cfg.embedder_schedule,
        torch.device("cpu"), torch.float32,
    )
    named = [n for n, _ in embedder.named_modules()]
    assert not any("rope" in n.lower() or "rotary" in n.lower() for n in named)
    # And nn.MultiheadAttention throughout (no RoPEAttention anywhere).
    from models.retrieval_forecast_b import RoPEAttention

    assert not any(isinstance(m, RoPEAttention) for m in embedder.modules())
