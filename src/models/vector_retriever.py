import torch
import torch.nn as nn
from torch import Tensor
import logging

class VectorRetriever(nn.Module):
    """Fixed vector database with CLaRa straight-through top-k selection.

    Stage 1 is a no-grad search for ``n_candidates`` pool rows (FAISS store
    path when no dates are given, exact masked matmul against this module's
    device-local ``db`` buffer otherwise). Stage 2 is the differentiable
    top-k straight-through estimator from CLaRa (He et al., 2026,
    Algorithm 1): per selection round the hard pick is the masked argmax of
    the scaled pool scores, the soft distribution is a softmax over the
    whole masked pool, previously picked rows are masked out of both, and
    the returned selection is ``Z = Z_hard + (Z_soft - SG(Z_soft))``. The
    forward value is exactly the hard-picked pool vectors (train matches
    inference); gradients reach the query embeddings through ``Z_soft``
    only. The database side is gradient-cancelled by construction (buffer).

    With per-example ``dates`` (and a store that loaded its own), database
    rows published later than ``example_date - delta_years * 365.25`` days
    are excluded from every round's mask. Examples with no candidate that
    old get ``delta`` relaxed to 0 for that example; if the example is
    older than every database row the mask is dropped for it entirely
    (warned once).
    """

    _warned_no_candidates = False
    _warned_no_dates_strategy = False

    def __init__(
        self,
        db: Tensor,
        top_k: int,
        device: torch.device,
        dates: Tensor | None = None,
        delta_years: float = 0.0,
        dtype: torch.dtype = torch.float32,
        candidate_strategy: str = "nearest",
        gumbel_tau: float = 1.0,
        mixed_random_ratio: float = 0.50,
    ):
        super().__init__()
        self.top_k = top_k
        self.candidate_strategy = candidate_strategy
        self.gumbel_tau = gumbel_tau
        self.compute_dtype = dtype
        self.mixed_random_ratio = mixed_random_ratio
        # The db buffer is stored in the compute dtype so the stage-2 pool
        # gather (B, N, C, D) — the single largest tensor in the model — is
        # half/quarter the fp32 size. Stage-1 scores upcast to fp32 for the
        # exact top-k; the C-width score matrices are small either way.
        self.register_buffer(
            "db",
            torch.nn.functional.normalize(db.float(), dim=-1)
            .to(device=device, dtype=dtype),
            persistent=False,
        )
        self.dates_buf: Tensor | None
        if dates is not None:
            self.register_buffer(
                "dates_buf",
                torch.as_tensor(dates, dtype=torch.float32).reshape(-1).to(device),
                persistent=False,
            )
        self.delta_years = float(delta_years)

    def _effective_cutoffs(self, dates: Tensor, rows: int) -> Tensor:
        """Per-example date cutoffs with the relaxation ladder applied.

        ``dates`` is ``(B,)`` days-since-epoch example dates; ``rows`` is
        B*N (each example repeats for its N queries). Returns ``(rows,)``
        float32 cutoffs such that db rows with ``store_dates <= cutoff``
        are eligible. Ladder: delta -> 0 only for examples with no
        candidate a full delta older; the filter is dropped (cutoff = +inf)
        for examples with fewer than ``top_k`` eligible rows even at
        delta = 0 (warned once). Post-ladder, every example has at least
        ``top_k`` eligible rows, so no ST round can be fully masked.
        """
        store_dates = getattr(self, "dates_buf", None)
        if store_dates is None:
            raise ValueError(
                "Per-example date filtering requires a vector store built "
                "with time_col set (store dates were not provided)"
            )
        d = dates.detach().reshape(-1).float().to(self.db.device)
        d = d.repeat_interleave(rows // d.size(0))  # (B*N,) per query row
        cutoff = d - self.delta_years * 365.25
        allowed = store_dates[None, :] <= cutoff[:, None]  # (rows, M)
        if not bool(allowed.any(dim=1).all()):
            # Ladder 1: relax delta to 0 ONLY for the rows that lack a
            # candidate a full delta older (gated on the ORIGINAL cutoff);
            # rows that already have delta-old candidates keep their
            # original cutoff, so the recency filter is not weakened for
            # them.
            relaxed = store_dates[None, :] <= d[:, None]
            cutoff = torch.where(
                ~allowed.any(dim=1) & relaxed.any(dim=1), d, cutoff
            )
            allowed = store_dates[None, :] <= cutoff[:, None]
        if not bool((allowed.sum(dim=1) >= self.top_k).all()):
            # Ladder 2: fewer than top_k eligible rows even at delta=0 ->
            # the ST loop would hit a fully-masked round (argmax over an
            # all-masked row silently picks pool slot 0), so drop the
            # filter for those rows only.
            if not VectorRetriever._warned_no_candidates:
                logging.getLogger(__name__).warning(
                    "delta filter: some examples have fewer than top_k "
                    "candidate rows old enough; dropping the recency filter "
                    "for those examples"
                )
                VectorRetriever._warned_no_candidates = True
            cutoff = cutoff.masked_fill(
                allowed.sum(dim=1) < self.top_k, float("inf")
            )
            allowed = store_dates[None, :] <= cutoff[:, None]
        if not bool((allowed.sum(dim=1) >= self.top_k).all()):
            raise ValueError(
                f"vector db has fewer than top_k ({self.top_k}) rows "
                "eligible even without the recency filter; the CLaRa ST "
                "loop cannot select top_k distinct rows"
            )
        return cutoff

    @torch.no_grad()
    def search(
        self,
        q: Tensor,
        n_candidates: int,
        dates: Tensor | None = None,
    ) -> Tensor:
        """(B, N, D) -> (B, N, n_candidates) stage-1 pool row indices.

        ``dates`` is ``(B,)`` float32 days-since-epoch values, or None for
        unfiltered search (FAISS store path when available). With dates,
        the pool width shrinks to ``min(n_candidates, min eligible count)``
        so every returned row satisfies its example's cutoff (pool purity:
        no disallowed row can enter via a ``-inf`` slot). Without dates and
        with a db smaller than ``n_candidates``, a faiss index would return
        ``-1`` labels for the missing slots (which index-wrap to the last
        row), so that corner raises instead.

        Random and mixed draw their Gumbel noise from the run's seeded
        global torch stream (the loader seeds it from the module seed
        before ``build()``), not from a per-batch fold. Strategy scope
        (AD1): random/mixed apply ONLY to the date-filtered exact path
        below. On the no-dates path they fall back to "nearest" with a
        once-only warning: the FAISS store path returns indices only (no
        scores to perturb), and re-scoring there would open a second
        search-semantics code path beside the one 2.3 deliberately
        unified. "nearest" is byte-identical to the pre-2.4 behaviour on
        both paths.
        """
        B, N, _ = q.shape
        if dates is None:
            # Strategy scope (AD1, see docstring): random/mixed need the
            # date-masked exact score matrix; on the no-dates path (FAISS
            # store or plain matmul top-k) they degrade to "nearest".
            if (
                self.candidate_strategy != "nearest"
                and not VectorRetriever._warned_no_dates_strategy
            ):
                logging.getLogger(__name__).warning(
                    "candidate_strategy=%r has no effect without per-example "
                    "dates (the no-dates path has no masked score matrix to "
                    "perturb); falling back to nearest",
                    self.candidate_strategy,
                )
                VectorRetriever._warned_no_dates_strategy = True
            if self.db.size(0) < n_candidates:
                raise ValueError(
                    f"vector db has {self.db.size(0)} rows but "
                    f"n_candidates is {n_candidates}; a faiss index would "
                    "return -1 labels for the missing slots (which "
                    "index-wrap to the last row) and the matmul fallback "
                    "would return a short pool"
                )
            scores = (
                q.detach().reshape(B * N, -1).float() @ self.db.float().T
            )  # (B*N, M)
            k = min(n_candidates, scores.size(-1))
            _, idx = torch.topk(scores, k=k, dim=-1)
            return idx.reshape(B, N, k)

        flat = q.detach().reshape(B * N, -1).float()  # (B*N, D)
        cutoff = self._effective_cutoffs(dates, B * N)
        store_dates = getattr(self, "dates_buf")
        allowed = store_dates[None, :] <= cutoff[:, None]  # (B*N, M)
        # Pool purity: cap the pool at the smallest per-row eligible count
        # (>= top_k after the ladder) so a disallowed row can never fill a
        # ``-inf`` slot and later win an early ST round.
        k_pool = min(n_candidates, int(allowed.sum(dim=1).min().item()))
        scores = flat @ self.db.float().T  # (B*N, M), fp32 for exact top-k
        scores = scores.masked_fill(~allowed, float("-inf"))
        strategy = self.candidate_strategy
        if strategy == "nearest":
            _, idx = torch.topk(scores, k=k_pool, dim=-1)
            return idx.reshape(B, N, k_pool)
        # Run-stream Gumbel noise (F5): the draw joins the run's seeded
        # global torch stream (seeded by the loader from the module seed
        # before ``build()``), so pool selection shares the run's RNG
        # instead of a per-batch id fold. Resume pool stability is
        # consciously traded away (ratified). Perturbing the masked fp32
        # scores reuses torch.topk (no multinomial: no graph-break risk
        # and no per-row host sync); -inf slots stay -inf under the
        # perturbation, so pool purity is preserved exactly.
        # gumbel_tau smooths the sampling distribution (see its comment);
        # -inf / tau stays -inf, so the masked rows can never win.
        gumbel = -torch.log(
            -torch.log(
                torch.rand(
                    scores.shape,
                    device=scores.device,
                    dtype=torch.float32,
                )
                + 1e-12
            )
            + 1e-12
        )
        if strategy == "random":
            _, idx = torch.topk(scores / self.gumbel_tau + gumbel, k=k_pool, dim=-1)
            return idx.reshape(B, N, k_pool)
        # "mixed" (AD4): ONE pool of width k_pool - nearest majority plus
        # a Gumbel-random minority at the fixed MIXED_RANDOM_RATIO, not two
        # concatenated pools. If the pool barely fits top_k there is no
        # room for a minority and the pool degrades to pure nearest.
        n_rand = min(int(k_pool * self.mixed_random_ratio), k_pool - self.top_k)
        if n_rand <= 0:
            _, idx = torch.topk(scores, k=k_pool, dim=-1)
            return idx.reshape(B, N, k_pool)
        n_nearest = k_pool - n_rand
        nearest = torch.topk(scores, k=n_nearest, dim=-1).indices  # (B*N, n_nearest)
        nearest_mask = torch.zeros_like(allowed)
        nearest_mask.scatter_(1, nearest, True)
        # Random minority: best perturbed picks outside the nearest set.
        fill = torch.topk(
            (scores / self.gumbel_tau + gumbel).masked_fill(
                nearest_mask, float("-inf")
            ),
            k=n_rand,
            dim=-1,
        ).indices
        idx = torch.cat([nearest, fill], dim=-1)
        return idx.reshape(B, N, k_pool)

    def forward(
        self,
        q: Tensor,
        scale: float,
        dates: Tensor | None = None,
        n_candidates: int | None = None,
    ) -> Tensor:
        """(B, N, D) -> selected vectors (B, N, top_k, D).

        CLaRa straight-through top-k over the stage-1 candidate pool
        (Algorithm 1 of He et al., 2026). Forward value: exactly the
        hard-picked pool vectors. Backward: softmax gradient over the
        masked pool, reaching ``q``. Random and mixed pool selection
        draws from the run's seeded global torch stream.
        """
        B, N, _ = q.shape
        C = n_candidates if n_candidates is not None else self.top_k
        if C < self.top_k:
            raise ValueError(
                f"n_candidates ({C}) must be >= top_k ({self.top_k})"
            )
        # Algorithm 1, input: stage-1 pool over the (masked) scores.
        idx = self.search(q, C, dates)  # (B, N, pool), no grad
        C = idx.size(-1)  # min(n_candidates, db rows)
        if idx.size(-1) < self.top_k:
            raise ValueError(
                f"Stage-1 pool has {idx.size(-1)} rows but top_k is "
                f"{self.top_k}; the vector db is smaller than the model "
                "configuration assumes"
            )
        pool = self.db[idx].to(q.dtype)  # (B, N, C, D), constants, compute dtype
        # ~s = s / max(tau, 1e-6): cosine scores scaled by the temperature.
        # Computed in the pool/queries' dtype (bf16/fp16 when enabled), then
        # upcast: the CLaRa loop itself runs in fp32 on the small (B*N, C)
        # score matrices for softmax/log-mask stability.
        s_hat = (
            torch.einsum("bnd,bncd->bnc", q, pool) / max(scale, 1e-6)
        ).float()
        s_hat = s_hat.reshape(B * N, C)  # (B*N, C), already fp32
        pool_flat = pool.reshape(B * N, C, -1)

        # Eligibility mask for the pool rows under the same relaxed cutoffs
        # the stage-1 search used (per-example date filter; all-True when
        # no dates are given).
        if dates is None:
            allowed_pool = torch.ones_like(s_hat, dtype=torch.bool)
        else:
            store_dates = getattr(self, "dates_buf")
            cutoff = self._effective_cutoffs(dates, B * N)  # (B*N,)
            pool_dates = store_dates[idx.reshape(B * N, C)]  # (B*N, C)
            allowed_pool = pool_dates <= cutoff[:, None]

        # CLaRa loop, vectorised over the B*N query rows.
        eps = 1e-6  # Algorithm 1 log(mask + eps); value unspecified in paper
        BN = B * N
        z_hard = torch.zeros(BN, self.top_k, C, device=s_hat.device)
        z_soft = torch.zeros(BN, self.top_k, C, device=s_hat.device)
        taken = torch.zeros(BN, C, dtype=torch.bool, device=s_hat.device)
        for j in range(self.top_k):
            # (2) soft+hard mask: 1 - SG(taken), times the date eligibility.
            mask = (~taken) & allowed_pool  # (B*N, C)
            # Follows Algorithm 1: tau divides s only (s_hat). Main-text
            # eq 3.3 (tau outside the whole expression) is NOT equivalent:
            # there a masked entry loses unconditionally, here only via
            # log(eps).
            logits = s_hat + torch.log(mask.float() + eps)
            # (1) hard selection: argmax over unmasked candidates.
            r_j = logits.argmax(dim=-1)  # (B*N,)
            z_hard[:, j].scatter_(1, r_j[:, None], 1.0)
            # (2) soft selection: softmax over the whole masked pool.
            z_soft[:, j] = torch.softmax(logits, dim=-1)
            # (3) taken = min(taken + onehot(r_j), 1).
            taken = taken.scatter(1, r_j[:, None], True)
        # Straight-through: forward value is Z_hard; gradient flows via Z_soft.
        z = z_hard + (z_soft - z_soft.detach())

        # M^(k) = Z M: gather the hard-picked pool vectors in forward.
        # einsum runs in the pool's compute dtype (z is fp32); the fp32
        # upcast of the (B*N, C, D) pool happens only in the small
        # score einsum above, never on the full gathered tensor.
        selected = torch.einsum(
            "bkc,bce->bke", z.to(pool_flat.dtype), pool_flat
        )
        return selected.to(q.dtype).reshape(B, N, self.top_k, -1)
