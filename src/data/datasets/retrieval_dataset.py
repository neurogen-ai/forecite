"""Datasets for embedding-retrieval forecasting.

- :class:`VectorStoreDataset` loads a precomputed embedding column from a
  parquet dataset into an in-memory vector database, ready to be queried by
  the model's query embedder (FAISS when available, torch matmul otherwise).
- :class:`RetrievalDataset` serves the target papers themselves (token ids +
  binary threshold target) exactly like :class:`TextTokenDataset`; it exists
  as a distinct class so retrieval runs are identifiable in configs and logs.
"""

from __future__ import annotations

from logging import getLogger
from pathlib import Path

import polars as pl
import torch
from datetime import date
from pydantic import BaseModel, ConfigDict, PositiveInt, model_validator
from torch import Tensor
from torch.utils.data import Dataset  # type: ignore[reportUnknownVariableType]
from torch.utils.data import default_collate  # type: ignore[reportUnknownVariableType]

from data.datasets.ipc_cache import load_or_build, source_stamp
from data.datasets.types import EmbeddingBatch, TokenBatch

from data.datasets.text_token_dataset import (
    TextTokenDataset,
    TextTokenDatasetConfig,
)
from data.sources import DataSource
from utils import component
from utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)

try:  # pragma: no cover - optional dependency
    import faiss  # type: ignore[import-untyped]

    _HAS_FAISS = True
except ImportError:
    faiss = None
    _HAS_FAISS = False


class VectorStoreDatasetConfig(BaseModel):
    loc: str
    embedding_col: str
    filter: pl.Expr | None = None
    max_rows: int | None = None
    normalize: bool = True
    time_col: str | None = "publication_date"
    # Optional corpus time bounds (same convention as TextTokenDataset:
    # t_start inclusive, t_end exclusive). Applied to the time column at
    # load time; both default to None = no bound. These bound the *store*
    # independently of the example datasets' t_start/t_end, so the corpus
    # can cover a different window than the training rows.
    t_start: date | None = None
    t_end: date | None = None
    delta_years: float = 0.0
    # v2.6.0 "C" variant, additive only (defaults keep the A/B store byte
    # identical): when ``text_cols`` is set, the store ALSO loads the
    # concatenated token texts of every db row so the retrieval-forecast C
    # model can gather the actual text values of its selected rows (not just
    # their embeddings). ``text_cols`` and ``text_max_len`` must be set
    # together (validated below).
    text_cols: list[str] | None = None
    text_max_len: PositiveInt | None = None
    pad_token_id: int = 0
    # v2.12 "F"/"G" variants, additive only (defaults keep existing stores
    # byte identical): when ``id_col`` is set, the store ALSO loads that
    # column as an int64 tensor ``ids`` row-aligned with ``db``. The F and G
    # models use it as an id -> own-embedding lookup table (each example's
    # own precomputed abstract embedding, gathered by ``TokenBatch.id``).
    id_col: str | None = None
    name: str
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def _check_text_cols(self) -> "VectorStoreDatasetConfig":
        if (self.text_cols is None) != (self.text_max_len is None):
            raise ValueError(
                "text_cols and text_max_len must be set together: "
                f"text_cols={self.text_cols!r}, text_max_len={self.text_max_len!r}"
            )
        return self


@component
class VectorStoreDataset(Dataset):
    """In-memory vector database built from a parquet embedding column.

    Loads ``config.embedding_col`` (a list-of-floats column produced by the
    preprocess embed step) from every parquet file under the source, stacks
    it into an ``(M, D)`` tensor, and optionally L2-normalises it for inner
    product search. Exposes ``search`` for no-grad top-k retrieval plus the
    raw ``db`` tensor for differentiable re-scoring in the model. When
    ``config.time_col`` is set, publication dates are also loaded and exposed
    as ``dates`` (float32 days-since-epoch ordinals) so the model can apply
    the ``delta_years`` recency filter during vector search: a database row
    is only retrievable for an example whose publication date is at least
    ``delta_years`` years later (rows with date greater than
    ``example_date - delta_years * 365.25`` days are excluded; the boundary
    itself is inclusive).

    With ``config.text_cols`` set (v2.6.0 "C" variant), the concatenated
    token texts of every db row are also loaded as an ``(M, text_max_len)``
    int32 tensor ``texts`` (head-truncated and padded with
    ``config.pad_token_id``, matching TextTokenDataset's concat semantics).
    The text columns join ``needed`` BEFORE the lazy scan, so filter /
    drop_nulls / t-bounds / max_rows sampling apply uniformly and row
    alignment with ``db`` holds by construction: rows with a null in any
    text column are dropped from the corpus entirely, which keeps text
    retrieval total (every db row has a text).
    """

    config = VectorStoreDatasetConfig

    def __init__(
        self,
        *,
        config: VectorStoreDatasetConfig,
        source: DataSource,
    ) -> None:
        super().__init__()
        self.config = config
        data_path = Path(source.resolve())
        files = list(data_path.glob("*.par*"))
        if not files:
            raise FileNotFoundError(f"No parquet files under {data_path}")

        needed = [config.embedding_col]
        if config.filter is not None:
            # The predicate may reference columns beyond the embedding column.
            needed += [c for c in config.filter.meta.root_names() if c not in needed]
        # Id column joins the scan BEFORE filtering/sampling so ``ids`` stays
        # row-aligned with ``db`` (same argument as text_cols above).
        if config.id_col is not None and config.id_col not in needed:
            needed.append(config.id_col)
        # Text columns join the scan BEFORE filtering/sampling (v2.6.0): the
        # uniform predicate application keeps ``texts`` row-aligned with
        # ``db``, and dropping null-text rows keeps text retrieval total.
        if config.text_cols is not None:
            needed += [c for c in config.text_cols if c not in needed]
        if config.time_col is not None and config.time_col not in needed:
            needed.append(config.time_col)

        def build() -> dict[str, pl.LazyFrame]:
            lf = pl.scan_parquet(files)
            if config.filter is not None:
                lf = lf.filter(config.filter)
            if config.time_col is not None:
                if config.t_start is not None:
                    lf = lf.filter(pl.col(config.time_col) >= config.t_start)
                if config.t_end is not None:
                    lf = lf.filter(pl.col(config.time_col) < config.t_end)

            lf = lf.select(needed)
            lf = lf.drop_nulls(needed)
            return {column: lf.select(column) for column in needed}

        frames = load_or_build(
            name=config.name,
            columns=needed,
            build=build,
            manifest={
                "name": config.name,
                "embedding_col": config.embedding_col,
                "filter": repr(config.filter),
                "time_col": config.time_col,
                "t_start": config.t_start,
                "t_end": config.t_end,
                "id_col": config.id_col,
                "text_cols": config.text_cols,
                "needed": needed,
                "source": source_stamp(files),
            },
            # No ``auto_remove`` knob on these configs: reuse the cache
            # whenever the manifest still matches.
            auto_remove=False,
        )
        # Rebuild the working frame from the memory-mapped parts so the
        # tensor/FAISS code below is unchanged; row alignment holds by
        # construction because every part is one column of the same scan.
        df = pl.DataFrame({column: frames[column][column] for column in needed})
        n_corpus = len(df)
        if config.max_rows is not None and n_corpus > config.max_rows:
            df = df.sample(n=config.max_rows, shuffle=True, seed=0)

        # Explode the list<f32> column into one flat numpy buffer instead of
        # ``to_list()``: per-element Python floats cost ~24 B each, so a 1M x 768
        # corpus peaks near 20 GB of boxed objects before the tensor copy, vs
        # ~3 GB for the raw data. from_numpy needs an owned, writable buffer,
        # hence the trailing .copy() (also makes it contiguous).
        n_rows = len(df)
        flat = (
            df[config.embedding_col]
            .list.explode()
            .to_numpy()
            .astype("float32", copy=False)
        )
        db = torch.from_numpy(flat.reshape(n_rows, flat.size // n_rows).copy())
        if config.normalize:
            db = torch.nn.functional.normalize(db, dim=-1)
        self.db: Tensor = db
        # One line carrying the corpus row count (pre-sampling, so silent
        # max_rows subsampling is visible in the startup log) plus the
        # effective t-bounds window when the store config sets one.
        max_rows_note = (
            f" (max_rows={config.max_rows})" if config.max_rows is not None else ""
        )
        window_note = (
            f", window [{config.t_start}, {config.t_end})"
            if config.t_start is not None or config.t_end is not None
            else ""
        )
        logger.info(
            f"{config.name}: vector db {tuple(db.shape)}, {n_corpus} corpus"
            f" rows{max_rows_note}{window_note}"
        )

        self.ids: Tensor | None = None
        if config.id_col is not None:
            self.ids = torch.from_numpy(
                # copy=True: the cached column is backed by a read-only
                # mmap, so the ids buffer must be writable for torch.
                df[config.id_col].to_numpy().astype("int64", copy=True)
            )
            logger.info(
                f"{config.name}: ids {tuple(self.ids.shape)} "
                f"(id_col={config.id_col!r})"
            )

        self.texts: Tensor | None = None
        if config.text_cols is not None:
            assert config.text_max_len is not None  # validator pairing
            self.texts = self._load_texts(
                df, config.text_cols, config.text_max_len, config.pad_token_id
            )
            logger.info(
                f"{config.name}: retrieved text {tuple(self.texts.shape)} "
                f"tokens, pad_token_id={config.pad_token_id}"
            )

        self.dates: Tensor | None = None
        if config.time_col is not None:
            date_col = df[config.time_col]
            if not date_col.dtype.is_temporal():
                raise ValueError(
                    f"{config.name}: time column {config.time_col!r} has "
                    f"non-temporal dtype {date_col.dtype}; expected a Date or "
                    "Datetime column"
                )
            # Polars Date's physical repr is days since the Unix epoch
            # (1970-01-01 -> 0). This is the same unit the token datasets
            # emit for ``TokenBatch.date`` (also epoch days), so store and
            # batch dates compare directly inside the retriever.
            physical = date_col.cast(pl.Date, strict=False).to_physical()
            self.dates = torch.tensor(physical.to_list(), dtype=torch.float32)
        logger.info(f"{config.name}: delta_years={config.delta_years}")

        self.faiss_index = None
        if faiss is not None and _HAS_FAISS:
            index = faiss.IndexFlatIP(db.size(-1))
            index.add(db.numpy())
            self.faiss_index = index
            logger.info(f"{config.name}: FAISS index built")

    def __len__(self) -> int:
        return self.db.size(0)

    @property
    def dim(self) -> int:
        return self.db.size(-1)

    @torch.no_grad()
    def search(self, query: Tensor, top_k: int) -> Tensor:
        """Unfiltered no-grad top-k retrieval. (N, D) or (..., D) -> (..., top_k).

        Recency filtering (``delta_years``) does not happen here: with dates,
        the model's :class:`~models.retrieval_forecast.VectorRetriever` runs
        a masked top-k against its own device-local buffer, which keeps one
        exact code path and avoids faiss-version-dependent search params.
        """
        if self.faiss_index is not None:
            flat = query.detach().reshape(-1, self.dim).cpu().numpy()
            _, idx = self.faiss_index.search(flat, top_k)
            return torch.from_numpy(idx).reshape(*query.shape[:-1], top_k)
        query = query.detach().to(self.db.device)
        scores = query.float() @ self.db.T
        k = min(top_k, scores.size(-1))
        _, idx = torch.topk(scores, k=k, dim=-1)
        return idx

    @staticmethod
    def _load_texts(
        df: pl.DataFrame,
        text_cols: list[str],
        text_max_len: int,
        pad_token_id: int,
    ) -> Tensor:
        """Concatenate token list-columns into an ``(M, text_max_len)`` int32
        tensor (head-truncated, padded with ``pad_token_id``).

        Concat semantics match ``TextTokenDataset`` (``pl.concat_list`` in
        the configured column order). No Python-list materialisation of the
        whole frame: the flat token stream is exploded once and scattered
        into the pre-allocated buffer via a group-wise position (the file's
        own comment warns that per-element boxed floats/lists cost ~24 B
        each, so a large corpus would otherwise peak in object memory).
        """
        n_rows = len(df)
        flat = (
            df.lazy()
            .with_row_index("__row")
            .select(
                pl.concat_list(text_cols).list.head(text_max_len).alias("__tok"),
                pl.col("__row"),
            )
            .explode("__tok")
            .with_columns(
                __pos=pl.int_range(pl.len()).over("__row")
            )
            .collect(engine="streaming")
        )
        rows = flat["__row"].to_numpy().astype("int64", copy=False)
        positions = flat["__pos"].to_numpy().astype("int64", copy=False)
        tokens = flat["__tok"].fill_null(pad_token_id).to_numpy().astype(
            "int32", copy=False
        )
        texts = torch.full(
            (n_rows, text_max_len), pad_token_id, dtype=torch.int32
        )
        keep = (rows < n_rows) & (positions < text_max_len)
        texts[torch.from_numpy(rows[keep]), torch.from_numpy(positions[keep])] = (
            torch.from_numpy(tokens[keep])
        )
        return texts


@component
class RetrievalDataset(TextTokenDataset):
    """Token-id dataset whose examples feed the retrieval-forecast model.

    Behaviour is identical to ``TextTokenDataset`` (concatenated token
    columns, binary threshold target at ``config.theta``, ``TokenBatch``
    output).
    """

    config = TextTokenDatasetConfig


class EmbeddingDatasetConfig(BaseModel):
    """Config for the embedding-column example dataset.

    Serves the training/eval rows themselves as raw precomputed embedding
    vectors (one row per example): the same ``embedding_col``-loading
    machinery as :class:`VectorStoreDataset`, but row-per-example and
    carrying the binary threshold target (same ``theta`` semantics as
    :class:`TextTokenDatasetConfig`), the row id and optional loss weights.
    No token columns, no corpus store semantics, no recency filter -- the
    rows ARE the examples.
    """

    loc: str
    embedding_col: str
    y: str  # scalar target column, thresholded at ``theta`` -> y in {0, 1}
    id_col: str = "id"
    filter: pl.Expr | None = None
    # Optional loss weights, indexed by the binary target (same convention
    # as TextTokenDatasetConfig.weights: weights[y.long()], length 2).
    weights: Tensor | None = None
    theta: float = 0.0
    time_col: str | None = "publication_date"
    t_start: date | None = None
    t_end: date | None = None
    max_rows: int | None = None
    subsample: int | None = None
    name: str
    model_config = ConfigDict(arbitrary_types_allowed=True)


@component
class EmbeddingDataset(Dataset[EmbeddingBatch]):
    """Row-per-example dataset over a precomputed embedding column.

    Loads ``config.embedding_col`` (list-of-floats) for every row passing
    the filter / time window / max_rows / subsample selection, together with
    the thresholded target and the row id, and yields per-item
    :class:`~data.datasets.types.EmbeddingBatch` records
    (collated by :func:`embedding_batch_collate`).

    Rows with a null in ANY loaded column (embedding, target, id, time) are
    dropped, exactly like the token datasets' ``drop_nulls`` -- every batch
    row is total. Loading reuses :class:`VectorStoreDataset`'s
    explode-to-numpy path so large embedding columns do not materialise as
    boxed Python lists.
    """

    config = EmbeddingDatasetConfig

    def __init__(
        self,
        *,
        config: EmbeddingDatasetConfig,
        source: DataSource,
    ) -> None:
        super().__init__()
        self.config = config
        self.source = source
        self.weights = config.weights
        self.theta = config.theta
        self.name = config.name
        self.id_col = config.id_col

        data_path = Path(source.resolve())
        files = list(data_path.glob("*.par*"))
        if not files:
            raise FileNotFoundError(f"No parquet files under {data_path}")

        needed = [config.embedding_col, config.y, config.id_col]
        if config.filter is not None:
            # The predicate may reference columns beyond the loaded ones.
            needed += [
                c for c in config.filter.meta.root_names() if c not in needed
            ]
        if config.time_col is not None and config.time_col not in needed:
            needed.append(config.time_col)

        def build() -> dict[str, pl.LazyFrame]:
            lf = pl.scan_parquet(files).select(needed).drop_nulls(needed)
            if config.filter is not None:
                lf = lf.filter(config.filter)
            if config.time_col is not None:
                if config.t_start is not None:
                    lf = lf.filter(pl.col(config.time_col) >= config.t_start)
                if config.t_end is not None:
                    lf = lf.filter(pl.col(config.time_col) < config.t_end)

            if config.subsample is not None:
                logger.info(f"{config.name}: taking {config.subsample} subsamples")
                lf = (
                    lf.collect(engine="streaming")
                    .sample(n=config.subsample, seed=0)
                    .lazy()
                )
            return {column: lf.select(column) for column in needed}

        frames = load_or_build(
            name=config.name,
            columns=needed,
            build=build,
            manifest={
                "name": config.name,
                "embedding_col": config.embedding_col,
                "y": config.y,
                "id_col": config.id_col,
                "filter": repr(config.filter),
                "subsample": config.subsample,
                "time_col": config.time_col,
                "t_start": config.t_start,
                "t_end": config.t_end,
                "needed": needed,
                "source": source_stamp(files),
            },
            # No ``auto_remove`` knob on these configs: reuse the cache
            # whenever the manifest still matches.
            auto_remove=False,
        )
        # Rebuild the working frame from the memory-mapped parts; row
        # alignment holds by construction (one column per part, same scan).
        df = pl.DataFrame({column: frames[column][column] for column in needed})
        n_rows = len(df)
        if n_rows == 0:
            raise ValueError(
                f"{config.name}: no rows after filter/window (embedding "
                "column, y, id and time columns all null-dropped); an empty "
                "example set cannot form a dataset"
            )
        if config.max_rows is not None and n_rows > config.max_rows:
            df = df.sample(n=config.max_rows, shuffle=True, seed=0)
            n_rows = len(df)

        # Same explode-to-numpy trick as VectorStoreDataset: per-element
        # boxed floats cost ~24 B each, so ``to_list()`` would blow up on
        # large embedding columns.
        flat = (
            df[config.embedding_col]
            .list.explode()
            .to_numpy()
            .astype("float32", copy=False)
        )
        self.emb: Tensor = torch.from_numpy(
            flat.reshape(n_rows, flat.size // n_rows).copy()
        )
        self.ids: Tensor = torch.from_numpy(
            # copy=True: the cached column is backed by a read-only mmap, so
            # the ids buffer must be writable for torch.
            df[config.id_col].to_numpy().astype("int64", copy=True)
        )
        raw_y = torch.tensor(
            df[config.y].to_numpy().astype("float32", copy=True)
        )
        self.y: Tensor = (raw_y > config.theta).float().unsqueeze(1)
        logger.info(
            f"{config.name}: loaded {n_rows} embedding rows, dim "
            f"{self.emb.size(-1)}, positives {float(self.y.mean()):.3f}"
        )

    def with_window(
        self,
        *,
        t_start: date | None = None,
        t_end: date | None = None,
    ) -> "EmbeddingDataset":
        """Return a new dataset over the same source with updated time bounds."""
        new_config = self.config.model_copy(
            update={"t_start": t_start, "t_end": t_end}
        )
        return EmbeddingDataset(config=new_config, source=self.source)

    def __len__(self) -> int:
        return self.emb.size(0)

    def __getitem__(self, idx: int) -> EmbeddingBatch:
        weight: Tensor | None = None
        if self.weights is not None:
            weight = torch.tensor(
                self.weights[self.y[idx].long()].item(), dtype=torch.float32
            )
        return EmbeddingBatch(
            id=self.ids[idx],
            emb=self.emb[idx],
            y=self.y[idx],
            weight=weight,
        )


def embedding_batch_collate(batches: list[EmbeddingBatch]) -> EmbeddingBatch:
    """Collate a list of per-item ``EmbeddingBatch`` into a single batch.

    ``default_collate`` cannot stack a ``None`` weight field, so (as in
    :func:`token_batch_collate`) ``weight`` stays ``None`` when the dataset
    emits none, else stacks into ``(B,)``.
    """
    weight: Tensor | None = batches[0].weight
    if weight is not None:
        weight = default_collate([b.weight for b in batches])  # type: ignore[arg-type]
    return EmbeddingBatch(
        id=default_collate([b.id for b in batches]),  # type: ignore[arg-type]
        emb=default_collate([b.emb for b in batches]),  # type: ignore[arg-type]
        y=default_collate([b.y for b in batches]),  # type: ignore[arg-type]
        weight=weight,
    )
