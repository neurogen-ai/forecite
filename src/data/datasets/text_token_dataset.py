"""Simple token-id text dataset for plain sequence classification.

Unlike ``GraphDataset`` this dataset does **not** build a citation-graph
neighbourhood; it only concatenates the requested token columns (e.g.
``title abstract_tokens``) and returns a ``TokenBatch`` suitable for
``TransformerClass`` and the binary classification strategy.
"""

from __future__ import annotations

from datetime import date, datetime
from logging import getLogger
from pathlib import Path
from typing import Self, override

import polars as pl
import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict
from torch import Tensor
from torch.utils.data import Dataset, default_collate  # type: ignore[reportUnknownVariableType]

from data.datasets.ipc_cache import load_or_build, source_stamp
from data.datasets.presence import assert_dataset_present
from data.datasets.tensor_extract import tensor_extractor
from data.datasets.truncation import TruncateMethod, apply_truncation_policy
from data.datasets.types import TokenBatch
from data.sources import DataSource
from utils import component
from utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)


class TextTokenDatasetConfig(BaseModel):
    loc: str
    x: list[str]
    y: list[str]
    id_col: str = "id"
    meta_cols: list[str] = []
    filter: pl.Expr | None = None
    weights: Tensor | None = None
    max_len: int
    pad_token_id: int
    pad: bool = True
    truncate: bool = True
    truncate_method: TruncateMethod = "truncate"
    name: str
    auto_remove: bool = True
    time_col: str | None = "publication_date"
    t_start: date | None = None
    t_end: date | None = None
    return_id: bool = True
    subsample: int | None = None
    theta: float = 0.0
    return_date: bool = False
    model_config = ConfigDict(arbitrary_types_allowed=True)


@component
class TextTokenDataset(Dataset[TokenBatch]):
    """Token-id dataset for text classification.

    Assumes the parquet source already contains tokenised list columns
    (e.g. ``title abstract_tokens`` produced by the preprocess tokenise step).
    The target column is treated as a scalar count and thresholded at
    ``config.theta`` for binary classification.
    """

    config = TextTokenDatasetConfig

    def __init__(
        self,
        *,
        config: TextTokenDatasetConfig,
        source: DataSource,
    ) -> None:
        super().__init__()
        self.config = config
        self.source = source
        self.data_path = assert_dataset_present(source, config.name)
        self.max_len = config.max_len
        self.pad_value = config.pad_token_id
        self.pad = config.pad
        self.truncate = config.truncate
        self.name = config.name
        self.return_id = config.return_id
        self.id_col = config.id_col
        self.return_date = config.return_date
        self.time_col = config.time_col
        if self.return_date and config.time_col is None:
            raise ValueError(
                f"{config.name}: return_date=True requires time_col to be set"
            )
        self.subsample = config.subsample
        self.weights = config.weights
        self.theta = config.theta

        # Sorted so the concatenated row order (and the subsample slice) is
        # reproducible; filesystem glob order is not guaranteed.
        files = sorted(Path(self.data_path).glob("*.par*"))

        # Stem -> source column for each cached ``.ipc`` file. The target is
        # always "y"/"x" (``concat_list`` output names); the id and date
        # parts keep their configured column names. ``__getitem__`` indexes
        # the cached frames by position, so stems and column names may differ.
        parts: dict[str, str] = {"x": "x", "y": "y"}
        if self.return_id:
            parts["id"] = self.id_col
        if self.return_date:
            assert self.time_col is not None  # validated above
            parts["date"] = self.time_col

        def build() -> dict[str, pl.LazyFrame]:
            columns = list(
                set(
                    config.x
                    + config.y
                    + config.meta_cols
                    + ([config.id_col] if config.return_id else [])
                )
            )
            if config.time_col:
                columns.append(config.time_col)

            lf: pl.LazyFrame = pl.scan_parquet(files).select(columns)

            lf = lf.drop_nulls(columns)

            if config.filter is not None:
                lf = lf.filter(config.filter)

            if config.t_start is not None and config.time_col:
                lf = lf.filter(pl.col(config.time_col) >= config.t_start)
            if config.t_end is not None and config.time_col:
                lf = lf.filter(pl.col(config.time_col) < config.t_end)

            # The time column stays in the frame when return_date is set, so
            # __getitem__ can emit per-example publication dates for retrieval
            # models that filter their vector search by date (delta filter).
            if config.time_col and not self.return_date:
                lf = lf.drop(config.time_col)
            if config.meta_cols:
                lf = lf.drop(config.meta_cols)

            lf = lf.with_columns(
                x=pl.concat_list(config.x),
                y=pl.concat_list(config.y),
            )

            lf = apply_truncation_policy(
                lf,
                name=self.name,
                limits={
                    "x": self.max_len
                },
                truncate=self.truncate,
                method=config.truncate_method,
            )

            if self.subsample is not None:
                logger.info(f"{self.name}: taking {self.subsample} subsamples")
                lf = lf.slice(0, self.subsample)

            return {stem: lf.select(column) for stem, column in parts.items()}

        frames = load_or_build(
            name=self.name,
            columns=list(parts),
            build=build,
            manifest={
                "name": self.name,
                "t_start": config.t_start,
                "t_end": config.t_end,
                "filter": repr(config.filter),
                "subsample": config.subsample,
                "x": list(config.x),
                "y": list(config.y),
                "id_col": config.id_col,
                "time_col": config.time_col,
                "meta_cols": list(config.meta_cols),
                "max_len": config.max_len,
                "truncate": config.truncate,
                "truncate_method": config.truncate_method,
                "return_id": config.return_id,
                "return_date": config.return_date,
                "source": source_stamp(files),
            },
            auto_remove=config.auto_remove,
        )
        self.df_x = frames["x"]
        self.df_y = frames["y"]
        self.df_id: pl.DataFrame | None = frames.get("id")
        self.df_date: pl.DataFrame | None = frames.get("date")

        # Row-value -> tensor extractors are chosen from the cached lazy
        # schema once, so __getitem__ can wrap binary/text/sequence columns
        # with the same call.
        self.as_tensor = tensor_extractor(
            self.df_x.lazy().collect_schema()["x"]
        )
        self.as_tensor_y = tensor_extractor(
            self.df_y.lazy().collect_schema()["y"]
        )
        self.as_tensor_id = (
            tensor_extractor(
                self.df_id.lazy().collect_schema()[self.id_col]
            )
            if self.df_id is not None
            else None
        )
        logger.info(f"{self.name}: loaded {len(self.df_x)} rows")

    def with_window(
        self,
        *,
        t_start: date | None = None,
        t_end: date | None = None,
    ) -> Self:
        """Return a new dataset over the same source with updated time bounds."""
        new_config = self.config.model_copy(
            update={"t_start": t_start, "t_end": t_end}
        )
        return type(self)(config=new_config, source=self.source)

    def __len__(self) -> int:
        return len(self.df_x)

    @override
    def __getitem__(self, idx: int) -> TokenBatch:
        x: Tensor = self.as_tensor(self.df_x.row(idx)[0])
        y_raw: Tensor = self.as_tensor_y(self.df_y.row(idx)[0])
        y_raw = y_raw.flatten()
        y = (y_raw > self.theta).float()

        if self.pad and x.size(0) < self.max_len:
            x = nn.functional.pad(
                x, (0, self.max_len - x.size(0)), value=self.pad_value
            )

        if self.truncate and x.size(0) > self.max_len:
            x = x[: self.max_len]

        # Plain (T,) key-padding mask; collated to (B, T). Attention layers
        # broadcast to head shape themselves (plan 1.4.1).
        mask = (x != self.pad_value).bool()

        id_out = torch.tensor(float("nan"))
        if self.return_id:
            assert self.df_id is not None  # cached when return_id
            assert self.as_tensor_id is not None  # set when df_id is cached
            id_out = self.as_tensor_id(self.df_id.row(idx)[0])

        date_out: Tensor | None = None
        if self.return_date:
            assert self.time_col is not None  # validated in __init__
            assert self.df_date is not None  # cached when return_date
            raw_date = self.df_date.row(idx)[0]
            if raw_date is None:
                raise ValueError(
                    f"{self.name}: null {self.time_col} at row {idx}; "
                    "return_date=True requires a publication date"
                )
            # Polars Date rows arrive as python ``date`` (Datetime as
            # ``datetime``). Emit days since the Unix epoch so the unit
            # matches the vector store's date encoding exactly.
            if isinstance(raw_date, datetime):
                raw_date = raw_date.date()
            date_out = torch.tensor(
                float((raw_date - date(1970, 1, 1)).days), dtype=torch.float32
            )

        # Optional weights (sub-plan 1.4.6): None when the dataset has no
        # weights configured, a scalar ``(B,)``-collated tensor otherwise.
        weight: Tensor | None = None
        if self.weights is not None:
            weight = torch.tensor(
                self.weights[y.long()].item(), dtype=torch.float32
            )

        return TokenBatch(
            id=id_out,
            x=x,
            y=y,
            mask=mask,
            weight=weight,
            date=date_out,
        )


def token_batch_collate(batches: list[TokenBatch]) -> TokenBatch:
    """Collate a list of per-item ``TokenBatch`` into a single batch.

    Needed because ``default_collate`` cannot stack a ``None`` weight field.
    Tensor fields use the default collator; ``weight`` stays ``None`` when the
    dataset emits none, else stacks into ``(B,)``.
    """
    weight: Tensor | None = batches[0].weight
    if weight is not None:
        weight = default_collate([b.weight for b in batches])  # type: ignore[arg-type]

    date_field: Tensor | None = batches[0].date
    if date_field is not None:
        date_field = default_collate([b.date for b in batches])  # type: ignore[arg-type]

    return TokenBatch(
        id=default_collate([b.id for b in batches]),  # type: ignore[arg-type]
        x=default_collate([b.x for b in batches]),  # type: ignore[arg-type]
        y=default_collate([b.y for b in batches]),  # type: ignore[arg-type]
        mask=default_collate([b.mask for b in batches]),  # type: ignore[arg-type]
        weight=weight,
        date=date_field,
    )
