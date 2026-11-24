"""Embedded-sequence dataset for classification from pre-embedded sequences.

Unlike :class:`~data.datasets.text_token_dataset.TextTokenDataset` this
dataset loads a column of already embedded token vectors (a list of fixed
``D``-dim float vectors per row) and yields an
:class:`~data.datasets.types.EmbeddedSequenceBatch` carrying a ``(T, D)``
float sequence and its padding mask. It is the data half of the
"no embedding table" pair whose model half is
:class:`~models.embedded_transformer_class.EmbeddedTransformerClass`.

The target column is treated as a scalar count/score and thresholded at
``config.theta`` for binary classification, exactly like ``TextTokenDataset``.
Because there are no token ids there is no ``pad_token_id``; padding is a
zero vector and the mask marks the real positions.
"""

from __future__ import annotations

import random
from datetime import date
from logging import getLogger
from pathlib import Path
from typing import Self, override

import polars as pl
import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor
from torch.utils.data import (  # type: ignore[reportUnknownVariableType]
    Dataset,
    default_collate,
)

from data.datasets.ipc_cache import load_or_build, source_stamp
from data.datasets.presence import assert_dataset_present
from data.datasets.tensor_extract import tensor_extractor
from data.datasets.truncation import TruncateMethod, apply_truncation_policy
from data.datasets.types import EmbeddedSequenceBatch
from data.sources import DataSource
from utils import component
from utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)


class EmbeddedSequenceDatasetConfig(BaseModel):
    loc: str
    x: list[str]
    y: list[str]
    id_col: str = "id"
    meta_cols: list[str] = []
    filter: pl.Expr | None = None
    weights: Tensor | None = None
    max_len: int
    embed_dim: int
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
    model_config = ConfigDict(arbitrary_types_allowed=True)


@component
class EmbeddedSequenceDataset(Dataset[EmbeddedSequenceBatch]):
    """Dataset of pre-embedded ``(T, D)`` sequences with a binary target.

    Expects the parquet source to hold an embedded-sequence column (a list of
    ``D``-dim float lists per row), e.g. ``abstract_embedding`` produced by a
    preprocess embed step. Each item is padded/truncated to ``max_len`` and
    masked; the model performs no embedding lookup.
    """

    config = EmbeddedSequenceDatasetConfig

    def __init__(
        self,
        *,
        config: EmbeddedSequenceDatasetConfig,
        source: DataSource,
    ) -> None:
        super().__init__()
        if len(config.x) != 1:
            raise ValueError(
                f"{config.name}: EmbeddedSequenceDataset expects exactly one "
                f"embedded-sequence column in x, got {config.x!r}"
            )
        if len(config.y) != 1:
            raise ValueError(
                f"{config.name}: EmbeddedSequenceDataset expects exactly one "
                f"target column in y, got {config.y!r}"
            )
        self.config = config
        self.source = source
        self.data_path = assert_dataset_present(source, config.name)
        self.x_col = config.x[0]
        self.y_col = config.y[0]
        self.embed_dim = config.embed_dim
        self.max_len = config.max_len
        self.pad = config.pad
        self.truncate = config.truncate
        self.truncate_method = config.truncate_method
        self.name = config.name
        self.return_id = config.return_id
        self.id_col = config.id_col
        self.time_col = config.time_col
        self.subsample = config.subsample
        self.weights = config.weights
        self.theta = config.theta

        # Sorted so the concatenated row order (and the subsample slice) is
        # reproducible; filesystem glob order is not guaranteed.
        files = sorted(Path(self.data_path).glob("*.par*"))

        # Stem -> source column for each cached ``.ipc`` file (same layout as
        # TextTokenDataset).
        parts: dict[str, str] = {"x": self.x_col, "y": self.y_col}
        if self.return_id:
            parts["id"] = self.id_col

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

            # Drop rows whose embedded sequence exceeds max_len when the policy
            # says so; otherwise log and truncate per item in __getitem__.
            lf = apply_truncation_policy(
                lf,
                name=self.name,
                limits={self.x_col: self.max_len},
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
                "source": source_stamp(files),
            },
            auto_remove=config.auto_remove,
        )
        self.df_x = frames["x"]
        self.df_y = frames["y"]
        self.df_id: pl.DataFrame | None = frames.get("id")

        # Row-value -> tensor extractors are chosen from the cached lazy
        # schema once, so __getitem__ can wrap binary/text/sequence columns
        # with the same call.
        self.as_tensor = tensor_extractor(
            self.df_x.lazy().collect_schema()[self.x_col]
        )
        self.as_tensor_y = tensor_extractor(
            self.df_y.lazy().collect_schema()[self.y_col]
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
    def __getitem__(self, idx: int) -> EmbeddedSequenceBatch:
        seq = self.df_x.row(idx)[0]
        if seq is None:
            raise ValueError(
                f"{self.name}: null {self.x_col} at row {idx}; the dataset "
                "drop_nulls pass should have removed it"
            )

        x = self.as_tensor(seq)
        if x.dim() == 1:
            # A single pooled embedding is a length-1 sequence.
            x = x.unsqueeze(0)
        if x.dim() != 2:
            raise ValueError(
                f"{self.name}: expected a (T, D) embedded sequence at row "
                f"{idx}, got shape {tuple(x.shape)}"
            )
        if x.size(-1) != self.embed_dim:
            raise ValueError(
                f"{self.name}: embedded dim {x.size(-1)} at row {idx} does not "
                f"match embed_dim {self.embed_dim}"
            )

        if x.size(0) > self.max_len:
            if not self.truncate:
                raise ValueError(
                    f"{self.name}: sequence length {x.size(0)} exceeds "
                    f"max_len {self.max_len} at row {idx} and truncate=False"
                )
            ind = 0
            if self.truncate_method == "random":
                ind = random.randint(0, x.size(0) - self.max_len)
            x = x[ind : self.max_len + ind]

        real = min(x.size(0), self.max_len)
        x_out = x.new_zeros((self.max_len, self.embed_dim))
        mask = torch.zeros(self.max_len, dtype=torch.bool)
        x_out[:real] = x[:real]
        mask[:real] = True

        y_raw = self.as_tensor_y(self.df_y.row(idx)[0])
        y = (y_raw > self.theta).float().reshape(1)

        id_out = torch.tensor(float("nan"))
        if self.return_id:
            assert self.df_id is not None  # cached when return_id
            assert self.as_tensor_id is not None  # set when df_id is cached
            id_out = self.as_tensor_id(self.df_id.row(idx)[0])

        weight: Tensor | None = None
        if self.weights is not None:
            weight = torch.tensor(
                self.weights[y.long()].item(), dtype=torch.float32
            )

        return EmbeddedSequenceBatch(
            id=id_out,
            x=x_out,
            y=y,
            mask=mask,
            weight=weight,
        )


def embedded_sequence_batch_collate(
    batches: list[EmbeddedSequenceBatch],
) -> EmbeddedSequenceBatch:
    """Collate per-item ``EmbeddedSequenceBatch`` records into a batch.

    Needed because ``default_collate`` cannot stack a ``None`` weight field.
    """
    weight: Tensor | None = batches[0].weight
    if weight is not None:
        weight = default_collate([b.weight for b in batches])  # type: ignore[arg-type]

    return EmbeddedSequenceBatch(
        id=default_collate([b.id for b in batches]),  # type: ignore[arg-type]
        x=default_collate([b.x for b in batches]),  # type: ignore[arg-type]
        y=default_collate([b.y for b in batches]),  # type: ignore[arg-type]
        mask=default_collate([b.mask for b in batches]),  # type: ignore[arg-type]
        weight=weight,
    )
