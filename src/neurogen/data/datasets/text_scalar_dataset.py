"""Token-id text dataset for scalar-target (classification) training.

The sibling of :class:`~data.datasets.text_sequence_dataset.TextSequenceDataset`:
it concatenates the requested token columns and returns a ``TokenBatch`` whose
``y`` comes from one or more target columns instead of an offset view of ``x``.
Pair it with ``ClassificationStrategy``.

A single string ``y`` names one target column. A list of strings names several
columns whose values are concatenated into one list-valued target with
``pl.concat_list`` before the frame is cached. The cached target is turned into
the batch ``y`` by a per-row ``formatter`` supplied at construction time, so
the dataset stays agnostic to binary/regression/multi-class encodings. The
formatter runs inside ``__getitem__`` and never shapes the cached frame, so it
is a constructor argument rather than a config field.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Sequence
from datetime import date
from logging import getLogger
from pathlib import Path
from typing import Any, Self, override

import polars as pl
import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, model_validator
from torch import Tensor
from torch.utils.data import (  # type: ignore[reportUnknownVariableType]
    Dataset,
)

from neurogen.data.datasets.ipc_cache import (
    POST_CACHE_FIELDS,
    config_manifest,
    load_or_build,
    source_stamp,
)
from neurogen.data.datasets.presence import assert_dataset_present
from neurogen.data.datasets.tensor_extract import tensor_extractor
from neurogen.data.datasets.text_sequence_dataset import (
    validate_special_token_dtype,
)
from neurogen.data.datasets.truncation import (
    TruncateMethod,
    apply_min_len,
    apply_truncation_policy,
    random_truncation_offset,
)
from neurogen.data.datasets.types import TokenBatch
from neurogen.data.formaters.base import Formater
from neurogen.data.formaters.scalar import (
    ThresholdTargetFormater,
    cast_target,
)
from neurogen.data.sources import DataSource, get_source_identity
from neurogen.data.tokenisers import load_tokenizer
from neurogen.utils import component
from neurogen.utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)


class TextScalarDatasetConfig(BaseModel):
    loc: str
    x: list[str]
    y: str | list[str]
    id_col: str = "id"
    meta_cols: list[str] = []
    filter: pl.Expr | None = None
    max_len: int
    pad_token_id: int
    add_special_tokens: bool = False
    tokenizer_name: str | None = None
    pad: bool = True
    truncate: bool = True
    truncate_method: TruncateMethod = "truncate"
    min_len: int = 2
    name: str
    auto_remove: bool = False
    silent: bool = False
    time_col: str | None = "publication_date"
    t_start: date | None = None
    t_end: date | None = None
    return_id: bool = True
    subsample: int | None = None
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    @model_validator(mode="after")
    def _require_tokenizer_name_for_specials(self) -> Self:
        """Fail at config construction when BOS/EOS have no tokeniser to come from.

        Mirrors the guard in ``TextSequenceDatasetConfig``, but for the scalar
        target dataset: a misspelled/omitted ``tokenizer_name`` fails while
        the config is built rather than during the dataset build.
        ``add_special_tokens`` on its own cannot resolve BOS/EOS ids.
        """
        if self.add_special_tokens and self.tokenizer_name is None:
            raise ValueError(
                f"{self.name}: add_special_tokens=True requires tokenizer_name "
                "to resolve the BOS/EOS ids"
            )
        return self

    @model_validator(mode="after")
    def _require_target_columns(self) -> Self:
        """Reject an empty target list before the cache build starts."""
        if isinstance(self.y, list) and not self.y:
            raise ValueError(f"{self.name}: y must name at least one target column")
        return self


def _target_columns(y: str | list[str]) -> list[str]:
    """Return ``y`` as the list of source columns it names."""
    return [y] if isinstance(y, str) else list(y)


CACHE_EXCLUDE: frozenset[str] = POST_CACHE_FIELDS | {
    "truncate",
    "truncate_method",
    "silent",
    "max_len",
    "offset",
}


def cache_manifest(
    config: TextScalarDatasetConfig,
    *,
    name: str,
    dataset_class: str,
    source: list[list[Any]],
) -> dict[str, Any]:
    """IPC manifest for :class:`TextScalarDataset`.

    ``truncate`` and ``truncate_method`` are excluded because only ``"drop"``
    changes the cached frame: ``"truncate"`` and ``"random"`` keep every row
    and truncate per item in ``__getitem__``. ``silent`` is a logging flag and
    never shapes data. ``max_len`` is applied per item in ``__getitem__`` and
    no longer invalidates the cache; the one exception is ``method="drop"``,
    which filters rows during the build, so the effective limit is recorded
    as ``drop_max_len`` only in that case (otherwise a changed ``max_len``
    would serve a frame dropped at the old limit). ``offset`` does not exist
    on this config and is harmless. ``pad``/``pad_token_id`` are already
    excluded by ``POST_CACHE_FIELDS``, so the ``pad=False`` copy also matches.
    ``y`` is included (it selects or concatenates the cached target columns).
    """
    drop_over_length = bool(config.truncate and config.truncate_method == "drop")
    return config_manifest(
        config,
        exclude=CACHE_EXCLUDE,
        extra={
            "name": name,
            "dataset_class": dataset_class,
            "source": source,
            "drop_over_length": drop_over_length,
            "drop_max_len": config.max_len if drop_over_length else None,
        },
    )


@component
class TextScalarDataset(Dataset[TokenBatch]):
    """Token-id dataset for scalar-target text training.

    Assumes the parquet source already contains tokenised list columns
    (e.g. ``title abstract_tokens`` produced by the preprocess tokenise step)
    and one or more target columns (``config.y``). A list ``y`` is cached as a
    single list-valued target column. Each item's target value or values are
    passed through ``formatter`` before they become the batch ``y``. The
    default ``cast_target`` returns the raw values as a tensor: a scalar stays
    0-d and a list keeps its length, so collation gives ``(B,)`` or ``(B, K)``.
    Pass ``thresholds`` as a convenience for
    :class:`ThresholdTargetFormater`, which emits one ``long`` class index per
    target value. Pair it with ``ClassificationStrategy``.
    """

    config = TextScalarDatasetConfig

    def __init__(
        self,
        *,
        config: TextScalarDatasetConfig,
        source: DataSource,
        trunc_seed: int = 0,
        formatter: Formater[Any, Tensor] = cast_target,
        thresholds: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.source = source
        self.trunc_seed = trunc_seed
        if thresholds is not None:
            if formatter is not cast_target:
                raise ValueError(
                    f"{config.name}: pass either formatter or thresholds, not both"
                )
            formatter = ThresholdTargetFormater(thresholds=thresholds)
        self.formatter = formatter
        # Shared with persistent DataLoader workers so each virtual epoch
        # varies the derived truncation offset without worker RNG capture.
        self.epoch_counter = multiprocessing.Value("i", 0)
        self.data_path = assert_dataset_present(source, config.name)
        self.max_len = config.max_len
        if config.min_len > config.max_len:
            raise ValueError(
                f"{config.name}: min_len ({config.min_len}) must be "
                f"<= max_len ({config.max_len})"
            )
        self.min_len = config.min_len
        self.pad_value = config.pad_token_id
        self.pad = config.pad
        self.truncate = config.truncate
        self.truncate_method = config.truncate_method
        self.name = config.name
        self.return_id = config.return_id
        self.id_col = config.id_col
        self.subsample = config.subsample

        self.add_special_tokens = config.add_special_tokens
        self.bos_id: int | None = None
        self.eos_id: int | None = None
        if config.add_special_tokens:
            if config.tokenizer_name is None:
                raise ValueError(
                    f"{config.name}: add_special_tokens=True requires "
                    "tokenizer_name to resolve the BOS/EOS ids"
                )
            tokenizer = load_tokenizer(config.tokenizer_name)
            if tokenizer.bos_token_id is None or tokenizer.eos_token_id is None:
                raise ValueError(
                    f"{config.name}: tokeniser {config.tokenizer_name!r} has no "
                    "BOS/EOS token; add_special_tokens=True requires both"
                )
            self.bos_id = tokenizer.bos_token_id
            self.eos_id = tokenizer.eos_token_id

        # Sorted so the concatenated row order (and the subsample slice) is
        # reproducible; filesystem glob order is not guaranteed. Recursive so
        # an S3 prefix staged with nested keys is read in full.
        files = sorted(Path(self.data_path).rglob("*.par*"))

        # Stem -> source column for each cached ``.ipc`` file. A single target
        # keeps its configured name; a list target is cached under ``y``.
        # ``__getitem__`` reads it positionally from ``df_y``, so only the stem
        # has to stay ``y``.
        target_columns = _target_columns(config.y)
        parts: dict[str, str] = {
            "x": "x",
            "y": "y" if isinstance(config.y, list) else config.y,
        }
        if self.return_id:
            parts["id"] = self.id_col

        def build() -> dict[str, pl.LazyFrame]:
            columns = list(
                dict.fromkeys(
                    config.x
                    + config.meta_cols
                    + target_columns
                    + ([config.id_col] if config.return_id else [])
                    + ([config.time_col] if config.time_col else [])
                )
            )

            lf: pl.LazyFrame = pl.scan_parquet(files).select(columns)

            lf = lf.drop_nulls(columns)

            if config.filter is not None:
                lf = lf.filter(config.filter)

            if config.t_start is not None and config.time_col:
                lf = lf.filter(pl.col(config.time_col) >= config.t_start)
            if config.t_end is not None and config.time_col:
                lf = lf.filter(pl.col(config.time_col) < config.t_end)

            # Build the cached x and y columns before dropping time/meta
            # columns, so a list target that includes a time or meta column is
            # still available to concat. Both expressions read the source frame,
            # so an x or y column named like another target cannot shadow it.
            cached_columns: dict[str, pl.Expr] = {
                "x": pl.concat_list(config.x),
            }
            if isinstance(config.y, list):
                cached_columns["y"] = pl.concat_list(target_columns)
            lf = lf.with_columns(**cached_columns)

            # The scalar target has no per-example publication date output, so
            # the time column is only a filter input and never cached.
            if config.time_col:
                lf = lf.drop(config.time_col)
            if config.meta_cols:
                lf = lf.drop(list(set(config.meta_cols) - set(config.x)))

            lf = apply_min_len(
                lf,
                name=self.name,
                col="x",
                min_len=self.min_len,
                silent=config.silent,
            )

            lf = apply_truncation_policy(
                lf,
                name=self.name,
                limits={"x": self.max_len},
                truncate=self.truncate,
                method=config.truncate_method,
                silent=config.silent,
            )

            if self.subsample is not None:
                if not config.silent:
                    logger.info(f"{self.name}: taking {self.subsample} subsamples")
                lf = lf.slice(0, self.subsample)

            return {stem: lf.select(column) for stem, column in parts.items()}

        frames = load_or_build(
            name=self.name,
            columns=list(parts),
            build=build,
            manifest=cache_manifest(
                config,
                name=self.name,
                dataset_class=type(self).__name__,
                source=source_stamp(
                    files, remote_identity=get_source_identity(source)
                ),
            ),
            auto_remove=config.auto_remove,
            silent=config.silent,
        )
        self.df_x = frames["x"]
        self.df_y = frames["y"]
        self.df_id: pl.DataFrame | None = frames.get("id")

        # Row-value -> tensor extractors are chosen from the cached lazy
        # schema once, so __getitem__ can wrap binary/text/sequence columns
        # with the same call.
        x_dtype = self.df_x.lazy().collect_schema()["x"]
        validate_special_token_dtype(
            x_dtype,
            add_special_tokens=config.add_special_tokens,
            name=config.name,
        )
        self.as_tensor = tensor_extractor(x_dtype)
        self.as_tensor_id = (
            tensor_extractor(self.df_id.lazy().collect_schema()[self.id_col])
            if self.df_id is not None
            else None
        )
        if not config.silent:
            logger.info(f"{self.name}: loaded {len(self.df_x)} rows")

    def with_window(
        self,
        *,
        t_start: date | None = None,
        t_end: date | None = None,
    ) -> Self:
        """Return a new dataset over the same source with updated time bounds."""
        new_config = self.config.model_copy(update={"t_start": t_start, "t_end": t_end})
        return type(self)(
            config=new_config,
            source=self.source,
            trunc_seed=self.trunc_seed,
            formatter=self.formatter,
        )

    def with_config(self, **updates: Any) -> Self:
        """New dataset over the same source with config fields replaced.

        The IPC cache is keyed on the manifest, so a copy that only changes
        post-cache fields (``pad``, ``truncate``, ``silent``) reuses the
        original cache instead of rebuilding it. The formatter is forwarded so
        a post-cache target-formatting change survives the copy.
        """
        return type(self)(
            config=self.config.model_copy(update=updates),
            source=self.source,
            trunc_seed=self.trunc_seed,
            formatter=self.formatter,
        )

    def __len__(self) -> int:
        return len(self.df_x)

    def set_epoch(self, epoch: int) -> None:
        """Record the virtual epoch workers use for truncation offsets.

        ``epoch_counter`` is a shared ``multiprocessing.Value`` inherited by
        persistent DataLoader workers, so updating it here is visible to them.
        """
        self.epoch_counter.value = epoch

    @override
    def __getitem__(self, idx: int) -> TokenBatch:
        # ``tensor_extractor`` returns a uint8 tensor for byte-encoded columns;
        # the embedding lookup needs an integer type, so normalise every
        # source to ``long``.
        x: Tensor = self.as_tensor(self.df_x.row(idx)[0]).long()

        if self.add_special_tokens:
            assert self.bos_id is not None and self.eos_id is not None
            x = torch.cat(
                [
                    x.new_full((1,), self.bos_id),
                    x,
                    x.new_full((1,), self.eos_id),
                ]
            )

        # Truncation happens on the unpadded source. The scalar target is a
        # separate column, so there is no offset window to align here.
        ind: int = 0
        if self.truncate and x.size(0) > self.max_len:
            if self.truncate_method == "random":
                ind = random_truncation_offset(
                    seed=self.trunc_seed,
                    epoch=self.epoch_counter.value,
                    index=idx,
                    length=x.size(0),
                    max_len=self.max_len,
                    offset=0,
                    min_len=self.min_len,
                )
            x = x[ind : self.max_len + ind]

        if self.pad and x.size(0) < self.max_len:
            x = nn.functional.pad(
                x, (0, self.max_len - x.size(0)), value=self.pad_value
            )

        mask = (x != self.pad_value).bool()

        id_out = torch.tensor(float("nan"))
        if self.return_id:
            assert self.df_id is not None  # cached when return_id
            assert self.as_tensor_id is not None  # set when df_id is cached
            id_out = self.as_tensor_id(self.df_id.row(idx)[0])

        # The raw target value or values are formatted into the batch y. The
        # formatter owns dtype and shape.
        y: Tensor = self.formatter(self.df_y.row(idx)[0])

        return TokenBatch(
            id=id_out,
            x=x,
            y=y,
            mask=mask,
            weight=None,
            date=None,
        )
