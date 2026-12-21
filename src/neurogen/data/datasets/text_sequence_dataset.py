"""Token-id text dataset for sequence-to-sequence (autoencoding) training.

Unlike ``GraphDataset`` this dataset does **not** build a citation-graph
neighbourhood; it concatenates the requested token columns (e.g.
``title abstract_tokens``) and returns a ``TextSequenceBatch`` whose target is
the input window shifted by ``offset`` tokens. Pair it with
``TextSequenceStrategy``.
"""

from __future__ import annotations

import multiprocessing
from dataclasses import dataclass
from datetime import date
from logging import getLogger
from pathlib import Path
from typing import Any, Literal, Self, override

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
from neurogen.data.datasets.truncation import (
    TruncateMethod,
    apply_min_len,
    apply_truncation_policy,
    random_truncation_offset,
)
from neurogen.data.datasets.types import TextSequenceBatch
from neurogen.data.sources import DataSource, get_source_identity
from neurogen.data.tokenisers import (
    BYTE_VOCAB_SIZE,
    TOKENIZER_NAME,
    is_builtin_tokenizer,
    load_tokenizer,
)
from neurogen.data.tokenisers.ref import parse_tokeniser_ref
from neurogen.utils import component
from neurogen.utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)


def _require_single_byte_column(
    *, name: str, x: list[str], byte_align: str
) -> None:
    """Reject multi-column byte alignment (concatenation blurs boundaries).

    The cached ``x`` column is ``pl.concat_list(config.x)``, so several
    byte-encoded source columns are joined into one blob and a window edge
    between columns is not a character edge. Alignment is only defined for a
    single source column.
    """
    if byte_align != "off" and len(x) > 1:
        raise ValueError(
            f"{name}: byte_align={byte_align!r} requires a single x column; "
            f"got {x}"
        )


class TextSequenceDatasetConfig(BaseModel):
    loc: str
    x: list[str]
    id_col: str = "id"
    meta_cols: list[str] = []
    filter: pl.Expr | None = None
    max_len: int
    # Per-item target window: keep only the final ``n_targets`` positions of
    # the offset target. ``None`` means the whole target and stores
    # ``max_len`` on the dataset; an explicit value may shorten ``y`` to that
    # length. It never changes the cached frame.
    n_targets: int | None = None
    pad_token_id: int
    add_special_tokens: bool = False
    tokenizer_name: str | None = None
    pad: bool = True
    truncate: bool = True
    truncate_method: TruncateMethod = "truncate"
    # UTF-8 character-boundary alignment for the per-item truncation window.
    # ``off`` keeps the historical byte-exact window; ``left``/``right`` align
    # one edge; ``both`` aligns both and may return a window shorter than
    # ``max_len`` (the tail is padded). Requires a single byte-encoded ``x``
    # column; see ``align_window`` for the exact rule.
    byte_align: Literal["off", "left", "right", "both"] = "off"
    min_len: int = 2
    offset: int = 0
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

        Mirrors the guard in :meth:`TextSequenceDataset.__init__`, but earlier:
        a misspelled/omitted ``tokenizer_name`` fails while the config is built
        rather than during the dataset build. ``add_special_tokens`` on its own
        cannot resolve BOS/EOS ids.
        """
        if self.add_special_tokens and self.tokenizer_name is None:
            raise ValueError(
                f"{self.name}: add_special_tokens=True requires tokenizer_name "
                "to resolve the BOS/EOS ids"
            )
        return self

    @model_validator(mode="after")
    def _require_single_byte_column_for_alignment(self) -> Self:
        """Reject multi-column byte alignment (concatenation blurs boundaries).

        The cached ``x`` column is ``pl.concat_list(self.x)``, so several
        byte-encoded source columns are joined into one blob and a window edge
        between columns is not a character edge. Alignment is only defined for
        a single source column; the byte-encoded dtype is checked later, once
        the cached schema is known.
        """
        _require_single_byte_column(
            name=self.name, x=self.x, byte_align=self.byte_align
        )
        return self


def is_byte_encoded(dtype: pl.DataType) -> bool:
    """True when ``dtype`` is a raw-byte column (``pl.Binary`` or a list of it)."""
    return dtype == pl.Binary or dtype == pl.List(pl.Binary)


def _is_byte_level_tokenizer(reference: str) -> bool:
    """True when ``reference`` names the builtin single-byte tokenizer.

    Only that tokenizer maps token id ``i`` to UTF-8 byte ``i`` for ``i`` in
    ``0..255``; every other tokenizer needs its tokens decoded to measure a
    byte length. Detection is by the recorded reference rather than the
    tokenizer object, whose ``name_or_path`` is empty for the code-assembled
    builtin. Both the undashed name and its dashed alias are accepted.
    """
    if not is_builtin_tokenizer(reference):
        return False
    name = parse_tokeniser_ref(reference).name
    return name in {TOKENIZER_NAME, TOKENIZER_NAME.replace("_", "-")}


def _build_bytes_per_token(tokenizer, *, byte_level: bool) -> Tensor:
    """UTF-8 byte length of every vocabulary id, specials zeroed.

    The table is the bits-per-byte denominator: special tokens (BOS/EOS/PAD)
    carry no text bytes and must not count. ``byte_level`` selects the builtin
    layout where ids ``0..255`` are exactly one byte each; decoding a lone
    byte-level token yields U+FFFD and would overcount, so that path assigns
    the known length instead. Every other token is decoded and its UTF-8
    length measured.
    """
    special_ids = [int(i) for i in tokenizer.all_special_ids]
    largest_special = max(special_ids, default=-1)
    vocab_size = max(len(tokenizer), largest_special + 1)
    table = torch.zeros(vocab_size, dtype=torch.long)
    if byte_level:
        table[:BYTE_VOCAB_SIZE] = 1
    else:
        for token_id in range(len(tokenizer)):
            if token_id in special_ids:
                continue
            token = tokenizer.convert_ids_to_tokens(token_id)
            if token is None:
                continue
            text = tokenizer.convert_tokens_to_string([token])
            table[token_id] = len(text.encode("utf-8"))
    for special_id in special_ids:
        table[special_id] = 0
    return table


def _next_start_index(is_start: Tensor, start: int) -> int:
    """First index ``>= start`` that begins a character, or ``n`` if none.

    A valid UTF-8 character is at most four bytes, so the scan crosses at most
    three continuation bytes; malformed input falls back to the sequence end
    instead of looping forever.
    """
    n = int(is_start.numel())
    idx = max(start, 0)
    while idx < n and not bool(is_start[idx]):
        idx += 1
    return idx


def _previous_start_index(is_start: Tensor, end: int) -> int:
    """Last index ``<= end`` that begins a character (its lead byte).

    ``end`` is a continuation byte, so the scan walks back over at most three
    continuation bytes to the character's lead.
    """
    n = int(is_start.numel())
    idx = max(min(end, n - 1), 0)
    while idx > 0 and not bool(is_start[idx]):
        idx -= 1
    return idx


def align_window(
    *,
    n: int,
    ind: int,
    max_len: int,
    start_floor: int,
    mode: str,
    is_start: Tensor,
) -> tuple[int, int]:
    """Truncation window ``[start, end)`` aligned to UTF-8 character edges.

    ``is_start[i]`` is True where token ``i`` begins a character (or is a
    special-token boundary, so BOS/EOS never look like continuations). ``ind``
    is the drawn start (0 for ``truncate``, the random offset otherwise) and
    ``start_floor`` is the lowest start the caller allows (``min_len`` for the
    random method, else 0). ``mode`` is ``byte_align``:

    - ``off``: the historical window ``[ind, ind + max_len)``.
    - ``left``: round ``ind`` up to the next character start; the right edge
      may still split a character.
    - ``right``: pull the right edge back off a split character, then shift
      the start left to keep the window full (clamped to ``start_floor``).
    - ``both``: align both edges; the window may be shorter than ``max_len``.

    A degenerate alignment that would empty the window (``max_len`` smaller
    than the character at ``ind``) falls back to the plain window so a sample
    is never entirely padding.
    """
    if mode == "off":
        return ind, min(ind + max_len, n)

    if mode in ("left", "both"):
        ind = _next_start_index(is_start, ind)

    end = min(ind + max_len, n)
    if mode in ("right", "both") and end < n and not bool(is_start[end]):
        end = _previous_start_index(is_start, end)
        if mode == "right":
            # Keep the window full by moving its start left, but never below
            # the caller's floor.
            ind = max(end - max_len, start_floor, 0)

    if end <= ind:
        # ``max_len`` is smaller than the character at ``ind``; keep the sample
        # non-empty rather than emitting an all-padding window.
        return ind, min(ind + max_len, n)
    return ind, end


def validate_special_token_dtype(
    dtype: pl.DataType,
    *,
    add_special_tokens: bool,
    name: str,
) -> None:
    """Reject BOS/EOS injection for a non byte-encoded ``x`` column.

    The tokenise op already writes BOS/EOS into token columns, so adding them
    again at the dataset would double them. Only byte-encoded columns, which
    carry no specials, are safe. ``dtype`` is the cached ``x`` column dtype.
    """
    if add_special_tokens and not is_byte_encoded(dtype):
        raise ValueError(
            f"{name}: add_special_tokens=True requires a byte-encoded x column "
            f"(pl.Binary or pl.List(pl.Binary)) to avoid double special tokens; "
            f"got {dtype}"
        )


CACHE_EXCLUDE: frozenset[str] = POST_CACHE_FIELDS | {
    "truncate",
    "truncate_method",
    "byte_align",
    "silent",
    "max_len",
    "offset",
    "n_targets",
}


def cache_manifest(
    config: TextSequenceDatasetConfig,
    *,
    name: str,
    dataset_class: str,
    source: list[list[Any]],
    exclude: frozenset[str] = CACHE_EXCLUDE,
) -> dict[str, Any]:
    """IPC manifest for :class:`TextSequenceDataset`.

    ``truncate`` and ``truncate_method`` are excluded because only ``"drop"``
    changes the cached frame: ``"truncate"`` and ``"random"`` keep every row
    and truncate per item in ``__getitem__``. The effective behaviour is
    recorded as ``drop_over_length`` instead, so a showcase copy built with
    ``truncate=False`` fingerprints identically to the training dataset and
    hits the same cache rather than rebuilding it. ``silent`` is a logging
    flag and never shapes data. ``max_len`` is applied per item in
    ``__getitem__`` and no longer invalidates the cache; the one exception is
    ``method="drop"``, which filters rows during the build, so the effective
    limit is recorded as ``drop_max_len`` only in that case (otherwise a
    changed ``max_len`` would serve a frame dropped at the old limit).
    ``offset`` is only read in ``__getitem__`` and never shapes the frame.
    ``n_targets`` likewise only trims the target in ``__getitem__``.
    ``byte_align`` is a per-item truncation rule, so it reworks the
    window at read time rather than the cached frame.
    ``pad``/``pad_token_id`` are already excluded by ``POST_CACHE_FIELDS``, so
    the ``pad=False`` copy also matches.
    """
    drop_over_length = bool(config.truncate and config.truncate_method == "drop")
    return config_manifest(
        config,
        exclude=exclude,
        extra={
            "name": name,
            "dataset_class": dataset_class,
            "source": source,
            "drop_over_length": drop_over_length,
            "drop_max_len": config.max_len if drop_over_length else None,
        },
    )


@dataclass(frozen=True)
class TextWindow:
    """One dataset item's source, padded window, and target.

    A masking subclass reads this before transforming the content window: the
    target ``y`` is the clean offset target read from the source, so masking
    ``x`` never corrupts it.

    Attributes:
        raw: source token ids before BOS/EOS injection.
        x: padded content window including configured special tokens.
        y: padded clean offset target, read before any masking.
        mask: key-padding mask for ``x``.
        target_mask: key-padding mask for ``y``.
        n_bytes: UTF-8 byte count of the scored ``y`` positions; zero when no
            tokenizer is configured.
        id: row identifier (``nan`` when ``return_id`` is false).
        content_slice: boolean over the final padded ``x`` positions, True only
            for real content tokens (no BOS/EOS, no padding). A masking
            subclass may replace these positions but must leave the rest alone.
        is_start: byte-alignment start map for the unpadded content window, or
            ``None`` when ``byte_align`` is off.
    """

    raw: Tensor
    x: Tensor
    y: Tensor
    mask: Tensor
    target_mask: Tensor
    n_bytes: Tensor
    id: Tensor
    content_slice: Tensor
    is_start: Tensor | None


@component
class TextSequenceDataset(Dataset[TextSequenceBatch]):
    """Token-id dataset for sequence-target text training.

    Assumes the parquet source already contains tokenised list columns
    (e.g. ``title abstract_tokens`` produced by the preprocess tokenise step).
    The target is the input window shifted ``config.offset`` tokens ahead
    (``offset=0`` is a plain autoencoder). An explicit ``config.n_targets``
    keeps only the final ``n_targets`` positions of that target. Pair it with
    ``TextSequenceStrategy``.
    """

    config = TextSequenceDatasetConfig

    def __init__(
        self,
        *,
        config: TextSequenceDatasetConfig,
        source: DataSource,
        trunc_seed: int = 0,
    ) -> None:
        super().__init__()
        self.config = config
        # ``with_config`` copies the config with ``model_copy``, which does not
        # re-run pydantic validators, so re-assert the alignment guard here
        # (``__init__`` always runs).
        _require_single_byte_column(
            name=config.name, x=config.x, byte_align=config.byte_align
        )
        self.source = source
        self.trunc_seed = trunc_seed
        # Shared with persistent DataLoader workers so each virtual epoch
        # varies the derived truncation offset without worker RNG capture.
        self.epoch_counter = multiprocessing.Value("i", 0)
        self.data_path = assert_dataset_present(source, config.name)
        self.max_len = config.max_len
        if config.n_targets is not None and config.n_targets <= 0:
            raise ValueError(
                f"{config.name}: n_targets ({config.n_targets}) must be "
                "positive when set"
            )
        # ``None`` keeps the historical whole-target behaviour but still
        # exposes the effective target length as ``max_len``.
        self.n_targets = (
            config.max_len if config.n_targets is None else config.n_targets
        )
        if config.min_len > config.max_len:
            raise ValueError(
                f"{config.name}: min_len ({config.min_len}) must be "
                f"<= max_len ({config.max_len})"
            )
        self.min_len = config.min_len
        if not 0 <= config.offset < config.max_len:
            raise ValueError(
                f"{config.name}: offset ({config.offset}) must satisfy "
                f"0 <= offset < max_len ({config.max_len})"
            )
        self.offset = config.offset
        self.pad_value = config.pad_token_id
        self.pad = config.pad
        self.truncate = config.truncate
        self.truncate_method = config.truncate_method
        self.name = config.name
        self.return_id = config.return_id
        self.id_col = config.id_col
        self.subsample = config.subsample
        self.byte_align = config.byte_align

        self.add_special_tokens = config.add_special_tokens
        self.bos_id: int | None = None
        self.eos_id: int | None = None

        # The byte table belongs with the dataset because the dataset owns
        # truncation and the offset target: ``n_bytes`` must describe the final
        # ``y`` window, not the source row or an ``_bytes`` column. Without a
        # tokenizer ref there is no byte mapping; the batch then carries zero
        # bytes and the strategy skips the metric.
        self.bytes_per_token: Tensor | None = None
        self.special_token_ids = torch.empty(0, dtype=torch.long)
        tokenizer = None
        if config.tokenizer_name is not None:
            tokenizer = load_tokenizer(config.tokenizer_name)
            self.bytes_per_token = _build_bytes_per_token(
                tokenizer,
                byte_level=_is_byte_level_tokenizer(config.tokenizer_name),
            )
            self.special_token_ids = torch.tensor(
                sorted(int(i) for i in tokenizer.all_special_ids),
                dtype=torch.long,
            )

        if config.add_special_tokens:
            if tokenizer is None:
                raise ValueError(
                    f"{config.name}: add_special_tokens=True requires "
                    "tokenizer_name to resolve the BOS/EOS ids"
                )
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

        # Stem -> source column for each cached ``.ipc`` file.
        parts: dict[str, str] = {"x": "x"}
        if self.return_id:
            parts["id"] = self.id_col

        def build() -> dict[str, pl.LazyFrame]:
            columns = list(
                set(
                    config.x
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

            # The time column is only a filter input and is not cached.
            if config.time_col:
                lf = lf.drop(config.time_col)
            if config.meta_cols:
                lf = lf.drop(list(set(config.meta_cols) - set(config.x)))

            lf = lf.with_columns(
                x=pl.concat_list(config.x),
            )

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
            manifest=self._cache_manifest(
                source=source_stamp(
                    files, remote_identity=get_source_identity(source)
                ),
            ),
            auto_remove=config.auto_remove,
            silent=config.silent,
        )
        self.df_x = frames["x"]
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
        if config.byte_align != "off" and not is_byte_encoded(x_dtype):
            raise ValueError(
                f"{config.name}: byte_align={config.byte_align!r} requires a "
                f"byte-encoded x column; got {x_dtype}"
            )
        self.as_tensor = tensor_extractor(x_dtype)
        self.as_tensor_id = (
            tensor_extractor(self.df_id.lazy().collect_schema()[self.id_col])
            if self.df_id is not None
            else None
        )
        if not config.silent:
            logger.info(f"{self.name}: loaded {len(self.df_x)} rows")

    def _cache_manifest(self, *, source: list[list[Any]]) -> dict[str, Any]:
        """Return the IPC manifest for this dataset.

        Subclasses that add post-cache config fields or mask a base dataset can
        override this and call :func:`cache_manifest` with ``dataset_class`` set
        to the base class and extra fields added to ``exclude`` so they reuse
        the base cache.
        """
        return cache_manifest(
            self.config,
            name=self.name,
            dataset_class=type(self).__name__,
            source=source,
        )

    def with_window(
        self,
        *,
        t_start: date | None = None,
        t_end: date | None = None,
    ) -> Self:
        """Return a new dataset over the same source with updated time bounds."""
        new_config = self.config.model_copy(update={"t_start": t_start, "t_end": t_end})
        return type(self)(
            config=new_config, source=self.source, trunc_seed=self.trunc_seed
        )

    def with_config(self, **updates: Any) -> Self:
        """New dataset over the same source with config fields replaced.

        The IPC cache is keyed on the manifest, so a copy that only changes
        post-cache fields (``pad``, ``truncate``, ``silent``) reuses the
        original cache instead of rebuilding it. The original dataset is left
        untouched, so callers keep the training-time ``pad``/``truncate``
        without re-reading the config.
        """
        return type(self)(
            config=self.config.model_copy(update=updates),
            source=self.source,
            trunc_seed=self.trunc_seed,
        )

    def __len__(self) -> int:
        return len(self.df_x)

    def set_epoch(self, epoch: int) -> None:
        """Record the virtual epoch workers use for truncation offsets.

        ``epoch_counter`` is a shared ``multiprocessing.Value`` inherited by
        persistent DataLoader workers, so updating it here is visible to them.
        """
        self.epoch_counter.value = epoch

    def _read_raw(self, idx: int) -> Tensor:
        """Raw token ids for row ``idx``, before BOS/EOS injection.

        ``tensor_extractor`` returns a uint8 tensor for byte-encoded columns;
        the embedding lookup and the cross-entropy target both need an integer
        type, so every source is normalised to ``long``.
        """
        return self.as_tensor(self.df_x.row(idx)[0]).long()

    def _apply_specials(self, raw: Tensor) -> tuple[Tensor, Tensor | None]:
        """Inject BOS/EOS into ``raw`` and extend its byte-alignment start map.

        The alignment mask is computed on the RAW bytes, before BOS/EOS are
        injected, so the special-token ids never enter the start /
        continuation test. A UTF-8 continuation byte is ``0x80-0xBF``; every
        other byte starts a character. BOS/EOS themselves are boundaries, never
        continuations, so a window edge that lands on one is already aligned.
        """
        if self.byte_align != "off":
            raw_is_start: Tensor | None = (raw & 0xC0) != 0x80
        else:
            raw_is_start = None

        if not self.add_special_tokens:
            return raw, raw_is_start

        assert self.bos_id is not None and self.eos_id is not None
        x = torch.cat(
            [
                raw.new_full((1,), self.bos_id),
                raw,
                raw.new_full((1,), self.eos_id),
            ]
        )
        if raw_is_start is None:
            return x, None
        is_start = torch.cat(
            [
                torch.ones(1, dtype=torch.bool),
                raw_is_start,
                torch.ones(1, dtype=torch.bool),
            ]
        )
        return x, is_start

    def _truncate_window(
        self, x: Tensor, is_start: Tensor | None, idx: int
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Select the input and offset-target windows from ``x``.

        Returns the unpadded ``(x, y, is_start)``; ``is_start`` is sliced with
        ``x`` so it stays aligned with the content window.
        """
        n = int(x.size(0))

        # Pick the window start on the unpadded source so the input and its
        # offset target below are two views of the same tokens.
        ind: int = 0
        if self.truncate and n > self.max_len:
            if self.truncate_method == "random":
                ind = random_truncation_offset(
                    seed=self.trunc_seed,
                    epoch=self.epoch_counter.value,
                    index=idx,
                    length=n,
                    max_len=self.max_len,
                    offset=self.offset,
                    min_len=self.min_len,
                )

        # Select the target first, as the input window shifted ``offset``
        # tokens ahead: ``y[j] = x[j + offset]``. Reading it from the source
        # before ``x`` is overwritten lets the target borrow the tokens to the
        # right of the window instead of always padding its tail; only a
        # source that runs out (or a ``truncate=False`` copy) leaves it short.
        if self.truncate:
            if is_start is not None:
                # ``min_len`` is the random draw's start floor; only ``right``
                # can move the start below the drawn value, so only it re-floors
                # (``left``/``both`` round the start up, never down).
                start_floor = self.min_len if self.truncate_method == "random" else 0
                ind, end = align_window(
                    n=n,
                    ind=ind,
                    max_len=self.max_len,
                    start_floor=start_floor,
                    mode=self.byte_align,
                    is_start=is_start,
                )
            else:
                end = min(ind + self.max_len, n)
            # One chosen ``end`` feeds both slices, so an aligned (shortened)
            # input window and its offset target pad consistently: no position
            # is real in the target but padding in the input. The random draw's
            # upper bound only promises the target fits in the source; alignment
            # can only shorten the window, so the target still fits or pads its
            # tail exactly as the unaligned path did.
            y = x[ind + self.offset : end + self.offset]
            x = x[ind:end]
            if is_start is not None:
                is_start = is_start[ind:end]
        else:
            y = x[self.offset :]

        # ``offset=0`` is a plain autoencoder: the target is the input. Read it
        # before padding so an explicit ``n_targets`` selects real input tail
        # tokens rather than the padding added below.
        if self.offset == 0:
            y = x

        # An explicit ``n_targets`` keeps only the final positions of the
        # unpadded target view. ``None`` must remain a no-op, including for a
        # ``truncate=False`` copy whose target can be longer than ``max_len``.
        if self.config.n_targets is not None:
            y = y[-self.n_targets :]

        return x, y, is_start

    def _pad_window(
        self, x: Tensor, y: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pad ``x``/``y``, build both masks, and count the target's bytes.

        Returns ``(x, y, mask, target_mask, n_bytes)`` for the padded windows.
        """
        # Pad both: a short source, or a target window that runs off the end,
        # takes ``pad_token_id`` in its tail. With no explicit ``n_targets``,
        # padding ``y`` up to ``x`` (not ``max_len``) keeps the two aligned when
        # ``truncate=False`` leaves ``x`` longer than a window. An explicit
        # target length pads only to that length, capped by the padded input so
        # a target longer than the available input keeps the whole old target.
        if self.pad:
            if x.size(0) < self.max_len:
                x = nn.functional.pad(
                    x, (0, self.max_len - x.size(0)), value=self.pad_value
                )
            target_len = (
                x.size(0)
                if self.config.n_targets is None
                else min(self.n_targets, x.size(0))
            )
            if y.size(0) < target_len:
                y = nn.functional.pad(
                    y, (0, target_len - y.size(0)), value=self.pad_value
                )

        # Keep the plain offset-0 copy sharing the padded input, as before.
        # An explicit ``n_targets`` owns its shorter target instead.
        if self.offset == 0 and self.config.n_targets is None:
            y = x

        mask = (x != self.pad_value).bool()
        target_mask = (y != self.pad_value).bool()

        # ``n_bytes`` covers exactly the target positions the strategy scores:
        # padding and specials contribute no bytes, and a regular token whose
        # decode is empty (general tokenizer path) is removed from both the
        # numerator and this denominator. Specials stay in ``target_mask`` so
        # training and token accuracy keep seeing BOS/EOS; the strategy removes
        # them from the metric CE separately.
        n_bytes = torch.zeros((), dtype=torch.long)
        if self.bytes_per_token is not None:
            byte_lens = self.bytes_per_token[y]
            if self.special_token_ids.numel():
                specials = torch.isin(y, self.special_token_ids)
            else:
                specials = torch.zeros_like(target_mask)
            target_mask &= specials | (byte_lens > 0)
            n_bytes = byte_lens[target_mask].sum()

        return x, y, mask, target_mask, n_bytes

    def _build_window(self, idx: int) -> TextWindow:
        """Read, window, and pad one item into a :class:`TextWindow`."""
        raw = self._read_raw(idx)
        x, is_start = self._apply_specials(raw)
        x, y, is_start = self._truncate_window(x, is_start, idx)
        x, y, mask, target_mask, n_bytes = self._pad_window(x, y)

        # ``content_slice`` labels the positions a masking subclass may
        # replace: real tokens only. The padding tail is already False in
        # ``mask``; injected BOS/EOS stay True there (training scores them) but
        # must never be masked. Copy before narrowing so ``mask`` is untouched.
        content_slice = mask.clone()
        special_positions = [self.pad_value]
        if self.special_token_ids.numel():
            special_positions.extend(
                int(token_id) for token_id in self.special_token_ids.tolist()
            )
        if self.add_special_tokens:
            assert self.bos_id is not None and self.eos_id is not None
            special_positions.extend([self.bos_id, self.eos_id])
        content_slice &= ~torch.isin(
            x, torch.tensor(special_positions, dtype=x.dtype)
        )

        id_out = torch.tensor(float("nan"))
        if self.return_id:
            assert self.df_id is not None  # cached when return_id
            assert self.as_tensor_id is not None  # set when df_id is cached
            id_out = self.as_tensor_id(self.df_id.row(idx)[0])

        return TextWindow(
            raw=raw,
            x=x,
            y=y,
            mask=mask,
            target_mask=target_mask,
            n_bytes=n_bytes,
            id=id_out,
            content_slice=content_slice,
            is_start=is_start,
        )

    @override
    def __getitem__(self, idx: int) -> TextSequenceBatch:
        window = self._build_window(idx)
        return TextSequenceBatch(
            id=window.id,
            x=window.x,
            y=window.y,
            mask=window.mask,
            target_mask=window.target_mask,
            n_bytes=window.n_bytes,
        )
