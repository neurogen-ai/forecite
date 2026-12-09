"""Per-example UTF-8 byte counts on ``TextSequenceBatch``.

The dataset owns the byte table because it owns truncation and the offset
target. These tests cover the table build and the count on the final target
window, including special ids and padding.
"""

from __future__ import annotations

import multiprocessing

import polars as pl
import pytest
import torch

from neurogen.data.datasets.text_sequence_dataset import (
    TextSequenceDataset,
    TextSequenceDatasetConfig,
    _build_bytes_per_token,
)
from neurogen.data.tokenisers import load_tokenizer

BOS_ID = 256
EOS_ID = 257
PAD_ID = 258


class _SourceStub:
    """Minimal source handler whose identity is stable."""

    def source_identity(self) -> None:
        return None


def _dataset_for_row(
    row: list[int],
    *,
    offset: int = 0,
    max_len: int = 5,
    pad_value: int = 0,
    add_special_tokens: bool = False,
) -> TextSequenceDataset:
    tokenizer = load_tokenizer("builtin:single_byte_level")
    ds = object.__new__(TextSequenceDataset)
    ds.df_x = pl.DataFrame({"x": [row]})
    ds.as_tensor = lambda value: torch.tensor(value)  # type: ignore[method-assign]
    ds.pad = True
    ds.max_len = max_len
    ds.min_len = 0
    ds.pad_value = pad_value
    ds.truncate = True
    ds.truncate_method = "truncate"
    ds.trunc_seed = 0
    ds.epoch_counter = multiprocessing.Value("i", 0)
    ds.byte_align = "off"
    ds.offset = offset
    ds.add_special_tokens = add_special_tokens
    ds.bos_id = BOS_ID if add_special_tokens else None
    ds.eos_id = EOS_ID if add_special_tokens else None
    ds.return_id = False
    ds.bytes_per_token = _build_bytes_per_token(tokenizer, byte_level=True)
    ds.special_token_ids = torch.tensor(
        sorted(int(i) for i in tokenizer.all_special_ids), dtype=torch.long
    )
    return ds


def test_n_bytes_counts_the_offset_target_window() -> None:
    # x is [A, B, C, D, E]; the offset-2 target is [C, D, E, pad, pad].
    batch = _dataset_for_row([65, 66, 67, 68, 69], offset=2)[0]

    assert batch.y.tolist() == [67, 68, 69, 0, 0]
    assert int(batch.n_bytes.item()) == 3


def test_n_bytes_excludes_specials_and_padding() -> None:
    batch = _dataset_for_row([65, 66, 67], add_special_tokens=True, max_len=5)[0]

    assert batch.x.tolist() == [BOS_ID, 65, 66, 67, EOS_ID]
    assert batch.y.tolist() == [BOS_ID, 65, 66, 67, EOS_ID]
    # BOS/EOS are in target_mask for training, but contribute no text bytes.
    assert batch.target_mask is not None and batch.target_mask.all()
    assert int(batch.n_bytes.item()) == 3


def test_n_bytes_zero_without_a_tokenizer_table() -> None:
    ds = _dataset_for_row([65, 66, 67])
    ds.bytes_per_token = None
    ds.special_token_ids = torch.empty(0, dtype=torch.long)

    batch = ds[0]

    assert int(batch.n_bytes.item()) == 0


def test_init_builds_byte_table_without_special_injection(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    (tmp_path / "part.parquet").write_bytes(b"")
    monkeypatch.setattr(
        "neurogen.data.datasets.text_sequence_dataset.assert_dataset_present",
        lambda source, name: tmp_path,
    )
    monkeypatch.setattr(
        "neurogen.data.datasets.text_sequence_dataset.load_or_build",
        lambda **kwargs: {"x": pl.DataFrame({"x": [b"hi"]})},
    )
    config = TextSequenceDatasetConfig(
        loc="source",
        x=["text_bytes"],
        max_len=4,
        pad_token_id=0,
        name="train",
        tokenizer_name="builtin:single_byte_level",
        return_id=False,
    )

    ds = TextSequenceDataset(config=config, source=_SourceStub())

    assert ds.bytes_per_token is not None
    assert int(ds.bytes_per_token[ord("h")]) == 1
    assert int(ds.bytes_per_token[BOS_ID]) == 0
    assert int(ds[0].n_bytes.item()) == 2
