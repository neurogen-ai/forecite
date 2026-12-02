"""Offset-target construction for ``TextSequenceDataset``.

The target ``y`` is the input window shifted ``offset`` tokens ahead. It is
selected from the source before ``x`` is truncated/padded, so when the source
has enough right context ``y`` is real tokens rather than padding. These tests
drive ``__getitem__`` through a minimal dataset stub.
"""

import multiprocessing

import polars as pl
import torch

from neurogen.data.datasets.text_sequence_dataset import TextSequenceDataset
from neurogen.data.datasets.truncation import random_truncation_offset


def _dataset_for_row(
    row: list[int],
    *,
    offset: int,
    max_len: int = 5,
    pad: bool = True,
    truncate: bool = True,
    pad_value: int = 0,
    truncate_method: str = "truncate",
    min_len: int = 0,
) -> TextSequenceDataset:
    """Minimal dataset instance: enough state for ``__getitem__`` only."""
    ds = object.__new__(TextSequenceDataset)
    ds.df_x = pl.DataFrame({"x": [row]})
    ds.as_tensor = lambda value: torch.tensor(value)  # type: ignore[method-assign]
    ds.pad = pad
    ds.max_len = max_len
    ds.min_len = min_len
    ds.pad_value = pad_value
    ds.truncate = truncate
    ds.truncate_method = truncate_method
    ds.byte_align = "off"
    ds.trunc_seed = 0
    ds.epoch_counter = multiprocessing.Value("i", 0)
    ds.offset = offset
    ds.add_special_tokens = False
    ds.bos_id = None
    ds.eos_id = None
    ds.return_id = False
    ds.bytes_per_token = None
    ds.special_token_ids = torch.empty(0, dtype=torch.long)
    return ds


def test_offset_zero_keeps_target_equal_to_input() -> None:
    batch = _dataset_for_row([1, 2, 3], offset=0)[0]

    assert batch.x.tolist() == [1, 2, 3, 0, 0]
    assert batch.y is batch.x
    assert batch.target_mask is not None
    assert batch.target_mask.tolist() == batch.mask.tolist()


def test_target_borrows_right_context_without_padding() -> None:
    # A seven-token source truncated to five: the target reads one token
    # further right instead of padding its last position.
    batch = _dataset_for_row([1, 2, 3, 4, 5, 6, 7], offset=1)[0]

    assert batch.x.tolist() == [1, 2, 3, 4, 5]
    assert batch.y.tolist() == [2, 3, 4, 5, 6]
    assert batch.mask.tolist() == [True] * 5
    assert batch.target_mask is not None
    assert batch.target_mask.tolist() == [True] * 5


def test_target_pads_when_context_runs_out() -> None:
    # The source ends at 5, so the target keeps [3, 4, 5] and pads its tail.
    batch = _dataset_for_row([1, 2, 3, 4, 5], offset=2)[0]

    assert batch.x.tolist() == [1, 2, 3, 4, 5]
    assert batch.y.tolist() == [3, 4, 5, 0, 0]
    assert batch.target_mask is not None
    assert batch.target_mask.tolist() == [True, True, True, False, False]


def test_short_row_pads_input_and_target() -> None:
    batch = _dataset_for_row([1, 2, 3], offset=1)[0]

    assert batch.x.tolist() == [1, 2, 3, 0, 0]
    assert batch.y.tolist() == [2, 3, 0, 0, 0]
    assert batch.mask.tolist() == [True, True, True, False, False]
    assert batch.target_mask is not None
    assert batch.target_mask.tolist() == [True, True, False, False, False]


def test_padding_uses_configured_pad_token() -> None:
    batch = _dataset_for_row([1, 2, 3], offset=1, pad_value=9)[0]

    assert batch.y.tolist() == [2, 3, 9, 9, 9]


def test_offset_at_or_beyond_length_is_all_pad() -> None:
    batch = _dataset_for_row([1, 2, 3], offset=3)[0]

    assert batch.x.tolist() == [1, 2, 3, 0, 0]
    assert batch.y.tolist() == [0, 0, 0, 0, 0]
    assert batch.target_mask is not None
    assert not batch.target_mask.any()


def test_no_pad_copy_leaves_target_short() -> None:
    # The showcase copy skips padding, so a target with no right context is
    # simply shorter than the input.
    batch = _dataset_for_row([1, 2, 3], offset=1, pad=False)[0]

    assert batch.x.tolist() == [1, 2, 3]
    assert batch.y.tolist() == [2, 3]


def test_truncate_false_keeps_full_input() -> None:
    batch = _dataset_for_row(
        [1, 2, 3, 4, 5, 6, 7], offset=2, pad=False, truncate=False
    )[0]

    assert batch.x.tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert batch.y.tolist() == [3, 4, 5, 6, 7]


def test_random_truncation_keeps_target_unpadded() -> None:
    """The random start leaves room for the target, so it needs no padding."""
    row = list(range(1, 21))
    start = random_truncation_offset(
        seed=0, epoch=0, index=0, length=len(row), max_len=5, offset=2, min_len=3
    )
    batch = _dataset_for_row(
        row, offset=2, max_len=5, truncate_method="random", min_len=3
    )[0]

    assert batch.x.tolist() == row[start : start + 5]
    assert batch.y.tolist() == row[start + 2 : start + 7]
    assert batch.target_mask is not None
    assert batch.target_mask.all()
