"""Offset-target construction for ``TextSequenceDataset``.

The dataset shifts the target ``y`` from the input ``x`` while leaving ``x``
untouched, so these tests cover the pure helper rather than a constructed
dataset.
"""

import polars as pl
import torch

from neurogen.data.datasets.text_sequence_dataset import TextSequenceDataset, offset_target


def test_offset_zero_returns_input_unchanged() -> None:
    x = torch.tensor([1, 2, 3, 0, 0])
    assert offset_target(x, offset=0, pad_token_id=0) is x


def test_offset_one_shifts_left_and_pads_tail() -> None:
    x = torch.tensor([1, 2, 3, 4, 5])
    out = offset_target(x, offset=1, pad_token_id=0)
    assert out.tolist() == [2, 3, 4, 5, 0]


def test_offset_two_shifts_left_and_pads_tail() -> None:
    x = torch.tensor([1, 2, 3, 4, 5])
    out = offset_target(x, offset=2, pad_token_id=0)
    assert out.tolist() == [3, 4, 5, 0, 0]


def test_short_padded_row_offsets_relative_to_real_tokens() -> None:
    # Three real tokens then padding: the target keeps [2, 3] and pads the
    # rest, cutting at the last real token rather than the padded end.
    x = torch.tensor([1, 2, 3, 0, 0])
    out = offset_target(x, offset=1, pad_token_id=0)
    assert out.tolist() == [2, 3, 0, 0, 0]


def test_offset_at_length_is_all_pad() -> None:
    x = torch.tensor([1, 2, 3])
    out = offset_target(x, offset=3, pad_token_id=0)
    assert out.tolist() == [0, 0, 0]


def test_offset_beyond_length_is_all_pad() -> None:
    x = torch.tensor([1, 2, 3])
    out = offset_target(x, offset=5, pad_token_id=0)
    assert out.tolist() == [0, 0, 0]


def test_offset_uses_configured_pad_token() -> None:
    x = torch.tensor([1, 2, 3])
    out = offset_target(x, offset=1, pad_token_id=9)
    assert out.tolist() == [2, 3, 9]


def _dataset_for_row(
    row: list[int], *, offset: int, max_len: int = 5
) -> TextSequenceDataset:
    """Minimal dataset instance: enough state for ``__getitem__`` only."""
    ds = object.__new__(TextSequenceDataset)
    ds.df_x = pl.DataFrame({"x": [row]})
    ds.as_tensor = lambda value: torch.tensor(value)  # type: ignore[method-assign]
    ds.pad = True
    ds.max_len = max_len
    ds.pad_value = 0
    ds.truncate = True
    ds.truncate_method = "truncate"
    ds.offset = offset
    ds.add_special_tokens = False
    ds.bos_id = None
    ds.eos_id = None
    ds.return_id = False
    ds.return_date = False
    return ds


def test_getitem_offsets_target_and_sets_target_mask() -> None:
    batch = _dataset_for_row([1, 2, 3], offset=1)[0]

    # Input stays the padded full sequence; only the target shifts.
    assert batch.x.tolist() == [1, 2, 3, 0, 0]
    assert batch.y.tolist() == [2, 3, 0, 0, 0]
    assert batch.mask.tolist() == [True, True, True, False, False]
    assert batch.target_mask is not None
    assert batch.target_mask.tolist() == [True, True, False, False, False]


def test_getitem_offset_zero_keeps_target_equal_to_input() -> None:
    batch = _dataset_for_row([1, 2, 3], offset=0)[0]

    assert batch.y is batch.x
    assert batch.target_mask is not None
    assert batch.target_mask.tolist() == batch.mask.tolist()
