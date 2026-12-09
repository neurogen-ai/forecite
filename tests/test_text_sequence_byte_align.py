"""UTF-8 character-boundary-aware truncation in ``TextSequenceDataset``.

``byte_align`` reworks the per-item truncation window so window edges fall on
UTF-8 character boundaries. The start/continuation mask is computed on the raw
byte row before BOS/EOS injection, so special-token ids never pollute it.
These tests drive ``__getitem__`` through a minimal dataset stub and exercise
the pure ``align_window`` helper directly.
"""

from __future__ import annotations

import multiprocessing

import polars as pl
import pytest
import torch
from pydantic import ValidationError
from torch import Tensor

from neurogen.data.datasets.text_sequence_dataset import (
    TextSequenceDataset,
    TextSequenceDatasetConfig,
    align_window,
    cache_manifest as text_sequence_cache_manifest,
)

BOS_ID = 256
EOS_ID = 257


class _SourceStub:
    """Minimal source handler whose identity is stable."""

    def source_identity(self) -> None:
        return None


# UTF-8 test bytes: a = 97; é = C3 A9 = 195,169; € = E2 82 AC = 226,130,172;
# 𐍈 = F0 90 8D 88 = 240,144,141,136.
A = 97
E_ACUTE = [195, 169]
EURO = [226, 130, 172]
GOTHIC = [240, 144, 141, 136]


def _dataset_for_row(
    row: list[int],
    *,
    offset: int = 0,
    max_len: int = 5,
    pad: bool = True,
    truncate: bool = True,
    pad_value: int = 0,
    truncate_method: str = "truncate",
    min_len: int = 0,
    byte_align: str = "off",
    add_special_tokens: bool = False,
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
    ds.trunc_seed = 0
    ds.epoch_counter = multiprocessing.Value("i", 0)
    ds.offset = offset
    ds.byte_align = byte_align
    ds.add_special_tokens = add_special_tokens
    ds.bos_id = BOS_ID if add_special_tokens else None
    ds.eos_id = EOS_ID if add_special_tokens else None
    ds.return_id = False
    ds.bytes_per_token = None
    ds.special_token_ids = torch.empty(0, dtype=torch.long)
    return ds


def _starts(values: list[bool]) -> Tensor:
    return torch.tensor(values, dtype=torch.bool)


def _config(**overrides: object) -> TextSequenceDatasetConfig:
    base: dict[str, object] = {
        "loc": "source",
        "x": ["text_bytes"],
        "max_len": 8,
        "pad_token_id": 0,
        "name": "train",
    }
    base.update(overrides)
    return TextSequenceDatasetConfig(**base)  # type: ignore[arg-type]


# --- config surface --------------------------------------------------------


def test_config_defaults_to_off() -> None:
    assert _config().byte_align == "off"


def test_config_rejects_multiple_x_columns_when_aligning() -> None:
    with pytest.raises(ValidationError, match="single x column"):
        _config(x=["a", "b"], byte_align="both")


def test_config_allows_multiple_x_columns_when_off() -> None:
    assert _config(x=["a", "b"]).byte_align == "off"


def test_manifest_excludes_byte_align() -> None:
    manifest = text_sequence_cache_manifest(
        _config(byte_align="both"),
        name="train",
        dataset_class="TextSequenceDataset",
        source=[],
    )

    assert "byte_align" not in manifest


# --- align_window (pure) ---------------------------------------------------


def test_align_window_off_matches_plain_window() -> None:
    starts = _starts([True, True, False])

    assert align_window(
        n=3, ind=0, max_len=2, start_floor=0, mode="off", is_start=starts
    ) == (0, 2)


def test_align_window_right_drops_split_tail() -> None:
    # "aé": a 2-token window would keep only the é lead byte, so it drops the
    # whole character and shifts the start left (already 0).
    starts = _starts([True, True, False])

    assert align_window(
        n=3, ind=0, max_len=2, start_floor=0, mode="right", is_start=starts
    ) == (0, 1)


def test_align_window_both_drops_split_tail() -> None:
    starts = _starts([True, True, False])

    assert align_window(
        n=3, ind=0, max_len=2, start_floor=0, mode="both", is_start=starts
    ) == (0, 1)


def test_align_window_left_keeps_split_tail() -> None:
    # 'left' only promises the start edge, so the right edge may still split.
    starts = _starts([True, True, False])

    assert align_window(
        n=3, ind=0, max_len=2, start_floor=0, mode="left", is_start=starts
    ) == (0, 2)


def test_align_window_left_rounds_start_up() -> None:
    # "éa": starting mid-é rounds forward to the 'a'.
    starts = _starts([True, False, True])

    assert align_window(
        n=3, ind=1, max_len=2, start_floor=0, mode="left", is_start=starts
    ) == (2, 3)


def test_align_window_both_rounds_start_up() -> None:
    starts = _starts([True, False, True])

    assert align_window(
        n=3, ind=1, max_len=2, start_floor=0, mode="both", is_start=starts
    ) == (2, 3)


def test_align_window_right_shifts_start_left_to_keep_length() -> None:
    # A continuation at the window edge; the start moves left so the window
    # stays ``max_len`` long.
    starts = _starts([True, True, True, True, False, True])

    assert align_window(
        n=6, ind=1, max_len=3, start_floor=0, mode="right", is_start=starts
    ) == (0, 3)


def test_align_window_right_respects_start_floor() -> None:
    starts = _starts([True, True, True, True, False, True])

    assert align_window(
        n=6, ind=2, max_len=2, start_floor=2, mode="right", is_start=starts
    ) == (2, 3)


def test_align_window_right_uses_floor_over_shift() -> None:
    starts = _starts([True, True, True, True, False, True])

    assert align_window(
        n=6, ind=2, max_len=2, start_floor=0, mode="right", is_start=starts
    ) == (1, 3)


def test_align_window_degenerate_falls_back_to_plain() -> None:
    # ``max_len=1`` cannot hold the 2-byte character at ``ind``; the window is
    # kept non-empty rather than all-padding.
    starts = _starts([True, False])

    assert align_window(
        n=2, ind=0, max_len=1, start_floor=0, mode="both", is_start=starts
    ) == (0, 1)


def test_align_window_empty_sequence() -> None:
    assert align_window(
        n=0, ind=0, max_len=4, start_floor=0, mode="both", is_start=_starts([])
    ) == (0, 0)


# --- __getitem__ integration ----------------------------------------------


def test_getitem_off_still_splits_characters() -> None:
    batch = _dataset_for_row([A, *E_ACUTE], max_len=2, byte_align="off")[0]

    assert batch.x.tolist() == [A, 195]


def test_getitem_right_pads_dropped_split_tail() -> None:
    batch = _dataset_for_row([A, *E_ACUTE], max_len=2, byte_align="right")[0]

    assert batch.x.tolist() == [A, 0]
    assert batch.y.tolist() == [A, 0]
    assert batch.mask.tolist() == [True, False]


def test_getitem_both_pads_dropped_split_tail() -> None:
    batch = _dataset_for_row([A, *E_ACUTE], max_len=2, byte_align="both")[0]

    assert batch.x.tolist() == [A, 0]
    assert batch.target_mask is not None
    assert batch.target_mask.tolist() == [True, False]


def test_getitem_short_row_keeps_whole_sequence() -> None:
    # ``n <= max_len`` is not truncated, so no lookahead is needed.
    batch = _dataset_for_row([A, *E_ACUTE], max_len=5, byte_align="both")[0]

    assert batch.x.tolist() == [A, 195, 169, 0, 0]
    assert batch.mask.tolist() == [True, True, True, False, False]


def test_getitem_aligns_three_and_four_byte_characters() -> None:
    row = [A, *EURO, *GOTHIC]
    # Window [0, 5) would keep the Gothic lead (index 4) but not its
    # continuations, so it is pulled back to the Gothic lead and padded.
    batch = _dataset_for_row(row, max_len=5, byte_align="both")[0]

    assert batch.x.tolist() == [A, 226, 130, 172, 0]


def test_getitem_aligns_start_for_random_window(monkeypatch) -> None:
    # Force a start mid-character; the window is rounded forward to the next
    # character start.
    row = [A, A, *E_ACUTE, A, A, A, A]  # é at indices 2, 3
    monkeypatch.setattr(
        "neurogen.data.datasets.text_sequence_dataset.random_truncation_offset",
        lambda **kwargs: 3,
    )
    ds = _dataset_for_row(
        row, max_len=3, min_len=0, truncate_method="random", byte_align="both"
    )

    batch = ds[0]

    # Start rounded from 3 (continuation) forward to 4, then the plain window.
    assert batch.x.tolist() == [A, A, A]


def test_getitem_offset_target_shares_aligned_end() -> None:
    # The input and its offset target use one chosen end, so the input is never
    # padding where the target is real.
    row = E_ACUTE * 4  # 8 bytes
    batch = _dataset_for_row(row, offset=1, max_len=5, byte_align="both")[0]

    assert batch.x.tolist() == [195, 169, 195, 169, 0]
    assert batch.y.tolist() == [169, 195, 169, 195, 0]
    assert not ((~batch.mask) & batch.target_mask).any()


def test_getitem_padding_only_batch_when_no_target() -> None:
    row = [A, *E_ACUTE]
    batch = _dataset_for_row(row, offset=3, max_len=2, byte_align="both")[0]

    assert batch.x.tolist() == [A, 0]
    assert batch.target_mask is not None
    assert not batch.target_mask.any()


def test_getitem_specials_are_boundaries_not_continuations() -> None:
    # EOS id 0x85 would look like a continuation byte if the mask were built
    # from the special-augmented sequence; it must stay a boundary so the
    # window keeps the full trailing character.
    ds = _dataset_for_row(
        [A, *E_ACUTE], max_len=4, byte_align="both", add_special_tokens=True
    )
    ds.eos_id = 0x85

    batch = ds[0]

    assert batch.x.tolist() == [BOS_ID, A, 195, 169]


def test_getitem_default_off_is_unchanged() -> None:
    batch = _dataset_for_row([1, 2, 3, 4, 5, 6], max_len=5)[0]

    assert batch.x.tolist() == [1, 2, 3, 4, 5]


# --- __init__ validation ---------------------------------------------------


def _patch_dataset_io(monkeypatch: pytest.MonkeyPatch, tmp_path, x: pl.DataFrame) -> None:
    dummy = tmp_path / "part.parquet"
    dummy.write_bytes(b"")
    monkeypatch.setattr(
        "neurogen.data.datasets.text_sequence_dataset.assert_dataset_present",
        lambda source, name: tmp_path,
    )
    monkeypatch.setattr(
        "neurogen.data.datasets.text_sequence_dataset.load_or_build",
        lambda **kwargs: {"x": x},
    )


def test_init_rejects_non_byte_x_when_aligning(tmp_path, monkeypatch) -> None:
    _patch_dataset_io(monkeypatch, tmp_path, pl.DataFrame({"x": [[1, 2, 3]]}))
    config = _config(x=["tokens"], byte_align="left")

    with pytest.raises(ValueError, match="byte-encoded"):
        TextSequenceDataset(config=config, source=_SourceStub())


def test_init_accepts_byte_x_when_aligning(tmp_path, monkeypatch) -> None:
    _patch_dataset_io(monkeypatch, tmp_path, pl.DataFrame({"x": [b"hi", b"yo"]}))
    config = _config(byte_align="both")

    ds = TextSequenceDataset(config=config, source=_SourceStub())

    assert ds.byte_align == "both"


def test_init_allows_non_byte_x_when_off(tmp_path, monkeypatch) -> None:
    _patch_dataset_io(monkeypatch, tmp_path, pl.DataFrame({"x": [[1, 2, 3]]}))
    config = _config(x=["tokens"], byte_align="off")

    assert TextSequenceDataset(config=config, source=_SourceStub()).byte_align == "off"


def test_init_rejects_multi_column_config_copied_around_validator(
    tmp_path, monkeypatch
) -> None:
    """``with_config`` uses ``model_copy``, which skips validators."""
    _patch_dataset_io(monkeypatch, tmp_path, pl.DataFrame({"x": [b"hi", b"yo"]}))
    bypassed = _config(byte_align="both").model_copy(update={"x": ["a", "b"]})

    with pytest.raises(ValueError, match="single x column"):
        TextSequenceDataset(config=bypassed, source=_SourceStub())
