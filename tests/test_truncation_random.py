"""Deterministic random-truncation offsets.

The offset replaces a per-worker global-RNG draw, so it must be a pure
function of ``(seed, epoch, index)`` and stay within the truncation range.
"""

from __future__ import annotations

import polars as pl

from neurogen.data.datasets.text_sequence_dataset import (
    TextSequenceDataset,
    TextSequenceDatasetConfig,
)
from neurogen.data.datasets.truncation import random_truncation_offset


def test_deterministic_for_same_inputs() -> None:
    first = random_truncation_offset(
        seed=1, epoch=2, index=3, length=10, max_len=4
    )
    second = random_truncation_offset(
        seed=1, epoch=2, index=3, length=10, max_len=4
    )
    assert first == second


def test_bounds() -> None:
    for epoch in range(5):
        for index in range(20):
            offset = random_truncation_offset(
                seed=7, epoch=epoch, index=index, length=32, max_len=8
            )
            assert 0 <= offset <= 32 - 8


def test_no_truncation_returns_zero() -> None:
    assert (
        random_truncation_offset(
            seed=1, epoch=0, index=0, length=4, max_len=4
        )
        == 0
    )


def test_varies_with_epoch_and_index() -> None:
    offsets = {
        random_truncation_offset(
            seed=0, epoch=epoch, index=index, length=100, max_len=10
        )
        for epoch in range(4)
        for index in range(10)
    }
    assert len(offsets) > 1


def _config() -> TextSequenceDatasetConfig:
    return TextSequenceDatasetConfig(
        loc="source", x=["text_bytes"], max_len=8, pad_token_id=0, name="train"
    )


def _patch_io(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "neurogen.data.datasets.text_sequence_dataset.assert_dataset_present",
        lambda source, name: tmp_path,
    )
    monkeypatch.setattr(
        "neurogen.data.datasets.text_sequence_dataset.load_or_build",
        lambda **kwargs: {"x": pl.DataFrame({"x": [[1, 2, 3]]})},
    )


def test_derived_copies_keep_trunc_seed(tmp_path, monkeypatch) -> None:
    _patch_io(monkeypatch, tmp_path)
    dataset = TextSequenceDataset(
        config=_config(), source=object(), trunc_seed=9
    )

    assert dataset.with_window(t_start=None, t_end=None).trunc_seed == 9
    assert dataset.with_config(silent=True).trunc_seed == 9
