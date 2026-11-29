"""Deterministic random-truncation offsets.

The offset replaces a per-worker global-RNG draw, so it must be a pure
function of ``(seed, epoch, index)`` and stay within the truncation range.
"""

from __future__ import annotations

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
