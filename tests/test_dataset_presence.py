"""Missing staged datasets fail fast naming the resolved path.

``assert_dataset_present`` is the guard that turns an empty staged volume into
a clear error instead of an opaque polars scan failure deep inside training.
The dataset-level case is the contract users hit; the helper-level case pins
the resolved path it returns on success.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from neurogen.data.datasets.presence import assert_dataset_present
from neurogen.data.datasets.text_sequence_dataset import (
    TextSequenceDataset,
    TextSequenceDatasetConfig,
)


@dataclass(frozen=True)
class _MissingSource:
    """DataSource whose resolved path does not exist (empty Modal volume)."""

    path: Path

    @property
    def backend(self) -> str:
        return "local"

    def resolve(self) -> Path:
        return self.path


def test_missing_dataset_raises_with_resolved_path(tmp_path: Path) -> None:
    missing = tmp_path / "staged" / "my-dataset"
    config = TextSequenceDatasetConfig(
        loc="unused",
        x=["title_tokens"],
        max_len=8,
        pad_token_id=0,
        name="my-dataset",
    )
    with pytest.raises(FileNotFoundError) as exc_info:
        TextSequenceDataset(config=config, source=_MissingSource(path=missing))
    message = str(exc_info.value)
    assert str(missing) in message
    assert "my-dataset" in message


def test_present_dataset_returns_resolved_path(tmp_path: Path) -> None:
    staged = tmp_path / "staged" / "my-dataset"
    staged.mkdir(parents=True)

    assert assert_dataset_present(_MissingSource(path=staged), "my-dataset") == staged
