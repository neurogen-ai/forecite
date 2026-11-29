"""The engine informs epoch-aware datasets of the current virtual epoch.

``TextSequenceDataset`` derives its random truncation offset from this epoch,
so ``Engine`` must set it before each train/eval pass. The hook is optional.
"""

from __future__ import annotations

from types import SimpleNamespace

from neurogen.training.engine import Engine


class _RecordingDataset:
    def __init__(self) -> None:
        self.epochs: list[int] = []

    def set_epoch(self, epoch: int) -> None:
        self.epochs.append(epoch)


def test_set_dataset_epoch_calls_hook() -> None:
    dataset = _RecordingDataset()
    loader = SimpleNamespace(dataset=dataset)
    Engine._set_dataset_epoch(loader, 7)  # type: ignore[arg-type]
    assert dataset.epochs == [7]


def test_set_dataset_epoch_without_hook_is_noop() -> None:
    loader = SimpleNamespace(dataset=object())
    Engine._set_dataset_epoch(loader, 1)  # type: ignore[arg-type]
