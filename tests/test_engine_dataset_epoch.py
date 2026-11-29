"""The engine hands the dataset to epoch- and offset-aware strategies.

``TextSequenceDataset`` derives its random truncation offset from the virtual
epoch, so ``Engine`` sets it before each train/eval pass. The same pass also
binds the dataset to the strategy so it can read ``dataset.offset`` (which the
batch no longer carries once the target borrows right context). Both hooks are
optional.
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


class _RecordingStrategy:
    def __init__(self) -> None:
        self.datasets: list[object] = []

    def bind_dataset(self, dataset: object) -> None:
        self.datasets.append(dataset)


def test_bind_dataset_calls_hook() -> None:
    dataset = object()
    loader = SimpleNamespace(dataset=dataset)
    strategy = _RecordingStrategy()
    Engine._bind_dataset(loader, strategy)  # type: ignore[arg-type]
    assert strategy.datasets == [dataset]


def test_bind_dataset_without_hook_is_noop() -> None:
    loader = SimpleNamespace(dataset=object())
    Engine._bind_dataset(loader, object())  # type: ignore[arg-type]
