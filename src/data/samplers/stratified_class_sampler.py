"""Stratified per-epoch portion sampler.

Samples a fixed proportion of every class present, without replacement,
resampling fresh each epoch (a DataLoader calls ``__iter__`` once per
epoch). Keeps rare classes represented proportionally instead of letting
a plain random subsample drop them entirely.

Distinct from the runtime ``--subsample`` flag, which slices the dataset
once at build time; this sampler leaves the dataset intact and varies the
per-epoch draw.
"""

import torch
from torch.utils.data import Sampler  # type: ignore[reportUnknownVariableType]


class StratifiedClassSampler(Sampler[int]):
    """Draw ``portion`` of each class per epoch, without replacement.

    Args:
        labels: per-dataset-index class labels (anything int-castable:
            bool/int tensors, lists of ints or bools).
        portion: fraction in ``(0, 1]`` taken from each class. Each class
            contributes at least one example; ``1.0`` yields the full
            dataset (shuffled) every epoch.
    """

    def __init__(self, labels, portion: float) -> None:
        if not 0.0 < portion <= 1.0:
            raise ValueError(f"portion must be in (0, 1], got {portion}")
        self.portion = portion

        groups: dict[int, list[int]] = {}
        for idx, label in enumerate(labels):
            groups.setdefault(int(label), []).append(idx)
        self.groups = groups

    def _class_take(self, class_size: int) -> int:
        return max(1, round(self.portion * class_size))

    def __iter__(self):
        selected: list[int] = []
        for indices in self.groups.values():
            k = self._class_take(len(indices))
            pool = torch.randperm(len(indices))[:k]
            selected.extend(indices[i] for i in pool.tolist())
        # Shuffle the concatenation so consecutive batches mix classes
        # instead of walking class by class.
        order = torch.randperm(len(selected))
        return iter([selected[i] for i in order.tolist()])

    def __len__(self) -> int:
        return sum(self._class_take(len(g)) for g in self.groups.values())
