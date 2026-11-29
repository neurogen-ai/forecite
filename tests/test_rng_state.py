"""Main-process RNG capture/restore and checkpoint persistence.

The resumed run must reproduce the sampler stream and model dropout, so the
checkpoint carries the process-global RNG state. Worker RNG is deliberately
not captured; see ``checkpointing/rng.py``.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from neurogen.training.checkpointing import (
    Checkpoint,
    CheckpointRef,
    LocalCheckpointProcessor,
)
from neurogen.training.checkpointing.rng import (
    capture_rng_state,
    restore_rng_state,
)


def test_restore_none_is_noop() -> None:
    torch.manual_seed(1)
    before = torch.rand(3)
    torch.manual_seed(1)
    restore_rng_state(None)
    assert torch.equal(torch.rand(3), before)


def test_torch_roundtrip() -> None:
    torch.manual_seed(1234)
    state = capture_rng_state()
    expected = torch.rand(4)

    torch.manual_seed(999)
    _ = torch.rand(10)

    restore_rng_state(state)
    assert torch.equal(torch.rand(4), expected)


def test_python_random_roundtrip() -> None:
    random.seed(1234)
    state = capture_rng_state()
    expected = [random.random() for _ in range(4)]

    random.seed(999)
    _ = [random.random() for _ in range(10)]

    restore_rng_state(state)
    assert [random.random() for _ in range(4)] == expected


def test_numpy_roundtrip() -> None:
    np.random.seed(1234)
    state = capture_rng_state()
    expected = np.random.rand(4)

    np.random.seed(999)
    _ = np.random.rand(10)

    restore_rng_state(state)
    assert np.array_equal(np.random.rand(4), expected)


def test_local_checkpoint_persists_rng(tmp_path) -> None:
    processor = LocalCheckpointProcessor(artifact_loc=tmp_path)
    torch.manual_seed(77)
    rng = capture_rng_state()
    expected = torch.rand(5)

    state = Checkpoint(
        model={},
        optimizer=None,
        scheduler=None,
        epoch=3,
        rng=rng,
    )
    processor.save(state=state, run_id="run-1")

    loaded = processor.load(
        ref=CheckpointRef(run_id="run-1", epoch=3),
        map_location=torch.device("cpu"),
    )
    assert loaded.rng is not None

    torch.manual_seed(999)
    _ = torch.rand(10)
    restore_rng_state(loaded.rng)
    assert torch.equal(torch.rand(5), expected)
