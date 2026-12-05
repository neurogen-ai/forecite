"""Main-process RNG capture/restore and checkpoint persistence.

The resumed run must reproduce the sampler stream and model dropout, so the
checkpoint carries the process-global RNG state. Worker RNG is deliberately
not captured; see ``checkpointing/rng.py``.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neurogen.training.checkpointing import (
    Checkpoint,
    CheckpointRef,
    LocalArtifactProcessor,
)
from neurogen.training.checkpointing.rng import (
    capture_rng_state,
    restore_rng_state,
)
from neurogen.training.pipeline.train import _install_rng_isolation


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
    processor = LocalArtifactProcessor(artifact_loc=tmp_path)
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
    processor.save(state=state, run_id="run-1", experiment_id="exp-1")

    loaded = processor.load(
        ref=CheckpointRef(run_id="run-1", epoch=3),
        map_location=torch.device("cpu"),
    )
    assert loaded.rng is not None

    torch.manual_seed(999)
    _ = torch.rand(10)
    restore_rng_state(loaded.rng)
    assert torch.equal(torch.rand(5), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_restore_after_cuda_map_location() -> None:
    """A checkpoint loaded with ``map_location=cuda`` moves the RNG
    ByteTensors off CPU; restore must coerce them back or
    ``torch.set_rng_state`` raises ``TypeError``."""
    torch.manual_seed(11)
    state = capture_rng_state()
    moved: dict[str, object] = {
        "torch_cpu": state["torch_cpu"].cuda(),
        "python": state["python"],
        "torch_cuda": [s.cuda() for s in state.get("torch_cuda", [])],
    }
    if "numpy" in state:
        moved["numpy"] = state["numpy"]

    restore_rng_state(moved)  # type: ignore[arg-type]


def test_install_rng_isolation_sets_generator_and_trunc_seed() -> None:
    dataset = SimpleNamespace(trunc_seed=0)
    loader = SimpleNamespace(dataset=dataset, generator=None)
    exp = SimpleNamespace(seed=42, train_loader=loader, val_loader=loader)

    _install_rng_isolation(exp)

    assert isinstance(loader.generator, torch.Generator)
    assert dataset.trunc_seed == 42


def test_install_rng_isolation_noop_without_seed() -> None:
    loader = SimpleNamespace(dataset=object(), generator=None)
    exp = SimpleNamespace(seed=None, train_loader=loader, val_loader=loader)

    _install_rng_isolation(exp)

    assert loader.generator is None
