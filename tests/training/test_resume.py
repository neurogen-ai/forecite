"""Resume determinism: RNG capture/restore, checkpoint persistence, replay.

A resumed run must reproduce the batches the uninterrupted run would have
produced after the checkpoint: same sampler indices and same per-sample
truncation offsets. The checkpoint carries the process-global RNG state, which
is why ``capture_rng_state``/``restore_rng_state`` exist. Worker RNG is
deliberately not captured: offsets are a pure function of
``(trunc_seed, epoch, index)`` and each loader gets a dedicated generator so
the main-process stream stays sampler + model only.
"""

from __future__ import annotations

import logging
import random
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

import neurogen.training.engine as engine_module
from neurogen.data.datasets.truncation import random_truncation_offset
from neurogen.training.checkpointing import (
    Checkpoint,
    CheckpointRef,
    LocalArtifactProcessor,
    capture_rng_state,
    restore_rng_state,
)
from neurogen.training.engine import Engine
from neurogen.training.pipeline.train import (
    _install_rng_isolation,
    _log_resume_context,
)


class TestRngCaptureRestore:
    """Every captured main-process stream replays from the snapshot."""

    def test_restore_none_is_noop(self) -> None:
        torch.manual_seed(1)
        before = torch.rand(3)
        torch.manual_seed(1)
        restore_rng_state(None)
        assert torch.equal(torch.rand(3), before)

    def test_torch_roundtrip(self) -> None:
        torch.manual_seed(1234)
        state = capture_rng_state()
        expected = torch.rand(4)

        torch.manual_seed(999)
        _ = torch.rand(10)

        restore_rng_state(state)
        assert torch.equal(torch.rand(4), expected)

    def test_python_random_roundtrip(self) -> None:
        random.seed(1234)
        state = capture_rng_state()
        expected = [random.random() for _ in range(4)]

        random.seed(999)
        _ = [random.random() for _ in range(10)]

        restore_rng_state(state)
        assert [random.random() for _ in range(4)] == expected

    def test_numpy_roundtrip(self) -> None:
        np.random.seed(1234)
        state = capture_rng_state()
        expected = np.random.rand(4)

        np.random.seed(999)
        _ = np.random.rand(10)

        restore_rng_state(state)
        assert np.array_equal(np.random.rand(4), expected)

    def test_restore_returns_the_process_to_the_captured_streams(self) -> None:
        """Restore is exact for every captured stream, not just the next draw.

        A resumed run asks the RNG for exactly what the uninterrupted run
        would have asked; any drift between the snapshot and the restored
        process state breaks that replay.
        """
        torch.manual_seed(21)
        random.seed(21)
        np.random.seed(21)
        state = capture_rng_state()

        torch.manual_seed(99)
        random.seed(99)
        np.random.seed(99)
        _ = torch.rand(5), random.random(), np.random.rand(3)

        restore_rng_state(state)

        assert torch.equal(torch.get_rng_state(), state["torch_cpu"])
        assert random.getstate() == state["python"]
        restored_numpy = np.random.get_state()
        assert restored_numpy[0] == state["numpy"][0]
        assert np.array_equal(restored_numpy[1], state["numpy"][1])
        assert restored_numpy[2:] == state["numpy"][2:]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_restore_coerces_cuda_map_location_tensors(self) -> None:
        """A checkpoint loaded with ``map_location=cuda`` moves the RNG
        ByteTensors off CPU; restore must coerce them back or
        ``torch.set_rng_state`` raises ``TypeError``."""
        torch.manual_seed(11)
        state = capture_rng_state()
        expected_cpu_draw = torch.rand(4)
        cuda_states = [s.clone() for s in state.get("torch_cuda", [])]
        moved: dict[str, object] = {
            "torch_cpu": state["torch_cpu"].cuda(),
            "python": state["python"],
            "torch_cuda": [s.cuda() for s in cuda_states],
        }
        if "numpy" in state:
            moved["numpy"] = state["numpy"]

        torch.manual_seed(999)
        restore_rng_state(moved)  # type: ignore[arg-type]

        assert torch.equal(torch.get_rng_state(), state["torch_cpu"])
        assert torch.equal(torch.rand(4), expected_cpu_draw)
        for restored, original in zip(torch.cuda.get_rng_state_all(), cuda_states):
            assert torch.equal(restored, original)


class TestLocalCheckpointPersistence:
    """A local checkpoint carries the RNG state through save/load."""

    def test_local_checkpoint_persists_rng(self, tmp_path) -> None:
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


class TestRngIsolation:
    """Loader seeding stays off the process-global RNG."""

    def test_install_rng_isolation_sets_generator_and_trunc_seed(self) -> None:
        dataset = SimpleNamespace(trunc_seed=0)
        loader = SimpleNamespace(dataset=dataset, generator=None)
        exp = SimpleNamespace(seed=42, train_loader=loader, val_loader=loader)

        _install_rng_isolation(exp)

        assert isinstance(loader.generator, torch.Generator)
        assert dataset.trunc_seed == 42

    def test_install_rng_isolation_noop_without_seed(self) -> None:
        loader = SimpleNamespace(dataset=object(), generator=None)
        exp = SimpleNamespace(seed=None, train_loader=loader, val_loader=loader)

        _install_rng_isolation(exp)

        assert loader.generator is None


class _EpochCounter:
    """Stand-in for the dataset's shared ``multiprocessing.Value``."""

    def __init__(self) -> None:
        self.value = 0


class _TruncatingDataset(Dataset):
    """Yields ``(x, y)`` where ``y`` is the deterministic truncation offset."""

    def __init__(
        self, n: int = 40, max_len: int = 4, trunc_seed: int = 1234
    ) -> None:
        self.n = n
        self.max_len = max_len
        self.trunc_seed = trunc_seed
        self.epoch_counter = _EpochCounter()

    def set_epoch(self, epoch: int) -> None:
        self.epoch_counter.value = epoch

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        offset = random_truncation_offset(
            seed=self.trunc_seed,
            epoch=self.epoch_counter.value,
            index=idx,
            length=self.max_len + 5,
            max_len=self.max_len,
        )
        return torch.tensor([idx]), torch.tensor([offset])


class _Batch:
    __slots__ = ("x", "y")

    def __init__(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.x = x
        self.y = y


def _collate(items: list[tuple[torch.Tensor, torch.Tensor]]) -> _Batch:
    # The engine's progress accounting reads ``batch.x``; keep that contract.
    return _Batch(
        x=torch.cat([x for x, _ in items]),
        y=torch.cat([y for _, y in items]),
    )


class _RecordingStrategy:
    def __init__(self, log: list[tuple[int, list[int], list[int]]]) -> None:
        self._log = log
        self._epoch = 0
        self.scheduler = SimpleNamespace(state_dict=lambda: {}, step=lambda: None)
        self.optimizer = SimpleNamespace(state_dict=lambda: {})

    def start_epoch(self, *, epoch: int) -> None:
        self._epoch = epoch

    def training_step(self, batch: _Batch) -> float:
        self._log.append((self._epoch, batch.x.tolist(), batch.y.tolist()))
        return 0.0

    def scheduler_step(self) -> None:
        return None

    def flush_metrics(self) -> None:
        return None

    def validation_step(self, batch: _Batch) -> None:
        return None

    def close(self) -> None:
        return None


class _EmptyTracker:
    def calc_metrics(self, *, prefix: str, step: int) -> None:
        return None

    def report(self, *, progress_bar: Any, epoch: int) -> dict[str, float]:
        return {}

    def clear(self) -> None:
        return None


class _CapturingCheckpoints:
    def __init__(self) -> None:
        self.rng_by_epoch: dict[int, dict[str, Any]] = {}

    def save(self, *, state: Any, run_id: str, experiment_id: str) -> str:
        self.rng_by_epoch[state.epoch] = state.rng
        return "checkpoint"


def _make_experiment(
    *,
    dataset: Dataset,
    epochs: int,
    seed: int,
    log: list[tuple[int, list[int], list[int]]],
    num_workers: int = 0,
) -> SimpleNamespace:
    sampler = RandomSampler(dataset, num_samples=18)
    loader = DataLoader(
        dataset,
        batch_size=3,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=_collate,
    )
    # Mirrors ``_install_rng_isolation``: keep the base-seed draw off the
    # global RNG so the checkpointed sampler stream is authoritative.
    loader.generator = torch.Generator().manual_seed(seed)
    return SimpleNamespace(
        seed=seed,
        epochs=epochs,
        checkpoint_interval=1,
        eval_interval=0,
        train_loader=loader,
        val_loader=loader,
        model=SimpleNamespace(state_dict=lambda: {}),
        strategy=_RecordingStrategy(log),
        tracker=_EmptyTracker(),
        checkpoints=_CapturingCheckpoints(),
    )


@pytest.fixture(autouse=True)
def _silence_mlflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_module, "log_lrs", lambda *a, **k: None)
    monkeypatch.setattr(engine_module.mlflow, "log_metrics", lambda *a, **k: None)
    monkeypatch.setattr(engine_module.mlflow, "log_metric", lambda *a, **k: None)
    monkeypatch.setattr(engine_module.mlflow, "set_tag", lambda *a, **k: None)


class TestResumeDeterminism:
    """A resumed run replays exactly what the uninterrupted run did next."""

    def test_resume_reproduces_post_checkpoint_batches(self) -> None:
        total_epochs, resume_from = 6, 3
        seed = 2024

        torch.manual_seed(seed)
        reference_log: list[tuple[int, list[int], list[int]]] = []
        reference = _make_experiment(
            dataset=_TruncatingDataset(),
            epochs=total_epochs,
            seed=seed,
            log=reference_log,
        )
        _ = Engine(experiment=reference, runtime=None, progress=None).fit(
            start_epoch=1, run_id="reference", experiment_id="exp-1"
        )
        rng = reference.checkpoints.rng_by_epoch[resume_from]

        torch.manual_seed(seed + 1)  # unrelated state; must be overwritten
        resumed_log: list[tuple[int, list[int], list[int]]] = []
        resumed = _make_experiment(
            dataset=_TruncatingDataset(),
            epochs=total_epochs,
            seed=seed,
            log=resumed_log,
        )
        restore_rng_state(rng)
        _ = Engine(experiment=resumed, runtime=None, progress=None).fit(
            start_epoch=resume_from + 1, run_id="resumed", experiment_id="exp-1"
        )

        expected_tail = [row for row in reference_log if row[0] > resume_from]
        assert expected_tail
        assert resumed_log == expected_tail

    def test_epochs_is_the_absolute_final_epoch(self) -> None:
        log: list[tuple[int, list[int], list[int]]] = []
        experiment = _make_experiment(
            dataset=_TruncatingDataset(),
            epochs=5,
            seed=2024,
            log=log,
        )

        _ = Engine(experiment=experiment, runtime=None, progress=None).fit(
            start_epoch=3, run_id="resumed", experiment_id="exp-1"
        )

        # ``training_step`` logs every batch, so collapse the repeated epoch
        # values while preserving their execution order.
        epochs = [epoch for epoch, _x, _y in log]
        assert list(dict.fromkeys(epochs)) == [3, 4, 5]

    def test_dedicated_generator_keeps_base_seed_off_global_rng(self) -> None:
        dataset = _TruncatingDataset()
        sampler = RandomSampler(dataset, num_samples=18)
        loader = DataLoader(
            dataset,
            batch_size=3,
            sampler=sampler,
            num_workers=2,
            collate_fn=_collate,
        )
        loader.generator = torch.Generator().manual_seed(0)

        torch.manual_seed(0)
        list(loader)
        with_generator = torch.get_rng_state()

        torch.manual_seed(0)
        list(sampler)
        sampler_only = torch.get_rng_state()

        assert torch.equal(with_generator, sampler_only)


class TestResumeLogging:
    """The resume log makes seed and RNG-state lineage discoverable."""

    def test_reports_seed_and_rng_state(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        job = SimpleNamespace(load_id="run-x", load_epoch=3, model_only=False)
        exp = SimpleNamespace(seed=7)
        checkpoint = Checkpoint(
            model={}, optimizer=None, scheduler=None, epoch=3, rng={"torch_cpu": None}
        )

        with caplog.at_level(
            logging.INFO, logger="neurogen.training.pipeline.train"
        ):
            _log_resume_context(
                job=job, exp=exp, checkpoint=checkpoint, start_epoch=4
            )

        assert "run_id=run-x" in caplog.text
        assert "start_epoch=4" in caplog.text
        assert "seed=7" in caplog.text
        assert "rng_state=restored" in caplog.text

    def test_warns_when_rng_absent(self, caplog: pytest.LogCaptureFixture) -> None:
        job = SimpleNamespace(load_id="run-y", load_epoch=1, model_only=True)
        exp = SimpleNamespace(seed=None)
        checkpoint = Checkpoint(
            model={}, optimizer=None, scheduler=None, epoch=1, rng=None
        )

        with caplog.at_level(
            logging.INFO, logger="neurogen.training.pipeline.train"
        ):
            _log_resume_context(
                job=job, exp=exp, checkpoint=checkpoint, start_epoch=2
            )

        assert "rng_state=absent" in caplog.text
        assert any(record.levelno == logging.WARNING for record in caplog.records)
        assert "no RNG state" in caplog.text
        assert "seed None" in caplog.text
