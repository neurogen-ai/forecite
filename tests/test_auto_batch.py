"""Tests for the ``batch_size = "auto"`` probe."""

from __future__ import annotations

import logging
from contextlib import nullcontext

import pytest
import torch
from torch import nn

from neurogen.training import auto_batch
from neurogen.training.auto_batch import (
    find_largest_batch_size,
    is_auto_batch_size,
    resolve_batch_size,
)


class _TensorDataset:
    def __init__(self, size: int) -> None:
        self.data = torch.randn(size, 2)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.data[index]


class _SumLoss(nn.Module):
    def forward(self, output: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        return output.sum()


class _FakeStrategy:
    def __init__(
        self,
        *,
        fail_above: int | None = None,
        error: Exception | None = None,
    ) -> None:
        self.model = nn.Linear(2, 1)
        self.loss_fn = _SumLoss()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        self.accumulation_steps = 1
        self.fail_above = fail_above
        self.error = error

    def move_to_device(self, batch: torch.Tensor) -> torch.Tensor:
        if self.error is not None:
            raise self.error
        if self.fail_above is not None and batch.shape[0] > self.fail_above:
            raise RuntimeError("CUDA out of memory")
        return batch

    def numerics_context(self):
        return nullcontext()


def test_is_auto_batch_size() -> None:
    assert is_auto_batch_size("auto")
    assert not is_auto_batch_size(8)
    assert not is_auto_batch_size(None)


def test_find_largest_batch_size_returns_the_largest_fitting_divisor() -> None:
    calls: list[int] = []

    def probe(size: int) -> None:
        calls.append(size)
        if size > 40:
            raise RuntimeError("CUDA out of memory")

    assert find_largest_batch_size(probe, maximum=64, minimum=16) == 32
    assert calls == [64, 32]


def test_find_largest_batch_size_returns_the_maximum_when_it_fits() -> None:
    calls: list[int] = []

    def probe(size: int) -> None:
        calls.append(size)

    assert find_largest_batch_size(probe, maximum=64, minimum=16) == 64
    assert calls == [64]


def test_find_largest_batch_size_keeps_expected_oom_quiet(
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[int] = []

    def probe(size: int) -> None:
        calls.append(size)
        if size > 40:
            raise RuntimeError("CUDA out of memory")

    with caplog.at_level(
        logging.DEBUG, logger="neurogen.training.auto_batch"
    ):
        assert find_largest_batch_size(probe, maximum=64, minimum=16) == 32

    assert calls == [64, 32]
    assert "Traceback" not in caplog.text
    assert any(
        "candidate 64 did not fit" in record.getMessage()
        for record in caplog.records
    )


def test_find_largest_batch_size_reraises_the_smallest_failure() -> None:
    calls: list[int] = []

    def probe(size: int) -> None:
        calls.append(size)
        raise ValueError(f"probe failed at {size}")

    with pytest.raises(ValueError, match="probe failed at 16") as exc_info:
        find_largest_batch_size(probe, maximum=32, minimum=16)

    assert calls == [32, 16]
    assert exc_info.value.__traceback__ is not None
    assert any(
        "candidate 32" in note
        for note in getattr(exc_info.value, "__notes__", [])
    )


def test_find_largest_batch_size_logs_unexpected_failures(
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[int] = []

    def probe(size: int) -> None:
        calls.append(size)
        if size > 20:
            raise ValueError(f"bad batch at {size}")

    with caplog.at_level(
        logging.WARNING, logger="neurogen.training.auto_batch"
    ):
        assert find_largest_batch_size(probe, maximum=64, minimum=16) == 16

    assert calls == [64, 32, 16]
    assert "bad batch at 64" in caplog.text
    assert "Traceback" in caplog.text
    assert "unexpected candidate failures" in caplog.text


def test_find_largest_batch_size_rejects_a_maximum_below_the_minimum() -> None:
    def probe(size: int) -> None:
        raise AssertionError("probe must not run")

    with pytest.raises(ValueError, match="below minimum"):
        find_largest_batch_size(probe, maximum=8, minimum=16)


def test_expected_probe_failure_whitelist() -> None:
    assert auto_batch._is_expected_probe_failure(MemoryError())
    assert auto_batch._is_expected_probe_failure(torch.cuda.OutOfMemoryError())
    assert auto_batch._is_expected_probe_failure(
        RuntimeError("CUBLAS_STATUS_ALLOC_FAILED")
    )
    assert auto_batch._is_expected_probe_failure(
        RuntimeError("CUDNN_STATUS_ALLOC_FAILED")
    )
    assert auto_batch._is_expected_probe_failure(
        RuntimeError("CUDA error: out of memory")
    )
    assert not auto_batch._is_expected_probe_failure(
        RuntimeError("illegal memory access")
    )
    assert not auto_batch._is_expected_probe_failure(ValueError("bad batch"))


def test_find_largest_batch_size_clears_memory_before_each_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clears: list[None] = []
    calls: list[int] = []
    monkeypatch.setattr(auto_batch, "_clear_memory", lambda: clears.append(None))

    def probe(size: int) -> None:
        calls.append(size)
        if size > 40:
            raise RuntimeError("CUDA out of memory")

    assert find_largest_batch_size(probe, maximum=64, minimum=16) == 32
    assert calls == [64, 32]
    assert len(clears) == 3


def test_resolve_batch_size_passes_an_integer_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clears: list[None] = []
    monkeypatch.setattr(auto_batch, "_clear_memory", lambda: clears.append(None))
    strategy = _FakeStrategy(error=AssertionError("probe must not run"))
    assert (
        resolve_batch_size(
            configured=8,
            dataset=_TensorDataset(20),
            strategy=strategy,
            training=True,
        )
        == 8
    )
    assert clears == []


def test_resolve_batch_size_returns_the_largest_fitting_divisor() -> None:
    strategy = _FakeStrategy(fail_above=20)
    assert (
        resolve_batch_size(
            configured="auto",
            dataset=_TensorDataset(40),
            strategy=strategy,
            training=True,
            batch_size_max=32,
        )
        == 16
    )


def test_resolve_batch_size_returns_the_maximum_when_it_fits() -> None:
    strategy = _FakeStrategy()
    assert (
        resolve_batch_size(
            configured="auto",
            dataset=_TensorDataset(64),
            strategy=strategy,
            training=True,
            batch_size_max=64,
        )
        == 64
    )


def test_resolve_batch_size_aborts_on_restore_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strategy = _FakeStrategy()
    probed: list[int] = []
    first_batch = auto_batch._first_batch

    def record_first_batch(dataset, size, collate_fn):
        probed.append(size)
        return first_batch(dataset, size, collate_fn)

    def fail_restore(strategy, state):
        raise RuntimeError("restore failed")

    monkeypatch.setattr(auto_batch, "_first_batch", record_first_batch)
    monkeypatch.setattr(auto_batch, "_restore", fail_restore)

    with pytest.raises(auto_batch._ProbeRestoreError, match="restore state"):
        resolve_batch_size(
            configured="auto",
            dataset=_TensorDataset(64),
            strategy=strategy,
            training=True,
            batch_size_max=64,
        )

    assert probed == [64]


def test_resolve_batch_size_requires_a_maximum_for_auto() -> None:
    strategy = _FakeStrategy()
    with pytest.raises(ValueError, match="batch_size_max is required"):
        resolve_batch_size(
            configured="auto",
            dataset=_TensorDataset(64),
            strategy=strategy,
            training=True,
        )


def test_resolve_batch_size_rejects_a_maximum_below_the_base() -> None:
    strategy = _FakeStrategy()
    with pytest.raises(ValueError, match="below minimum"):
        resolve_batch_size(
            configured="auto",
            dataset=_TensorDataset(64),
            strategy=strategy,
            training=True,
            batch_size_max=8,
        )


def test_resolve_batch_size_restores_rng_consumed_by_the_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _RngDataset(_TensorDataset):
        def __getitem__(self, index: int) -> torch.Tensor:
            _ = torch.rand(1)
            return self.data[index]

    monkeypatch.setattr(auto_batch, "_clear_memory", lambda: None)
    strategy = _FakeStrategy()
    dataset = _RngDataset(64)
    torch.manual_seed(1234)
    before = torch.get_rng_state()
    resolve_batch_size(
        configured="auto",
        dataset=dataset,
        strategy=strategy,
        training=True,
        batch_size_max=32,
    )
    assert torch.equal(torch.get_rng_state(), before)


def test_resolve_batch_size_restores_model_weights() -> None:
    strategy = _FakeStrategy(fail_above=20)
    before = [parameter.detach().clone() for parameter in strategy.model.parameters()]
    resolve_batch_size(
        configured="auto",
        dataset=_TensorDataset(40),
        strategy=strategy,
        training=True,
        batch_size_max=32,
    )
    after = [parameter.detach().clone() for parameter in strategy.model.parameters()]
    assert all(torch.equal(left, right) for left, right in zip(before, after))


def test_resolve_batch_size_validates_without_an_optimizer_step() -> None:
    strategy = _FakeStrategy()
    before = [parameter.detach().clone() for parameter in strategy.model.parameters()]
    assert (
        resolve_batch_size(
            configured="auto",
            dataset=_TensorDataset(32),
            strategy=strategy,
            training=False,
            batch_size_max=32,
        )
        == 32
    )
    after = [parameter.detach().clone() for parameter in strategy.model.parameters()]
    assert all(torch.equal(left, right) for left, right in zip(before, after))


def test_log_resolved_batch_sizes_uses_mutable_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import mlflow

    from neurogen.training.tracking.params import log_resolved_batch_sizes

    recorded: dict[str, str] = {}
    monkeypatch.setattr(mlflow, "active_run", lambda: object())
    monkeypatch.setattr(mlflow, "set_tags", recorded.update)
    log_resolved_batch_sizes(
        train_loader=SimpleNamespace(batch_size=32),
        val_loader=SimpleNamespace(batch_size=16),
    )
    assert recorded == {
        "resolved.batch_size_train": "32",
        "resolved.batch_size_val": "16",
    }


def test_log_resolved_batch_sizes_requires_an_active_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import mlflow

    from neurogen.training.tracking.params import log_resolved_batch_sizes

    monkeypatch.setattr(mlflow, "active_run", lambda: None)
    with pytest.raises(RuntimeError, match="active MLflow run"):
        log_resolved_batch_sizes(
            train_loader=SimpleNamespace(batch_size=32),
            val_loader=SimpleNamespace(batch_size=16),
        )
