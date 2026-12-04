"""Resolve ``batch_size = "auto"`` by probing the largest fitting divisor.

The probe runs one real training or validation step for each candidate batch
size. The first ``n`` examples are taken from the dataset, collated with the
loader's collate function, and moved through the strategy's normal device and
numerics path. Expected memory failures are quiet. Other failures are logged
with their tracebacks and the search continues to the next smaller candidate.
If the smallest candidate also fails, its original exception propagates with
the full traceback.

Candidates are divisors of ``batch_size_max`` between ``batch_size_auto_base``
and that maximum. Handing the accumulation examples in as ``batch_size_max``
means every accepted batch divides the target, so the derived accumulation
steps keep the effective batch exactly at the declared value.

The first fitting divisor establishes the upper bound, then the next smaller
candidate is selected as a fixed one-candidate headroom margin. There is no
throughput tuning. The smallest candidate is kept when there is no smaller
divisor to use.
"""

from __future__ import annotations

import copy
import gc
import traceback
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from logging import getLogger
from math import isqrt
from typing import Any, Literal, Protocol, TypeVar

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import Dataset, default_collate

logger = getLogger(__name__)

AUTO_BATCH_SIZE = "auto"
BatchSize = int | Literal["auto"]

T_Batch = TypeVar("T_Batch")


class _ProbeStrategy(Protocol):
    """The slice of ``BaseStrategy`` the probe needs."""

    model: nn.Module
    loss_fn: nn.Module
    optimizer: Optimizer
    accumulation_steps: int

    def move_to_device(self, batch: Any) -> Any: ...

    def numerics_context(self) -> AbstractContextManager[None]: ...


class _ProbeRestoreError(RuntimeError):
    """A probe could not restore the strategy state it mutated."""


@dataclass
class _ProbeState:
    """Model, optimizer, RNG, and mode state restored after every probe."""

    model: dict[str, torch.Tensor]
    optimizer: dict[str, Any]
    rng: torch.Tensor
    cuda_rng: list[torch.Tensor] | None
    training: bool


def is_auto_batch_size(value: object) -> bool:
    """True when ``value`` requests runtime resolution."""
    return value == AUTO_BATCH_SIZE


def _is_expected_probe_failure(error: BaseException) -> bool:
    """True for a candidate failure that means the batch did not fit."""
    cuda = getattr(torch, "cuda", None)
    oom_type = getattr(cuda, "OutOfMemoryError", None)
    if isinstance(oom_type, type) and isinstance(error, oom_type):
        return True
    if isinstance(error, MemoryError):
        return True
    if not isinstance(error, RuntimeError):
        return False
    text = str(error).lower()
    return any(
        marker in text
        for marker in (
            "out of memory",
            "cublas_status_alloc_failed",
            "cudnn_status_alloc_failed",
            "cuda_error_out_of_memory",
        )
    )


def _clear_memory() -> None:
    """Drop references and return cached device memory to the allocator."""
    gc.collect()
    cuda = getattr(torch, "cuda", None)
    if cuda is not None:
        try:
            if cuda.is_available():
                cuda.synchronize()
        except Exception:  # pragma: no cover - backend probe failure
            logger.debug("torch.cuda.synchronize failed", exc_info=True)
        try:
            if cuda.is_available():
                cuda.empty_cache()
        except Exception:  # pragma: no cover - backend probe failure
            logger.debug("torch.cuda.empty_cache failed", exc_info=True)
        try:
            if cuda.is_available():
                ipc_collect = getattr(cuda, "ipc_collect", None)
                if ipc_collect is not None:
                    ipc_collect()
        except Exception:  # pragma: no cover - backend probe failure
            logger.debug("torch.cuda.ipc_collect failed", exc_info=True)
    mps = getattr(torch, "mps", None)
    if mps is not None:
        try:
            if mps.is_available():
                mps.empty_cache()
        except Exception:  # pragma: no cover - backend probe failure
            logger.debug("torch.mps.empty_cache failed", exc_info=True)


def _first_batch(
    dataset: Dataset[T_Batch],
    size: int,
    collate_fn: Callable[[list[T_Batch]], T_Batch] | None,
) -> T_Batch:
    """Collate the first ``size`` dataset examples into one probe batch."""
    available = len(dataset)  # type: ignore[arg-type]
    count = min(size, available)
    if count < 1:
        raise ValueError("auto batch size: dataset is empty")
    items = [dataset[index] for index in range(count)]
    if collate_fn is not None:
        return collate_fn(items)
    return default_collate(items)  # type: ignore[return-value]


def _host_copy(value: Any) -> Any:
    """Recursively clone optimizer state, moving tensors to the host."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: _host_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_host_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_host_copy(item) for item in value)
    return copy.deepcopy(value)


def _snapshot(strategy: _ProbeStrategy) -> _ProbeState:
    """Copy the state a probe step mutates, keeping tensors on the host.

    The model copy is a host clone, not a second device copy: probing on a GPU
    already close to its memory limit must not need another full model just to
    be able to undo the probe.
    """
    return _ProbeState(
        model={
            name: tensor.detach().to("cpu", copy=True)
            for name, tensor in strategy.model.state_dict().items()
        },
        optimizer=_host_copy(strategy.optimizer.state_dict()),
        rng=torch.get_rng_state(),
        cuda_rng=(
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
        training=strategy.model.training,
    )


def _restore(strategy: _ProbeStrategy, state: _ProbeState) -> None:
    """Undo the parameter, optimizer, RNG, and mode changes of one probe."""
    strategy.model.load_state_dict(state.model)
    strategy.optimizer.load_state_dict(state.optimizer)
    strategy.optimizer.zero_grad(set_to_none=True)
    torch.set_rng_state(state.rng)
    if state.cuda_rng is not None:
        torch.cuda.set_rng_state_all(state.cuda_rng)
    strategy.model.train(state.training)


def _training_step(strategy: _ProbeStrategy, batch: Any) -> None:
    """One forward, backward, optimizer step, and zero-grad."""
    strategy.model.train()
    batch = strategy.move_to_device(batch)
    with strategy.numerics_context():
        output = strategy.model.forward(batch)
        loss = strategy.loss_fn(output, batch)
    loss = loss / max(1, strategy.accumulation_steps)
    loss.backward()
    strategy.optimizer.step()
    strategy.optimizer.zero_grad(set_to_none=True)


def _validation_step(strategy: _ProbeStrategy, batch: Any) -> None:
    """One no-grad forward and loss evaluation."""
    strategy.model.eval()
    batch = strategy.move_to_device(batch)
    with torch.no_grad(), strategy.numerics_context():
        output = strategy.model.forward(batch)
        strategy.loss_fn(output, batch)


def _probe_once(
    *,
    strategy: _ProbeStrategy,
    dataset: Dataset[T_Batch],
    size: int,
    training: bool,
    collate_fn: Callable[[list[T_Batch]], T_Batch] | None,
) -> None:
    """Run one candidate batch and restore the pre-probe state."""
    batch = _first_batch(dataset, size, collate_fn)
    state = _snapshot(strategy)
    try:
        if training:
            _training_step(strategy, batch)
        else:
            _validation_step(strategy, batch)
    finally:
        try:
            _restore(strategy, state)
        except Exception as error:
            raise _ProbeRestoreError(
                f"auto batch size: failed to restore state after "
                f"probing batch_size={size}"
            ) from error


def _log_unexpected_failures(failures: list[str]) -> None:
    """Log one summary for unexpected candidate failures."""
    if not failures:
        return
    logger.warning(
        "auto batch size: unexpected candidate failures:\n%s",
        "\n\n".join(failures),
    )


def _divisors_in_range(value: int, minimum: int) -> list[int]:
    """Divisors of ``value`` at or above ``minimum``, largest first."""
    if value < minimum:
        return []
    divisors: set[int] = set()
    for candidate in range(1, isqrt(value) + 1):
        if value % candidate:
            continue
        other = value // candidate
        if candidate >= minimum:
            divisors.add(candidate)
        if other >= minimum:
            divisors.add(other)
    return sorted(divisors, reverse=True)


def find_largest_batch_size(
    probe: Callable[[int], None],
    *,
    maximum: int,
    minimum: int,
) -> int:
    """Find a fitting divisor of ``maximum`` with one candidate of headroom.

    Candidates are tried largest first. The first one whose probe completes
    establishes the upper bound, then the next smaller candidate is returned as
    a fixed headroom margin. The effective batch still divides ``maximum``
    exactly when the caller passes the accumulation examples as ``maximum``.
    Expected memory failures are quiet. Unexpected failures are logged with
    their tracebacks and collected for one end-of-function summary. The
    smallest candidate's original exception is re-raised if every candidate
    fails.
    """
    if minimum < 1:
        raise ValueError("auto batch size: minimum must be at least 1")
    if maximum < minimum:
        raise ValueError(
            f"auto batch size: maximum={maximum} is below minimum={minimum}"
        )
    candidates = _divisors_in_range(maximum, minimum)
    if not candidates:
        raise ValueError(
            f"auto batch size: {maximum} has no divisor at or above {minimum}"
        )

    smallest = len(candidates) - 1
    unexpected: list[str] = []
    for index, size in enumerate(candidates):
        _clear_memory()
        try:
            probe(size)
        except Exception as error:
            if isinstance(error, _ProbeRestoreError):
                _log_unexpected_failures(unexpected)
                raise

            expected = _is_expected_probe_failure(error)
            if expected:
                logger.debug(
                    "auto batch size: candidate %d did not fit: %s",
                    size,
                    error,
                )
                details = None
            else:
                details = traceback.format_exc()
                logger.warning(
                    "auto batch size: candidate %d failed unexpectedly:\n%s",
                    size,
                    details,
                )

            if index == smallest:
                for note in unexpected:
                    error.add_note(note)
                if details is not None:
                    unexpected.append(f"candidate {size}:\n{details}")
                _log_unexpected_failures(unexpected)
                raise

            if details is not None:
                unexpected.append(f"candidate {size}:\n{details}")
            continue

        selected = candidates[index + 1] if index < smallest else size
        _log_unexpected_failures(unexpected)
        _clear_memory()
        return selected

    raise AssertionError("auto batch size: candidate loop exhausted")


def resolve_batch_size(
    *,
    configured: BatchSize,
    dataset: Dataset[T_Batch],
    strategy: _ProbeStrategy,
    training: bool,
    collate_fn: Callable[[list[T_Batch]], T_Batch] | None = None,
    batch_size_auto_base: int = 16,
    batch_size_max: int | None = None,
) -> int:
    """Return the configured integer or probe for a fitting divisor with headroom.

    ``training`` selects a full optimizer step or a no-grad validation step.
    Train and validation loaders are probed separately because their memory
    profiles differ.

    ``batch_size_max`` is the target effective batch, normally the
    accumulation examples. Auto candidates are its divisors between
    ``batch_size_auto_base`` (default 16) and the maximum itself.
    """
    if not is_auto_batch_size(configured):
        return int(configured)

    if batch_size_max is None:
        raise ValueError(
            "auto batch size: batch_size_max is required, normally the "
            "accumulation examples"
        )
    if batch_size_auto_base < 1:
        raise ValueError("auto batch size: batch_size_auto_base must be positive")
    if batch_size_max < batch_size_auto_base:
        raise ValueError(
            f"auto batch size: batch_size_max={batch_size_max} is below "
            f"batch_size_auto_base={batch_size_auto_base}"
        )

    candidates = _divisors_in_range(batch_size_max, batch_size_auto_base)
    if not candidates:
        raise ValueError(
            f"auto batch size: {batch_size_max} has no divisor at or above "
            f"{batch_size_auto_base}"
        )
    split = "train" if training else "val"
    logger.info("auto batch size: %s split candidates=%s", split, candidates)

    def probe(size: int) -> None:
        logger.debug("auto batch size: probing %s batch_size=%d", split, size)
        _probe_once(
            strategy=strategy,
            dataset=dataset,
            size=size,
            training=training,
            collate_fn=collate_fn,
        )

    resolved = find_largest_batch_size(
        probe,
        maximum=batch_size_max,
        minimum=batch_size_auto_base,
    )
    logger.info(
        "auto batch size: %s split selected batch_size=%d", split, resolved
    )
    return resolved
