"""Resolve ``batch_size = "auto"`` by probing the largest fitting batch.

The probe runs one real training or validation step for each candidate batch
size. The first ``n`` examples are taken from the dataset, collated with the
loader's collate function, and moved through the strategy's normal device and
numerics path. A CUDA (or other recoverable) OOM shrinks the search range; any
other exception propagates.

Only the largest fitting size is selected. There is no throughput tuning and
no headroom margin: padded or truncated batches bound the memory use, so the
largest batch that completes a step is the value the run keeps.
"""

from __future__ import annotations

import copy
import gc
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from logging import getLogger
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


def _is_oom(error: BaseException) -> bool:
    """True for a recoverable out-of-memory error.

    CUDA exposes a dedicated exception. Some backends (MPS, older torch
    builds) only raise ``RuntimeError("... out of memory ...")``. CPU host OOM
    arrives as ``MemoryError`` and is not always recoverable, but catching it
    here lets the search try a smaller batch before the process dies.
    """
    backends = (torch, getattr(torch, "cuda", None), getattr(torch, "mps", None))
    for module in backends:
        if module is None:
            continue
        oom_type = getattr(module, "OutOfMemoryError", None)
        if isinstance(oom_type, type) and isinstance(error, oom_type):
            return True
    if isinstance(error, MemoryError):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def _clear_memory() -> None:
    """Drop references and return cached device memory to the allocator."""
    gc.collect()
    cuda = getattr(torch, "cuda", None)
    if cuda is not None:
        try:
            if cuda.is_available():
                cuda.empty_cache()
        except Exception:  # pragma: no cover - backend probe failure
            logger.debug("torch.cuda.empty_cache failed", exc_info=True)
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
        _restore(strategy, state)


def find_largest_batch_size(
    probe: Callable[[int], None],
    *,
    upper: int,
) -> int:
    """Find the largest size in ``[1, upper]`` whose probe does not OOM.

    Grow powers of two until the first failure, then binary search between the
    last success and that failure. If every power fits, test ``upper`` itself.
    The search assumes memory use is monotonic in batch size, which holds for
    the padded or truncated batches these datasets emit.
    """
    if upper < 1:
        raise ValueError("auto batch size: upper bound must be at least 1")

    low = 0
    high = 1
    while high <= upper:
        try:
            probe(high)
        except Exception as error:
            if not _is_oom(error):
                raise
            _clear_memory()
            break
        low = high
        high *= 2

    if low == 0:
        raise RuntimeError(
            "auto batch size: even a batch of 1 does not fit on this device"
        )

    if high > upper:
        if low == upper:
            return upper
        try:
            probe(upper)
        except Exception as error:
            if not _is_oom(error):
                raise
            _clear_memory()
            high = upper
        else:
            return upper

    while low + 1 < high:
        mid = (low + high) // 2
        try:
            probe(mid)
        except Exception as error:
            if not _is_oom(error):
                raise
            _clear_memory()
            high = mid
        else:
            low = mid
    return low


def resolve_batch_size(
    *,
    configured: BatchSize,
    dataset: Dataset[T_Batch],
    strategy: _ProbeStrategy,
    training: bool,
    collate_fn: Callable[[list[T_Batch]], T_Batch] | None = None,
) -> int:
    """Return the configured integer or probe for the largest fitting size.

    ``training`` selects a full optimizer step or a no-grad validation step.
    Train and validation loaders are probed separately because their memory
    profiles differ.
    """
    if not is_auto_batch_size(configured):
        return int(configured)

    upper = len(dataset)  # type: ignore[arg-type]
    split = "train" if training else "val"
    logger.info(
        "auto batch size: probing %s split up to %d examples", split, upper
    )

    def probe(size: int) -> None:
        logger.debug("auto batch size: probing %s batch_size=%d", split, size)
        _probe_once(
            strategy=strategy,
            dataset=dataset,
            size=size,
            training=training,
            collate_fn=collate_fn,
        )

    resolved = find_largest_batch_size(probe, upper=upper)
    logger.info(
        "auto batch size: %s split resolved batch_size=%d", split, resolved
    )
    return resolved
