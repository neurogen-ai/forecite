"""Process-global RNG capture/restore for deterministic resume.

Only main-process streams are persisted. DataLoader worker RNG is not
captured: worker-side randomness in this tree is the per-epoch random
truncation, which ``TextSequenceDataset`` derives deterministically from
``(trunc_seed, epoch, sample index)`` instead of a worker-global draw.
"""

from __future__ import annotations

import random
from logging import getLogger
from typing import Any

import torch

from neurogen.utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)


def capture_rng_state() -> dict[str, Any]:
    """Snapshot the process-global RNG streams a training run consumes."""
    state: dict[str, Any] = {
        "torch_cpu": torch.get_rng_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy is a hard dep in practice
        pass
    else:
        state["numpy"] = np.random.get_state()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    """Restore a snapshot from :func:`capture_rng_state`.

    ``None`` (pre-field checkpoints) is a no-op. CUDA state is restored only
    when the device count matches, so a CPU resume from a GPU checkpoint (or
    vice versa) still runs.

    Checkpoints are loaded with ``map_location=runtime.device``, which moves
    the RNG ByteTensors off CPU; the state is coerced back to CPU here because
    both ``torch.set_rng_state`` and ``torch.cuda.set_rng_state_all`` require
    CPU tensors.
    """
    if state is None:
        return

    torch.set_rng_state(state["torch_cpu"].cpu())
    random.setstate(state["python"])

    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        pass
    else:
        numpy_state = state.get("numpy")
        if numpy_state is not None:
            np.random.set_state(numpy_state)

    cuda_state = state.get("torch_cuda")
    if cuda_state is not None:
        devices = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if devices and len(cuda_state) == devices:
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_state])
        else:
            logger.warning(
                "Skipping CUDA RNG restore: checkpoint has %d device state(s), "
                "runtime exposes %d",
                len(cuda_state),
                devices,
            )
