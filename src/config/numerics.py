"""Experiment-level torch-CUDA numerics: dtype, matmul precision, bf16 reduction.

Single source of truth for the numeric contract of a run. Declared per
experiment in the gitignored ``config/experiment_configs/<stem>.py`` module,
carried on ``StrategyConfig``, and applied by ``BaseStrategy``. Torch stays off
this module's import path (docs/design/lazy-import-boundary.md): ``torch_dtype``
and ``apply`` import it in their bodies.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

DtypeName = Literal["fp32", "bf16", "fp16"]
MatMulPrecisionName = Literal["highest", "high", "medium"]

_TORCH_DTYPE_ATTR = {
    "fp32": "float32",
    "bf16": "bfloat16",
    "fp16": "float16",
}


class NumericsConfig(BaseModel):
    """The numeric contract of a run: dtype, matmul precision, bf16 reduction.

    ``allow_bf16_reduced_precision_reduction`` defaults to ``True``, matching
    PyTorch's own default, so declaring numerics is behaviour-preserving until
    an experiment flips it. Set it to ``False`` for full-precision bf16
    accumulation at some throughput cost.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dtype: DtypeName = "bf16"
    mat_mul_precision: MatMulPrecisionName = "high"
    allow_bf16_reduced_precision_reduction: bool = True

    @property
    def torch_dtype(self) -> torch.dtype:
        import torch

        return getattr(torch, _TORCH_DTYPE_ATTR[self.dtype])

    def apply(self) -> None:
        """Set the process-global torch numerics this config owns."""
        import torch

        if self.dtype == "fp16":
            logger.warning(
                "fp16 requested but the training loop has no GradScaler; "
                "gradients may underflow. Consider bf16 instead."
            )
        torch.set_float32_matmul_precision(self.mat_mul_precision)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
            self.allow_bf16_reduced_precision_reduction
        )
