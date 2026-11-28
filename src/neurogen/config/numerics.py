"""Experiment-level torch-CUDA numerics: dtype, fp32 precision, reductions, autocast.

Single source of truth for the numeric contract of a run. Declared per
experiment in the gitignored ``neurogen/config/experiment_configs/<stem>.py``
module, carried on ``StrategyConfig``, and applied by ``BaseStrategy``. Torch
stays off this module's import path (docs/design/lazy-import-boundary.md):
``torch_dtype``, ``autocast_context`` and ``apply`` import it in their bodies.

The five precision/reduction fields default to ``None``, which means "leave the
process-global torch default in place": ``apply`` skips the setter entirely.
That is distinct from torch's ``"none"`` precision value, which is not accepted
here. Set a field to a concrete value to opt that run into a non-default numeric
contract.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, model_validator

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

DtypeName = Literal["fp32", "bf16", "fp16"]
AutocastDtypeName = Literal["bf16", "fp16"]
Fp32PrecisionName = Literal["ieee", "tf32", "bf16"]
CudnnFp32PrecisionName = Literal["ieee", "tf32"]

_TORCH_DTYPE_ATTR = {
    "fp32": "float32",
    "bf16": "bfloat16",
    "fp16": "float16",
}


class NumericsConfig(BaseModel):
    """The numeric contract of a run: dtype, fp32 precision, reductions, autocast.

    The precision and reduction fields default to ``None``: ``apply`` then skips
    the corresponding torch setter, leaving torch's own default in place. For
    matmul this is torch's default precision, which may differ from the previous
    ``mat_mul_precision="high"`` default. An experiment opts into a different
    contract by setting a concrete value. Use
    ``matmul_fp32_precision="bf16"`` plus
    ``allow_bf16_reduced_precision_reduction=False`` for full-precision bf16
    accumulation at some throughput cost.

    ``autocast`` defaults to ``False``, so the strategies' forward+loss runs
    with autocast explicitly disabled. Setting it ``True`` autocasts to
    ``autocast_dtype``, which is independent of the compute ``dtype``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dtype: DtypeName = "bf16"
    matmul_fp32_precision: Fp32PrecisionName | None = None
    cudnn_fp32_precision: CudnnFp32PrecisionName | None = None
    cudnn_conv_fp32_precision: CudnnFp32PrecisionName | None = None
    allow_bf16_reduced_precision_reduction: bool | None = None
    allow_fp16_reduced_precision_reduction: bool | None = None
    autocast: bool = False
    autocast_dtype: AutocastDtypeName = "bf16"

    @model_validator(mode="after")
    def _warn_on_footguns(self) -> "NumericsConfig":
        """Log legal-but-surprising numeric combinations at declaration time."""
        if self.autocast and self.autocast_dtype == "fp16":
            logger.warning(
                "autocast_dtype='fp16' but the training loop has no GradScaler; "
                "gradients may underflow. Consider autocast_dtype='bf16'."
            )
        if self.autocast and self.autocast_dtype == self.dtype:
            logger.warning(
                "autocast_dtype=%r matches dtype=%r; autocast is likely a no-op "
                "because the parameters already use that dtype.",
                self.autocast_dtype,
                self.dtype,
            )
        if self.autocast and self.dtype == "fp16" and self.autocast_dtype == "bf16":
            logger.warning(
                "dtype='fp16' with autocast_dtype='bf16' mixes parameter and "
                "autocast dtypes; confirm this is intentional."
            )
        if not self.autocast and "autocast_dtype" in self.model_fields_set:
            logger.warning(
                "autocast_dtype is ignored when autocast is False; the forward "
                "runs with autocast explicitly disabled."
            )
        if (
            self.cudnn_fp32_precision is not None
            and self.cudnn_conv_fp32_precision is not None
            and self.cudnn_fp32_precision != self.cudnn_conv_fp32_precision
        ):
            logger.warning(
                "cudnn_conv_fp32_precision=%r overrides "
                "cudnn_fp32_precision=%r for conv ops.",
                self.cudnn_conv_fp32_precision,
                self.cudnn_fp32_precision,
            )
        if (
            self.cudnn_fp32_precision == "ieee"
            and self.cudnn_conv_fp32_precision == "tf32"
        ):
            logger.warning(
                "cudnn conv remains TF32 despite cudnn_fp32_precision='ieee'; "
                "set cudnn_conv_fp32_precision='ieee' too for a fully IEEE run."
            )
        return self

    @property
    def torch_dtype(self) -> torch.dtype:
        import torch

        return getattr(torch, _TORCH_DTYPE_ATTR[self.dtype])

    def apply(self) -> None:
        """Set the process-global torch numerics this config owns.

        Only the fine-grained ``fp32_precision`` API is used; the legacy
        ``torch.set_float32_matmul_precision`` is deliberately not called
        because mixing the two APIs triggers torch's mixed-API warning.
        ``None`` fields are skipped, so torch's own default stays in place.
        ``cudnn_fp32_precision`` is set before ``cudnn_conv_fp32_precision``
        so the conv-specific value wins for conv ops.
        """
        import torch

        if self.dtype == "fp16":
            logger.warning(
                "dtype='fp16' but the training loop has no GradScaler; "
                "gradients may underflow. Consider bf16 instead."
            )
        if self.matmul_fp32_precision is not None:
            torch.backends.cuda.matmul.fp32_precision = self.matmul_fp32_precision
        if self.cudnn_fp32_precision is not None:
            torch.backends.cudnn.fp32_precision = self.cudnn_fp32_precision
        if self.cudnn_conv_fp32_precision is not None:
            torch.backends.cudnn.conv.fp32_precision = self.cudnn_conv_fp32_precision
        if self.allow_bf16_reduced_precision_reduction is not None:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
                self.allow_bf16_reduced_precision_reduction
            )
        if self.allow_fp16_reduced_precision_reduction is not None:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (
                self.allow_fp16_reduced_precision_reduction
            )

    @contextmanager
    def autocast_context(self, device_type: str) -> Iterator[None]:
        """Run a forward+loss region with this run's autocast policy.

        ``autocast=False`` yields an autocast-disabled region (the explicit
        ``enabled=False`` guard). ``autocast=True`` yields a region autocasting
        to ``autocast_dtype``, independent of the compute ``dtype``.
        """
        import torch

        if self.autocast:
            with torch.autocast(
                device_type,
                dtype=getattr(torch, _TORCH_DTYPE_ATTR[self.autocast_dtype]),
            ):
                yield
        else:
            with torch.autocast(device_type, enabled=False):
                yield
