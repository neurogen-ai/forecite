"""Cross entropy over classification logits, with optional class weights.

``weights`` is a ``(n_classes,)`` table. The CE kernel indexes it by each row's
target (``weights[y_n]``), so a class weight is exactly a per-example weight
derived from the target; the loss never reads ``batch.weight``. With the
default ``reduction="mean"`` the result is ``sum(w_n * l_n) / sum(w_n)`` over
the batch, so a weighted loss is a *weighted mean* NLL rather than plain NLL
with per-class multipliers, and ``ignore_index`` rows leave both numerator and
denominator. A weighted run's loss value is therefore not comparable with an
unweighted one.

The table is registered through ``nn._WeightedLoss``, so it is part of
``state_dict()`` and moves with ``loss_fn.to(device)``. If the module is never
moved, it follows the logits device and dtype at call time.
"""

from typing import Any, Protocol, override

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from neurogen.utils import component


class CEBatch(Protocol):
    y: Tensor
    weight: Tensor


class CEOutput(Protocol):
    logits: Tensor


def _validate_class_weights(weights: Tensor, n_classes: int) -> Tensor:
    """Return ``weights`` as a validated float32 ``(n_classes,)`` table.

    A wrong-length table only fails inside the CE kernel when a batch happens
    to contain an index past the end, and a negative or all-zero table makes
    the weighted mean meaningless without raising, so all of them fail here
    instead. The table is copied, so later mutation by the caller cannot change
    the loss mid-run.
    """
    table = torch.as_tensor(weights, dtype=torch.float32).detach().clone()
    if table.ndim != 1 or table.numel() != n_classes:
        raise ValueError(
            "class weights must be a (n_classes,) table: "
            f"n_classes={n_classes}, weights {tuple(table.shape)}"
        )
    if not bool(torch.isfinite(table).all()):
        raise ValueError(f"class weights must be finite; got {table.tolist()}")
    if bool((table < 0).any()):
        raise ValueError(f"class weights must be non-negative; got {table.tolist()}")
    if float(table.sum()) == 0.0:
        raise ValueError(
            "class weights must not all be zero: a batch drawn only from "
            "zero-weight classes divides by zero and returns NaN"
        )
    return table


@component
class CrossEntropyLoss(nn.CrossEntropyLoss):
    def __init__(
        self,
        n_classes: int,
        weights: Tensor | None = None,
        ignore_index: int | None = None,
    ) -> None:
        super_args: dict[str, Any] = {}
        if ignore_index is not None:
            super_args["ignore_index"] = ignore_index
        if weights is not None:
            super_args["weight"] = _validate_class_weights(weights, n_classes)
        super().__init__(**super_args)
        self.n_classes = n_classes
        self._CELoss = F.cross_entropy

    def _weight_for(self, logits: Tensor) -> Tensor | None:
        """The class table on ``logits``' device and dtype, or None.

        The loss module is never moved by the training loop, so the table is
        placed on the logits device per call. Calling ``loss_fn.to(device)``
        once makes this a no-op.
        """
        weight = self.weight
        if weight is None:
            return None
        if weight.device != logits.device or weight.dtype != logits.dtype:
            return weight.to(device=logits.device, dtype=logits.dtype)
        return weight

    @override
    def __call__(self, output: CEOutput, batch: CEBatch) -> Tensor:
        """Apply CE to classification logits shaped ``(B, n_classes)``."""
        if output.logits.ndim != 2 or output.logits.size(-1) != self.n_classes:
            raise ValueError(
                "CrossEntropyLoss expects classification logits shaped "
                f"(B, n_classes={self.n_classes}); got "
                f"{tuple(output.logits.shape)}. Use SequenceCrossEntropyLoss "
                "for (B, T, n_classes) token logits."
            )

        targets = batch.y
        if targets.ndim == 2 and targets.size(-1) == 1:
            targets = targets.squeeze(-1)
        if targets.ndim != 1 or targets.size(0) != output.logits.size(0):
            raise ValueError(
                "CrossEntropyLoss targets must have shape (B,) or (B, 1): "
                f"logits {tuple(output.logits.shape)}, targets "
                f"{tuple(batch.y.shape)}"
            )
        if torch.is_floating_point(targets) or torch.is_complex(targets):
            raise ValueError(
                "CrossEntropyLoss targets must be integer class indices; "
                f"got {batch.y.dtype}"
            )

        logits = output.logits.to(dtype=torch.float32)
        loss = self._CELoss(
            logits,
            targets,
            weight=self._weight_for(logits),
            ignore_index=self.ignore_index,
        )
        return loss
