from typing import Protocol, TypeVar, cast

import torch
from torch import Tensor

from neurogen.data.datasets.types import TokenBatch

from .base import BaseStrategy, StrategyConfig


class _ForwardOutput(Protocol):
    """Minimal protocol for the model outputs this strategy consumes.

    Logits only: the strategy neither applies a probability transform nor
    inspects the output width. Trackers derive probabilities from the stored
    logits when they need them.
    """

    logits: Tensor


T_Batch = TypeVar("T_Batch", bound=TokenBatch)


def _batch_size(batch: TokenBatch) -> int:
    """Batch size of either canonical batch type.

    ``TokenBatch`` carries its size on ``x`` (the token sequence);
    :class:`~data.datasets.types.EmbeddingBatch` has no token sequence and
    carries it on ``emb``. Everything else the strategy touches (``id``,
    ``y``, ``weight``) is shared by both NamedTuples, so this is the only
    field-name divergence.
    """
    seq = batch.x if hasattr(batch, "x") else batch.emb  # type: ignore[attr-defined]
    return int(seq.shape[0])


class ClassificationStrategy(BaseStrategy[TokenBatch]):
    """Task-agnostic classification strategy over :class:`TokenBatch`.

    Migrates the historical ``ClassificationTrainer._step`` and
    ``ClassificationEvaluator._step`` logic verbatim (F1/F3), with batch-level
    metric logging owned by the tracker. The model's selected loss owns the
    binary/multiclass distinction; the strategy only runs the shared loop and
    stores raw logits.
    """

    def move_to_device(self, batch: TokenBatch) -> TokenBatch:
        """Move a NamedTuple batch to the strategy device via the CUDA stream."""
        batch_type = type(batch)
        with self.stream:
            moved = tuple(self._to_device(item, self.device) for item in batch)
        self.stream_sync()
        return cast(TokenBatch, batch_type(*moved))  # type: ignore[call-overload]

    def _feed_ids(self, batch: TokenBatch, store_name: str) -> None:
        """Feed an id store, skipping NaN-fallback batches.

        ``return_id=False`` datasets emit scalar-NaN ids as a config fact, not
        an error, so both id feeds skip a fully-NaN batch instead of tripping
        the tracker's NaN rejection (design/tracking-stores.md rule 2).
        """
        if torch.isnan(batch.id).all():
            return
        self.tracker.process_values((batch.id.clone(),), (store_name,))

    def training_step(self, batch: TokenBatch) -> float:
        """One training step: forward, backward, optimizer step, logging."""
        self.model.train()

        self.tracker.process_values((batch.y.clone(),), ("train_y",))
        self._feed_ids(batch, "train_ids")
        batch = self.move_to_device(batch)

        with self.numerics_context():
            out = cast(_ForwardOutput, self.model.forward(batch))
            loss = self.loss_fn(out, batch)
        loss_cpu = loss.detach().clone()

        loss = loss / self.accumulation_steps
        loss.backward()

        loss_cpu_item = loss_cpu.item()
        # Guard before the optimizer step so a non-finite loss cannot poison
        # the weights and the accumulated gradients are still attached for the
        # diagnostics report.
        self.guard_finite_loss(loss_cpu_item)

        if (
            self.batch_i + 1
        ) % self.accumulation_steps == 0 or self.examples_per_epoch - _batch_size(
            batch
        ) == self._batch_steps_i:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        self.tracker.log_metric("train_loss", loss_cpu_item, _batch_size(batch))
        self.tracker.process_values(
            (out.logits.detach().clone(),),
            ("train_logits",),
        )

        assert self.epoch_i is not None
        assert self._batch_steps_i is not None
        batch_step = int(
            ((self.epoch_i - 1) * self.examples_per_epoch) + self._batch_steps_i
        )
        self.tracker.log_batch_metric(
            "train_loss-batch", loss_cpu_item, step=batch_step
        )

        self._batch_i += 1
        self._batch_steps_i += _batch_size(batch)
        self._total_steps_i += _batch_size(batch)

        return loss_cpu_item

    def validation_step(self, batch: TokenBatch) -> float:
        """One validation step: no gradients, prefix stores are ``val_*``."""
        self.model.eval()

        self.tracker.process_values((batch.y.clone(),), ("val_y",))
        self._feed_ids(batch, "val_ids")
        batch = self.move_to_device(batch)

        with torch.no_grad(), self.numerics_context():
            out = cast(_ForwardOutput, self.model.forward(batch))
            loss = self.loss_fn(out, batch)
            loss_cpu = loss.detach().clone()

        loss_cpu_item = loss_cpu.item()
        self.tracker.log_metric("val_loss", loss_cpu_item, _batch_size(batch))
        self.tracker.process_values(
            (out.logits.detach().clone(),),
            ("val_logits",),
        )

        return loss_cpu_item
