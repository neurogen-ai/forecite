import math
import sys
from pathlib import Path
from typing import Protocol, TypeVar, cast

import torch
from rouge_score import rouge_scorer
from torch import Tensor
from transformers import AutoTokenizer

# from torchviz import make_dot
from data.datasets.types import TextSequenceBatch
from data.tokenisers import is_local_tokenizer, resolve_tokenizer
from training.tracking.text_metrics_worker import (
    TextMetricsJob,
    TextMetricsWorker,
    compute_text_metrics,
)

from .base import BaseStrategy, StrategyConfig


def make_hook(name):
    def hook(module, grad_input, grad_output):
        quit = False
        for i, g in enumerate(grad_output):
            if g is not None and not torch.isfinite(g).all():
                print(f"\tNaN/Inf in grad_output: {name}, index={i}")
                quit = True
            else:
                pass
                # print(f"\t:: grad_output: {name}, {torch.sum(g)}")

        for i, g in enumerate(grad_input):
            if g is not None and not torch.isfinite(g).all():
                print(f"\tNaN/Inf in grad_input: {name}, index={i}")
        if quit:
            sys.exit(1)

    return hook


class _ForwardOutput(Protocol):
    """Minimal protocol for the model outputs this strategy consumes.

    Logits only (sub-plan 1.4.3): probabilities are derived here via a
    detached sigmoid when the tracker needs them.
    """

    logits: Tensor


T_Batch = TypeVar("T_Batch", bound=TextSequenceBatch)


def _batch_size(batch: TextSequenceBatch) -> int:
    """Batch size of either canonical batch type.

    ``TextSequenceBatch`` carries its size on ``x`` (the token sequence);
    :class:`~data.datasets.types.EmbeddingBatch` has no token sequence and
    carries it on ``emb``. Everything else the strategy touches (``id``,
    ``y``, ``weight``) is shared by both NamedTuples, so this is the only
    field-name divergence.
    """
    seq = batch.x if hasattr(batch, "x") else batch.emb  # type: ignore[attr-defined]
    return int(seq.shape[0])


class TextSequenceStrategy(BaseStrategy[TextSequenceBatch]):
    """Text-sequence reconstruction (autoencoder) strategy.

    Migrates the historical ``ClassificationTrainer._step`` and
    ``ClassificationEvaluator._step`` logic verbatim (F1/F3). Token-level
    reconstruction metrics (perplexity and token accuracy) are computed online
    from the logits and logged as scalars, because buffering ``(B, T, V)``
    logits in tracker stores is too memory intensive.
    """

    # Set in ``__init__``; the class defaults keep ``object.__new__`` test
    # instances (and the synchronous fallback) working.
    _worker: TextMetricsWorker | None = None
    _copy_stream: torch.cuda.Stream | None = None

    def __init__(self, config):
        super().__init__(config)
        model_cfg = getattr(self.model, "cfg", None)
        t_name = getattr(model_cfg, "tokenizer_name", "openai/gpt-oss-120b")
        pth = Path("./tmp/") / t_name
        if is_local_tokenizer(t_name):
            # Always rebuild local tokenizers; the ./tmp cache is for Hub
            # downloads and a stale local build would otherwise win.
            self.tokenizer = resolve_tokenizer(t_name)
        elif pth.exists():
            self.tokenizer = AutoTokenizer.from_pretrained(pth)
        else:
            self.tokenizer = resolve_tokenizer(t_name)
            self.tokenizer.save_pretrained(pth)

        self.rouge = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"],
            use_stemmer=True,
        )

        self._worker = TextMetricsWorker(
            tokenizer=self.tokenizer,
            rouge=self.rouge,
            tracker=self.tracker,
        )
        # Dedicated D2H stream for the metrics copy, distinct from the H2D
        # stream (``self.stream``) and the compute stream.
        self._copy_stream = (
            torch.cuda.Stream() if self.device.type == "cuda" else None
        )

    def move_to_device(self, batch: TextSequenceBatch) -> TextSequenceBatch:
        """Move a NamedTuple batch to the strategy device via the CUDA stream."""
        batch_type = type(batch)
        with self.stream:
            moved = tuple(self._to_device(item, self.device) for item in batch)
        self.stream_sync()
        return cast(TextSequenceBatch, batch_type(*moved))  # type: ignore[call-overload]

    def _log_text_metrics(
        self,
        prefix: str,
        out: _ForwardOutput,
        batch: TextSequenceBatch,
        loss_item: float,
    ) -> None:
        """Hand one batch's text metrics to the background worker.

        Only the argmax runs here: the ``(B, T, V)`` logits are reduced to
        ``(B, T)`` predictions on the main stream and copied to pinned host
        memory on ``self._copy_stream``. Decoding, ROUGE and BLEU run on the
        worker (see :mod:`training.tracking.text_metrics_worker`). When no
        worker is configured the computation runs synchronously, which keeps
        the ``object.__new__`` test harness working.
        """
        with torch.no_grad():
            preds = out.logits.detach().argmax(dim=-1)

        job = self._metrics_job(prefix, preds, batch, loss_item)
        if self._worker is None:
            compute_text_metrics(
                job.prefix,
                job.loss_item,
                job.preds,
                job.y,
                job.mask,
                job.batch_size,
                self.tokenizer,
                self.rouge,
                self.tracker,
            )
        else:
            self._worker.submit(job)

    def _metrics_job(
        self,
        prefix: str,
        preds: Tensor,
        batch: TextSequenceBatch,
        loss_item: float,
    ) -> TextMetricsJob:
        """Materialise one batch's metric inputs on the host.

        On CUDA the transfer is a non-blocking copy on ``self._copy_stream``,
        recorded behind an event the worker waits on; ``record_stream`` keeps
        the source tensors alive until the copy retires. On CPU it is a plain
        synchronous copy.
        """
        y = batch.y.detach()
        mask = batch.mask
        batch_size = int(preds.shape[0])

        copy_stream = self._copy_stream
        if copy_stream is None:
            return TextMetricsJob(
                prefix=prefix,
                loss_item=loss_item,
                preds=preds.cpu(),
                y=y.cpu(),
                mask=mask.cpu(),
                batch_size=batch_size,
            )

        preds_cpu = torch.empty(preds.shape, dtype=preds.dtype, pin_memory=True)
        y_cpu = torch.empty(y.shape, dtype=y.dtype, pin_memory=True)
        mask_cpu = torch.empty(mask.shape, dtype=mask.dtype, pin_memory=True)

        # Capture the producing stream *before* entering the copy-stream
        # context: inside it ``current_stream()`` is ``copy_stream`` and the
        # wait below would be a no-op, letting the D2H race the argmax.
        main_stream = torch.cuda.current_stream()
        event = torch.cuda.Event()
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_stream(main_stream)
            preds_cpu.copy_(preds, non_blocking=True)
            y_cpu.copy_(y, non_blocking=True)
            mask_cpu.copy_(mask, non_blocking=True)
            event.record(copy_stream)

        preds.record_stream(copy_stream)
        y.record_stream(copy_stream)
        mask.record_stream(copy_stream)

        return TextMetricsJob(
            prefix=prefix,
            loss_item=loss_item,
            preds=preds_cpu,
            y=y_cpu,
            mask=mask_cpu,
            batch_size=batch_size,
            event=event,
        )

    def flush_metrics(self) -> None:
        """Block until the background worker has logged every pending batch."""
        if self._worker is not None:
            self._worker.flush()

    def close(self) -> None:
        """Stop the background worker (idempotent)."""
        if self._worker is not None:
            self._worker.close()

    def training_step(self, batch: TextSequenceBatch) -> float:
        """One training step: forward, backward, optimizer step, logging."""
        self.model.train()

        #        handles = []
        #        for name, module in self.model.named_modules():
        #            if name:
        #                handles.append(module.register_full_backward_hook(make_hook(name)))
        #
        batch = self.move_to_device(batch)

        out = cast(_ForwardOutput, self.model.forward(batch))
        loss = self.loss_fn(out, batch)
        loss_cpu = loss.detach().clone()

        #        dot = make_dot(loss, params=dict(self.model.named_parameters()))
        #        dot.render("computation_graph", format="png", cleanup=True)
        #        quit()
        loss = loss / self.accumulation_steps
        loss.backward()

        #        for handle in handles:
        #            handle.remove()
        #
        if (
            self.batch_i + 1
        ) % self.accumulation_steps == 0 or self.examples_per_epoch - _batch_size(
            batch
        ) == self._batch_steps_i:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        loss_cpu_item = loss_cpu.item()
        # The token-mean loss is materialised on the host for logging anyway;
        # checking it here avoids a second device sync before ``backward``.
        if not math.isfinite(loss_cpu_item):
            raise RuntimeError("Loss is NaN, training collapsed")

        self.tracker.log_metric("train_loss", loss_cpu_item, _batch_size(batch))
        self._log_text_metrics("train", out, batch, loss_cpu_item)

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

    def validation_step(self, batch: TextSequenceBatch) -> float:
        """One validation step: no gradients, metrics logged under ``val_*``."""
        self.model.eval()

        batch = self.move_to_device(batch)

        with torch.no_grad():
            out = cast(_ForwardOutput, self.model.forward(batch))
            loss = self.loss_fn(out, batch)
            loss_cpu = loss.detach().clone()

        loss_cpu_item = loss_cpu.item()
        self.tracker.log_metric("val_loss", loss_cpu_item, _batch_size(batch))
        self._log_text_metrics("val", out, batch, loss_cpu_item)

        return loss_cpu_item
