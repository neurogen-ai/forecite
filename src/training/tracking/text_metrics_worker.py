"""Background worker for text-reconstruction metrics.

The text-sequence strategies emit per-token logits ``(B, T, V)``. Reducing
them to scalars (token accuracy, perplexity, ROUGE, BLEU) is pure-CPU work
that used to run inline in the training step, stalling the GPU pipeline while
the host decoded strings and scored them. This module owns the consumer side
of that work: a bounded queue of :class:`TextMetricsJob` payloads drained by
one daemon thread, so the producer only pays for the argmax and the D2H copy.

The producer (``TextSequenceStrategy._log_text_metrics``) materialises each
batch's ``preds``/``y``/``mask`` on the host -- non-blocking on CUDA, guarded
by an event the worker waits on -- and submits a job. The worker computes the
same scalars as the old inline path and appends them to the tracker. Jobs are
drained up to ``chunk_size`` at a time so a single ``batch_decode`` covers the
chunk.

Threading contract: the producer and the worker log disjoint metric names
(``*_loss`` from the step, the text metrics from the worker), and the engine
calls ``flush_metrics`` before ``report``/``clear``, so the append-only metric
store is never mutated across the epoch boundary.
"""

from __future__ import annotations

import math
import queue
import threading
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
from sacrebleu import corpus_bleu
from torch import Tensor


class _TokenDecode(Protocol):
    def batch_decode(
        self, ids: Tensor, skip_special_tokens: bool = ...
    ) -> list[str]: ...


class _Rouge(Protocol):
    def score(self, ref: str, pred: str) -> dict[str, Any]: ...


class _MetricSink(Protocol):
    def log_metric(self, name: str, value: float, weight: float | int) -> None: ...


@dataclass
class TextMetricsJob:
    """One batch's metric inputs, already resident on the host CPU.

    ``event`` is the CUDA event recorded on the copy stream after the D2H
    copies; the worker synchronises on it before reading the tensors. It is
    ``None`` on the synchronous CPU path.
    """

    prefix: str
    loss_item: float
    preds: Tensor  # long (B, T)
    y: Tensor  # long (B, T)
    mask: Tensor  # bool (B, T)
    batch_size: int
    event: torch.cuda.Event | None = None


def _log_scalars(
    *,
    prefix: str,
    loss_item: float,
    preds: Tensor,
    y: Tensor,
    mask: Tensor,
    batch_size: int,
    preds_text: list[str],
    targets_text: list[str],
    rouge: _Rouge,
    tracker: _MetricSink,
) -> None:
    """Log one batch's scalars from already-decoded text.

    Mirrors the online reduction that used to live in
    :meth:`TextSequenceStrategy._log_text_metrics`: padding is ignored by the
    loss and by ``mask``, so ``exp(loss)`` is the token-level perplexity and
    the weights are non-padding token counts (rouge/bleu weight the batch).
    """
    n_tokens = int(mask.sum())
    if n_tokens == 0:
        return

    try:
        perplexity = math.exp(loss_item)
    except OverflowError:
        perplexity = float("inf")
    tracker.log_metric(f"{prefix}_perplexity", perplexity, n_tokens)

    correct = int(((preds == y) & mask).sum())
    tracker.log_metric(f"{prefix}_token_accuracy", correct / n_tokens, n_tokens)

    scores = [rouge.score(ref, pred) for pred, ref in zip(preds_text, targets_text)]
    for name in ["rouge1", "rouge2", "rougeL"]:
        tracker.log_metric(
            f"{prefix}_{name}_f1",
            np.mean([s[name].fmeasure for s in scores]).item(),
            batch_size,
        )

    bleu_score = corpus_bleu(preds_text, [targets_text]).score
    tracker.log_metric(f"{prefix}_bleu", bleu_score, batch_size)


def compute_text_metrics(
    prefix: str,
    loss_item: float,
    preds: Tensor,
    y: Tensor,
    mask: Tensor,
    batch_size: int,
    tokenizer: _TokenDecode,
    rouge: _Rouge,
    tracker: _MetricSink,
) -> None:
    """Decode and score one batch, logging every scalar to ``tracker``.

    This is the synchronous path (CPU strategies and tests); it produces the
    same numbers as the historical inline reduction.
    """
    preds_text = tokenizer.batch_decode(preds, skip_special_tokens=True)
    targets_text = tokenizer.batch_decode(y, skip_special_tokens=True)
    _log_scalars(
        prefix=prefix,
        loss_item=loss_item,
        preds=preds,
        y=y,
        mask=mask,
        batch_size=batch_size,
        preds_text=preds_text,
        targets_text=targets_text,
        rouge=rouge,
        tracker=tracker,
    )


class TextMetricsWorker:
    """A single daemon thread draining a bounded queue of metric jobs."""

    def __init__(
        self,
        *,
        tokenizer: _TokenDecode,
        rouge: _Rouge,
        tracker: _MetricSink,
        cap: int = 8,
        chunk_size: int = 8,
    ) -> None:
        if cap < 1:
            raise ValueError("cap must be >= 1")
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")

        self._tokenizer = tokenizer
        self._rouge = rouge
        self._tracker = tracker
        self._chunk_size = chunk_size
        self._queue: queue.Queue[TextMetricsJob | None] = queue.Queue(maxsize=cap)
        self._closed = False
        # First exception raised while scoring a chunk. Kept so the daemon
        # thread survives (a dead consumer would hang the next ``flush``) and
        # reraised from ``flush``/``submit`` on the producer thread.
        self._error: BaseException | None = None
        # The consumer starts lazily on the first ``submit`` so DataLoader
        # worker forks (which inherit live threads) never race a running
        # consumer that was started in the strategy constructor.
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()

    def submit(self, job: TextMetricsJob) -> None:
        """Enqueue a job.

        Blocks when the bounded queue is full, which is the intended
        backpressure: a producer faster than the worker waits rather than
        growing memory without bound.
        """
        if self._closed:
            raise RuntimeError("text-metrics worker is closed")
        self._raise_if_failed()
        self._ensure_thread()
        self._queue.put(job)

    def _ensure_thread(self) -> None:
        if self._thread is not None:
            return
        with self._start_lock:
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="text-metrics", daemon=True
                )
                self._thread.start()

    def flush(self) -> None:
        """Block until every submitted job has been processed.

        Reraises the first error a worker job hit so a metric failure fails
        the run on the producer thread instead of being swallowed by the
        daemon thread.
        """
        self._queue.join()
        self._raise_if_failed()

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            error = self._error
            self._error = None
            raise error

    def close(self) -> None:
        """Stop the worker after draining in-flight jobs. Idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._thread is None:
            return
        self._queue.put(None)
        self._thread.join()

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                self._queue.task_done()
                return

            chunk = [job]
            stop = False
            while len(chunk) < self._chunk_size:
                try:
                    nxt = self._queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self._queue.task_done()
                    stop = True
                    break
                chunk.append(nxt)

            try:
                self._compute_chunk(chunk)
            except BaseException as exc:  # noqa: BLE001 - surface via flush()
                if self._error is None:
                    self._error = exc
            finally:
                for _ in chunk:
                    self._queue.task_done()
            if stop:
                return

    def _compute_chunk(self, chunk: list[TextMetricsJob]) -> None:
        for job in chunk:
            if job.event is not None:
                job.event.synchronize()

        same_length = len({job.preds.shape[1] for job in chunk}) == 1
        if not same_length:
            # Ragged batch lengths cannot share one decode; fall back per job.
            for job in chunk:
                compute_text_metrics(
                    job.prefix,
                    job.loss_item,
                    job.preds,
                    job.y,
                    job.mask,
                    job.batch_size,
                    self._tokenizer,
                    self._rouge,
                    self._tracker,
                )
            return

        preds_all = torch.cat([job.preds for job in chunk], dim=0)
        y_all = torch.cat([job.y for job in chunk], dim=0)
        preds_text_all = self._tokenizer.batch_decode(
            preds_all, skip_special_tokens=True
        )
        targets_text_all = self._tokenizer.batch_decode(
            y_all, skip_special_tokens=True
        )

        offset = 0
        for job in chunk:
            width = job.preds.shape[0]
            _log_scalars(
                prefix=job.prefix,
                loss_item=job.loss_item,
                preds=job.preds,
                y=job.y,
                mask=job.mask,
                batch_size=job.batch_size,
                preds_text=preds_text_all[offset : offset + width],
                targets_text=targets_text_all[offset : offset + width],
                rouge=self._rouge,
                tracker=self._tracker,
            )
            offset += width
