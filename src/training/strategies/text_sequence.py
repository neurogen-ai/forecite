import math
import sys
from pathlib import Path
from typing import Protocol, TypeVar, cast

import numpy as np
import torch
from rouge_score import rouge_scorer
from sacrebleu import corpus_bleu
from torch import Tensor
from transformers import AutoTokenizer

# from torchviz import make_dot
from data.datasets.types import TextSequenceBatch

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

    def __init__(self, config):
        super().__init__(config)
        t_name = "openai/gpt-oss-120b"
        pth = Path("./tmp/") / t_name
        if pth.exists():
            self.tokenizer = AutoTokenizer.from_pretrained(pth)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(t_name, use_fast=True)
            self.tokenizer.save_pretrained(pth)

        self.rouge = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"],
            use_stemmer=True,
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
        """Log token-level reconstruction metrics computed online.

        The ``(B, T, V)`` logits are reduced to scalars here and never enter
        a tracker store. ``loss_item`` is the token-mean cross-entropy with
        padding already ignored by the loss, so ``exp(loss)`` is the
        token-level perplexity. Weights are non-padding token counts, making
        the epoch aggregate token-weighted rather than batch-weighted.
        """
        n_tokens = int(batch.mask.sum().item())
        if n_tokens == 0:
            return

        try:
            perplexity = math.exp(loss_item)
        except OverflowError:
            perplexity = float("inf")
        self.tracker.log_metric(f"{prefix}_perplexity", perplexity, n_tokens)

        with torch.no_grad():
            preds = out.logits.detach().argmax(dim=-1)
            correct = int(((preds == batch.y) & batch.mask).sum().item())
        self.tracker.log_metric(
            f"{prefix}_token_accuracy", correct / n_tokens, n_tokens
        )

        preds_text = self.tokenizer.batch_decode(
            preds.cpu(),
            skip_special_tokens=True,
        )
        targets_text = self.tokenizer.batch_decode(
            batch.y.detach().cpu(),
            skip_special_tokens=True,
        )

        scores = [
            self.rouge.score(ref, pred) for pred, ref in zip(preds_text, targets_text)
        ]

        for name in ["rouge1", "rouge2", "rougeL"]:
            self.tracker.log_metric(
                f"{prefix}_{name}_f1",
                np.mean([s[name].fmeasure for s in scores]).item(),
                batch.x.shape[0],
            )

        # BLEU: corpus-level score for this batch
        bleu_score = corpus_bleu(
            preds_text,
            [targets_text],
        ).score

        self.tracker.log_metric(f"{prefix}_bleu", bleu_score, batch.x.shape[0])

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
