"""Text autoencoder metric tracker.

Text-sequence models emit per-token logits of shape ``(B, T, V)``. Buffering
those as tracker stores for epoch-end reduction costs ``B * T * V`` floats per
batch and grows with the vocabulary, so this tracker never stores logits.

Training text metrics are cheap and stay inline in the strategy: perplexity
and token accuracy are reduced to scalars per batch and logged through
:meth:`~training.tracking.metric_tracker.MetricTracker.log_metric`. The
expensive corpus metrics (ROUGE, BLEU) are validation-only and owned here. The
strategy hands over each validation batch's predictions through
:meth:`TextAutoencoderTracker.buffer_predictions`; ``calc_metrics`` decodes and
scores the whole validation corpus at the epoch boundary. Training predictions
are never buffered or scored.
"""

from logging import getLogger
from pathlib import Path
from typing import ClassVar, override

import numpy as np
import torch
from sacrebleu import corpus_bleu
from torch import Tensor

from .metric_tracker import MetricTracker, _TextScorer, _TokenDecode

logger = getLogger(__name__)


class TextAutoencoderTracker(MetricTracker):
    """Metric tracker for text-sequence autoencoders.

    Holds no logit stores. Cheap per-batch scalars arrive via ``log_metric``;
    validation predictions are buffered through :meth:`buffer_predictions` and
    reduced to corpus ROUGE/BLEU by :meth:`calc_metrics`. Training metrics are
    the strategy's own and never reach the buffers.

    ``corpus_metrics=False`` disables the val-only corpus buffer and scoring:
    ROUGE/BLEU are the tracker's only expensive metrics, so this is the switch
    for runs that do not need them.
    """

    store_names: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        corpus_metrics: bool = True,
        export: bool = False,
        export_loc: Path | None = None,
    ) -> None:
        """Build the tracker; ``corpus_metrics=False`` disables ROUGE/BLEU.

        The flag gates the tracker's only expensive metrics. With it off,
        validation predictions are never buffered and ``calc_metrics`` never
        decodes or scores the corpus. The cheap scalars logged through
        ``log_metric`` are unaffected.
        """
        super().__init__(
            device=device,
            dtype=dtype,
            export=export,
            export_loc=export_loc,
        )
        self.corpus_metrics = corpus_metrics
        # Validation predictions awaiting epoch-end corpus scoring. Training
        # predictions are never appended (see ``buffer_predictions``).
        self._token_buffer: list[Tensor] = []
        self._target_buffer: list[Tensor] = []
        self._tokenizer: _TokenDecode | None = None
        self._rouge: _TextScorer | None = None

    @override
    def set_scorer(self, tokenizer: _TokenDecode, rouge: _TextScorer) -> None:
        """Store the tokenizer and scorer ``calc_metrics`` decodes with."""
        self._tokenizer = tokenizer
        self._rouge = rouge

    @override
    def buffer_predictions(
        self,
        *,
        prefix: str,
        preds: Tensor,
        targets: Tensor,
    ) -> None:
        """Buffer one batch's predictions for epoch-end corpus scoring.

        Hardcoded validation-only: training text metrics are the strategy's
        own (perplexity and token accuracy) and are never buffered here. A
        ``corpus_metrics=False`` tracker retains nothing.
        """
        if prefix != "val":
            return
        if not self.corpus_metrics:
            return
        self._token_buffer.append(preds.detach().cpu())
        self._target_buffer.append(targets.detach().cpu())

    @override
    def clear(self) -> None:
        """Reset scalar stores and drop any buffered validation predictions."""
        super().clear()
        self._token_buffer.clear()
        self._target_buffer.clear()

    @override
    def calc_metrics(
        self,
        *,
        prefix: str,
        step: int,
    ) -> None:
        """Score the buffered validation corpus with ROUGE and BLEU.

        Hardcoded validation-only. The buffers are dropped after scoring; the
        metric store is left intact so ``report`` can still aggregate the
        scalars logged here. A ``corpus_metrics=False`` tracker skips scoring
        even if buffers were somehow populated.
        """
        if prefix != "val":
            return
        if not self.corpus_metrics:
            return
        if not self._token_buffer or not self._target_buffer:
            return
        if self._tokenizer is None or self._rouge is None:
            logger.warning(
                "TextAutoencoderTracker.calc_metrics called without a scorer; "
                "skipping val corpus ROUGE/BLEU"
            )
            return

        preds = torch.cat(self._token_buffer)
        targets = torch.cat(self._target_buffer)
        pred_text = self._tokenizer.batch_decode(preds, skip_special_tokens=True)
        target_text = self._tokenizer.batch_decode(targets, skip_special_tokens=True)
        scores = [self._rouge.score(t, p) for p, t in zip(pred_text, target_text)]
        weight = len(scores)
        if weight == 0:
            return

        for name in ("rouge1", "rouge2", "rougeL"):
            self.log_metric(
                f"val_{name}_f1",
                float(np.mean([s[name].fmeasure for s in scores])),
                weight,
            )
        self.log_metric(
            "val_bleu",
            corpus_bleu(pred_text, [target_text]).score,
            weight,
        )

        self._token_buffer.clear()
        self._target_buffer.clear()
