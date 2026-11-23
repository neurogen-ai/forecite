"""Text autoencoder metric tracker.

Text-sequence models emit per-token logits of shape ``(B, T, V)``. Buffering
those as tracker stores for epoch-end reduction costs ``B * T * V`` floats per
batch and grows with the vocabulary, so this tracker deliberately buffers
nothing: :meth:`TextAutoencoderTracker.calc_metrics` returns immediately.

Text-reconstruction metrics (perplexity, token accuracy, ROUGE, BLEU) are
instead reduced to scalars and fed straight into the scalar metric store via
:meth:`~training.tracking.metric_tracker.MetricTracker.log_metric`: the
strategy computes the argmax inline and hands the rest to a background worker
(:mod:`training.tracking.text_metrics_worker`). The engine drains the worker
before ``report`` and aggregates the scalars like any other tracker's.
"""

from pathlib import Path
from typing import ClassVar, override

import torch

from .metric_tracker import MetricTracker


class TextAutoencoderTracker(MetricTracker):
    """Metric tracker for text-sequence autoencoders.

    Holds no tensor stores: the logits, probabilities and targets the other
    trackers gather all scale with the token vocabulary and are too large for
    text sequences. The strategy computes its metrics on a background worker
    and logs them as scalars, so epoch reduction is a weighted average over
    scalars only.
    """

    store_names: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        export: bool = False,
        export_loc: Path | None = None,
    ) -> None:
        super().__init__(
            device=device,
            dtype=dtype,
            export=export,
            export_loc=export_loc,
        )

    @override
    def calc_metrics(
        self,
        *,
        prefix: str,
        step: int,
    ) -> None:
        """No-op: text-sequence logits are too large to buffer for reduction.

        Perplexity and friends are reduced to scalars by the strategy's
        background worker and logged through ``log_metric``; ``report``
        aggregates those scalar entries without ever gathering a tensor store.
        """
        return
