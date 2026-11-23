import math
from pathlib import Path
from typing import Literal, Protocol, cast

import numpy as np
import torch
from rouge_score import rouge_scorer
from sacrebleu import corpus_bleu
from torch import Tensor
from transformers import AutoTokenizer

from data.datasets.types import TextSequenceBatch

from .base import StrategyConfig
from .text_sequence import TextSequenceStrategy, _batch_size


class _DiffusionOutput(Protocol):
    """Model output consumed by the diffusion strategy.

    ``logits`` feeds the reconstruction loss and metrics; ``diffusion_loss``
    is the model's summed denoising term, added before ``backward``.
    """

    logits: Tensor
    diffusion_loss: Tensor | None


class DiffusionStrategyConfig(StrategyConfig):
    """Strategy settings for the diffusion RHLM variant.

    ``StrategyConfig`` forbids extra fields, so the diffusion knobs live on
    this subclass. Times are sampled independently per cycle in
    ``[time_low, time_high]``; ``n_sampling_steps`` overrides the model's
    inference schedule at runtime.
    """

    time_low: int = 1
    time_high: int | None = None
    time_sampler: Literal["uniform", "cosine_weighted"] = "uniform"
    n_sampling_steps: int | None = None


class InnerDiffusionTextSequenceStrategy(TextSequenceStrategy):
    """Text autoencoder strategy that adds the model's diffusion loss.

    Training keeps the reconstruction (cross-entropy) objective and adds the
    model's per-cycle denoising MSE before backprop, so both objectives share
    one backward pass. Validation runs the model's inference pathway, which
    uses the configured number of sampling steps.
    """

    def __init__(self, config: DiffusionStrategyConfig) -> None:
        super().__init__(config)
        self.time_low = int(config.time_low)
        self.time_sampler = config.time_sampler

        model_cfg = getattr(self.model, "cfg", None)
        model_n_steps = int(getattr(model_cfg, "n_steps", 0))
        high = (
            config.time_high
            if config.time_high is not None
            else max(model_n_steps - 1, 1)
        )
        self.time_high = int(high)
        max_time = max(model_n_steps - 1, 1)
        if not 1 <= self.time_low <= self.time_high <= max_time:
            raise ValueError(
                f"time range must satisfy 1 <= time_low <= time_high <= {max_time}, "
                f"got {self.time_low} and {self.time_high}"
            )

        if config.n_sampling_steps is not None:
            # The strategy is the runtime override point for sampling cost.
            self.model.n_sampling_steps = int(config.n_sampling_steps)

    def _sample_times(self) -> Tensor:
        """One diffusion timestep per cycle, sampled independently."""
        n_cycles = int(self.model.cfg.n_cycles)
        low, high = self.time_low, self.time_high

        if self.time_sampler == "cosine_weighted":
            weights = (1.0 - self.model.alpha_bar[low : high + 1]).float()
            total = weights.sum()
            if float(total) <= 0.0:
                probs = torch.full_like(weights, 1.0 / max(weights.numel(), 1))
            else:
                probs = weights / total
            idx = torch.multinomial(probs, num_samples=n_cycles, replacement=True)
            times = idx + low
        else:
            times = torch.randint(low, high + 1, (n_cycles,), device=self.device)

        return times.long().to(self.device)

    def training_step(self, batch: TextSequenceBatch) -> float:
        """One training step: reconstruction + diffusion loss, one backward."""
        self.model.train()

        batch = self.move_to_device(batch)

        times = self._sample_times()
        out = cast(_DiffusionOutput, self.model.forward(batch, times))
        ce_loss = self.loss_fn(out, batch)
        ce_loss_cpu = ce_loss.detach().clone()

        diffusion_loss = getattr(out, "diffusion_loss", None)
        loss = ce_loss if diffusion_loss is None else ce_loss + diffusion_loss
        loss_cpu = loss.detach().clone()

        loss = loss / self.accumulation_steps
        loss.backward()

        if (
            self.batch_i + 1
        ) % self.accumulation_steps == 0 or self.examples_per_epoch - _batch_size(
            batch
        ) == self._batch_steps_i:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        loss_cpu_item = loss_cpu.item()
        # ``loss_cpu`` is the un-divided loss; it is materialised on the host
        # for logging anyway, so check it here to avoid a pre-backward sync.
        if not math.isfinite(loss_cpu_item):
            raise RuntimeError("Loss is NaN, training collapsed")

        self.tracker.log_metric("train_loss", loss_cpu_item, _batch_size(batch))
        if diffusion_loss is not None:
            self.tracker.log_metric(
                "train_diffusion_loss",
                float(diffusion_loss.detach().item()),
                _batch_size(batch),
            )
        self._log_text_metrics("train", out, batch, ce_loss_cpu.item())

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
        """One validation step: model inference path, no gradients."""
        self.model.eval()

        batch = self.move_to_device(batch)

        with torch.no_grad():
            out = cast(_DiffusionOutput, self.model.forward(batch))
            loss = self.loss_fn(out, batch)
            loss_cpu = loss.detach().clone()
            diffusion_loss = getattr(out, "diffusion_loss", None)

        loss_cpu_item = loss_cpu.item()
        self.tracker.log_metric("val_loss", loss_cpu_item, _batch_size(batch))
        if diffusion_loss is not None:
            self.tracker.log_metric(
                "val_diffusion_loss",
                float(diffusion_loss.detach().item()),
                _batch_size(batch),
            )
        self._log_text_metrics("val", out, batch, loss_cpu_item)

        return loss_cpu_item
