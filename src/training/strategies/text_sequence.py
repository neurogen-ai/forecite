import math
import sys
from logging import getLogger
from pathlib import Path
from typing import Protocol, TypeVar, cast

import mlflow
import torch
from rouge_score import rouge_scorer
from torch import Tensor

# from torchviz import make_dot
from data.datasets.types import TextSequenceBatch
from data.tokenisers import load_tokenizer
from training.tracking.text_showcase import (
    ComparisonRow,
    ShowcaseConfig,
    generate_from_rows,
    render_comparison_html,
    sample_indices,
)

from .base import BaseStrategy, StrategyConfig

logger = getLogger(__name__)

# Local mirror of the MLflow run artifact directory. The showcase HTML is
# written here before upload so it can be opened while a run is still going and
# survives an upload failure.
_LOCAL_ARTIFACT_ROOT = Path("./.temp/mlartifacts")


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
    ``ClassificationEvaluator._step`` logic verbatim (F1/F3). Perplexity and
    token accuracy are cheap and logged inline as scalars. The expensive
    corpus metrics (ROUGE, BLEU) are validation-only and owned by the tracker,
    which buffers the validation predictions and scores them at the epoch
    boundary.
    """

    def __init__(self, config):
        super().__init__(config)
        model_cfg = getattr(self.model, "cfg", None)
        t_name = getattr(model_cfg, "tokenizer_name", "openai/gpt-oss-120b")
        self.tokenizer = load_tokenizer(t_name)

        self.rouge = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"],
            use_stemmer=True,
        )

        # The tracker owns the validation corpus metrics; hand it the scorer
        # it decodes and scores buffered predictions with.
        self.tracker.set_scorer(self.tokenizer, self.rouge)

        # Qualitative generated-text panel settings; ``None`` means defaults.
        self.showcase_config: ShowcaseConfig = config.showcase or ShowcaseConfig()
        self._showcase_rows: list[ComparisonRow] = []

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
        """Log one batch's text metrics.

        Perplexity and token accuracy are cheap and computed inline. The
        expensive corpus metrics (ROUGE, BLEU) are validation-only and owned
        by the tracker: the batch's predictions are handed over for buffering
        and scored at the epoch boundary in
        :meth:`~training.tracking.text_autoencoder_tracker.TextAutoencoderTracker.calc_metrics`.
        """
        with torch.no_grad():
            preds = out.logits.detach().argmax(dim=-1)

        # An offset target pads its tail, so its real positions can be a
        # subset of the input's; weight the metrics by ``target_mask``.
        mask = batch.target_mask if batch.target_mask is not None else batch.mask
        n_tokens = int(mask.sum().item())
        if n_tokens == 0:
            return

        try:
            perplexity = math.exp(loss_item)
        except OverflowError:
            perplexity = math.inf
        self.tracker.log_metric(f"{prefix}_perplexity", perplexity, n_tokens)

        correct = int(((preds == batch.y) & mask).sum().item())
        self.tracker.log_metric(
            f"{prefix}_token_accuracy", correct / n_tokens, n_tokens
        )

        # The tracker ignores the train prefix; validation predictions are
        # buffered for epoch-end corpus ROUGE/BLEU.
        self.tracker.buffer_predictions(
            prefix=prefix, preds=preds, targets=batch.y
        )

    def showcase(self, *, dataset, epoch: int | None = None) -> None:
        """Render one comparison panel for ``epoch`` and upload it.

        Triggered by the engine at the end of validation, before the tracker's
        corpus scoring (which can be slow on large validation sets). Each call
        generates its own rows and immediately flushes an HTML artifact named
        for ``epoch``, so repeated evals produce one artifact each instead of
        overwriting a single file. Never raises: a showcase failure must not
        fail the run.
        """
        config = self.showcase_config
        if not config.enabled:
            return
        model_cfg = getattr(self.model, "cfg", None)
        if getattr(model_cfg, "tokenizer_name", None) is None:
            logger.warning(
                "text showcase skipped: model declares no tokenizer_name"
            )
            return
        try:
            with_config = getattr(dataset, "with_config", None)
            showcase_dataset = (
                with_config(pad=False, truncate=False, silent=True)
                if callable(with_config)
                else dataset
            )
            indices = sample_indices(
                showcase_dataset, config.n_examples, seed=config.seed
            )
            if not indices:
                return
            with self.numerics_context():
                rows = generate_from_rows(
                    self.model,
                    self.tokenizer,
                    showcase_dataset,
                    indices,
                    mode=config.mode,
                    target_offset=config.target_offset,
                    n_prompt_tokens=config.n_prompt_tokens,
                    max_new_tokens=config.max_new_tokens,
                    epoch=epoch,
                )
            self._showcase_rows.extend(rows)
        except Exception:
            logger.exception(
                "text showcase failed for epoch %s; continuing", epoch
            )
            return
        self._flush_showcase(epoch=epoch)

    def close(self) -> None:
        """Defensively flush any staged rows, then release resources.

        :meth:`showcase` now flushes per epoch, so this is normally a no-op
        flush; it still covers callers that stage rows without flushing.
        """
        self._flush_showcase()
        super().close()

    def _flush_showcase(self, *, epoch: int | None = None) -> None:
        """Render the staged rows into one HTML artifact on the active run.

        The document is first written to a persistent local copy that mirrors
        the run artifact directory
        (``_LOCAL_ARTIFACT_ROOT/<experiment_id>/<run_id>/artifacts/
        <artifact_dir>/comparisons-epoch<epoch>.html``, or ``comparisons.html``
        when ``epoch`` is None), then uploaded. The epoch in the name keeps one
        artifact per eval epoch instead of overwriting one file. Writing before
        the upload keeps the file on disk while the run is still going and
        leaves it in place even if ``log_artifact`` fails.
        """
        rows = self._showcase_rows
        if not rows:
            return
        try:
            run = mlflow.active_run()
            if run is None:
                logger.warning(
                    "No active MLflow run; dropping %d showcase rows", len(rows)
                )
                return
            document = render_comparison_html(
                rows,
                title=f"{type(self.model).__name__} text showcase",
                subtitle=(
                    "Original is the aligned training target; generated is the "
                    "model's output. Differences are tinted."
                ),
            )
            filename = (
                f"comparisons-epoch{epoch}.html"
                if epoch is not None
                else "comparisons.html"
            )
            path = (
                _LOCAL_ARTIFACT_ROOT
                / str(run.info.experiment_id)
                / str(run.info.run_id)
                / "artifacts"
                / self.showcase_config.artifact_dir
                / filename
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(document, encoding="utf-8")
            logger.info("text showcase artifact written to %s", path)
            mlflow.log_artifact(
                str(path),
                artifact_path=self.showcase_config.artifact_dir,
            )
        except Exception:
            logger.exception("failed to write text showcase artifact")
        finally:
            rows.clear()

    def training_step(self, batch: TextSequenceBatch) -> float:
        """One training step: forward, backward, optimizer step, logging."""
        self.model.train()

        #        handles = []
        #        for name, module in self.model.named_modules():
        #            if name:
        #                handles.append(module.register_full_backward_hook(make_hook(name)))
        #
        batch = self.move_to_device(batch)

        with self.numerics_context():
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

        with torch.no_grad(), self.numerics_context():
            out = cast(_ForwardOutput, self.model.forward(batch))
            loss = self.loss_fn(out, batch)
            loss_cpu = loss.detach().clone()

        loss_cpu_item = loss_cpu.item()
        self.tracker.log_metric("val_loss", loss_cpu_item, _batch_size(batch))
        self._log_text_metrics("val", out, batch, loss_cpu_item)

        return loss_cpu_item
