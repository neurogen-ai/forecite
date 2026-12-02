import math
from logging import getLogger
from pathlib import Path
from typing import Protocol, TypeVar, cast

import mlflow
import torch
import torch.nn.functional as F
from rouge_score import rouge_scorer
from torch import Tensor

# from torchviz import make_dot
from neurogen.data.datasets.types import TextSequenceBatch
from neurogen.data.tokenisers import (
    BYTE_VOCAB_SIZE,
    TOKENIZER_NAME,
    is_builtin_tokenizer,
    load_tokenizer,
)
from neurogen.data.tokenisers.ref import parse_tokeniser_ref
from neurogen.training.tracking.text_showcase import (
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


def _is_byte_level_tokenizer(reference: str) -> bool:
    """True when ``reference`` names the builtin single-byte-level tokenizer.

    Only that tokenizer maps token id ``i`` to UTF-8 byte ``i`` for ``i`` in
    ``0..255``; every other tokenizer needs its tokens decoded to measure a
    byte length. Detection is by the recorded reference rather than the
    tokenizer object, whose ``name_or_path`` is empty for the code-assembled
    builtin. Both the undashed name and its dashed alias are accepted.
    """
    if not is_builtin_tokenizer(reference):
        return False
    name = parse_tokeniser_ref(reference).name
    return name in {TOKENIZER_NAME, TOKENIZER_NAME.replace("_", "-")}


def _build_bytes_per_token(tokenizer, *, byte_level: bool) -> Tensor:
    """UTF-8 byte length of every vocabulary id, specials zeroed.

    The table is the bits-per-byte denominator: special tokens (BOS/EOS/PAD)
    carry no text bytes and must not count. ``byte_level`` selects the builtin
    layout where ids ``0..255`` are exactly one byte each; decoding a lone
    byte-level token yields U+FFFD and would overcount, so that path assigns
    the known length instead. Every other token is decoded and its UTF-8
    length measured.
    """
    special_ids = [int(i) for i in tokenizer.all_special_ids]
    largest_special = max(special_ids, default=-1)
    vocab_size = max(len(tokenizer), largest_special + 1)
    table = torch.zeros(vocab_size, dtype=torch.long)
    if byte_level:
        table[:BYTE_VOCAB_SIZE] = 1
    else:
        for token_id in range(len(tokenizer)):
            if token_id in special_ids:
                continue
            token = tokenizer.convert_ids_to_tokens(token_id)
            if token is None:
                continue
            text = tokenizer.convert_tokens_to_string([token])
            table[token_id] = len(text.encode("utf-8"))
    for special_id in special_ids:
        table[special_id] = 0
    return table


class _MetricCrossEntropy:
    """Metric-only sum-reduced cross entropy for the bits-per-byte numerator.

    The training ``loss_fn`` is mean-reduced and keeps BOS/EOS, so its value
    cannot be divided by a byte count. This recomputes the *summed* nats over
    the text tokens using the same logits. It is metric-only: no parameters,
    never used for backward.
    """

    def __init__(self, ignore_index: int) -> None:
        self.ignore_index = ignore_index

    def __call__(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)).to(dtype=torch.float32),
            targets.view(-1),
            ignore_index=self.ignore_index,
            reduction="sum",
        )


def _validate_loss_config(loss_fn, tokenizer) -> None:
    """Reject a loss the inline text metrics cannot interpret.

    Perplexity is ``exp(loss)`` and the bits-per-byte numerator is a sum over
    the target mask, so the loss must be mean-reduced and must ignore exactly
    the tokenizer's pad id (the target mask is ``y != pad``). Checked once in
    the constructor, never per batch.
    """
    reduction = getattr(loss_fn, "reduction", "mean")
    if reduction != "mean":
        raise ValueError(
            "text metrics assume a mean-reduced loss (perplexity = exp(loss)); "
            f"got reduction={reduction!r}"
        )
    ignore_index = getattr(loss_fn, "ignore_index", None)
    pad_token_id = tokenizer.pad_token_id
    if ignore_index != pad_token_id:
        raise ValueError(
            "text metrics exclude padding with the loss's ignore_index, so it "
            "must equal the tokenizer pad id; got "
            f"ignore_index={ignore_index!r} and pad_token_id={pad_token_id!r}"
        )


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
        self.tokenizer_ref = t_name
        self.tokenizer = load_tokenizer(t_name)

        _validate_loss_config(self.loss_fn, self.tokenizer)

        # Bits-per-byte support. Special ids (BOS/EOS/PAD) are masked to the
        # loss's ignore id before the metric CE, so they must not count toward
        # the byte denominator either: ``bytes_per_token`` is zero for them.
        self._metric_ce = _MetricCrossEntropy(ignore_index=self.loss_fn.ignore_index)
        self._special_token_ids = torch.tensor(
            sorted(int(i) for i in self.tokenizer.all_special_ids),
            dtype=torch.long,
            device=self.device,
        )
        self.bytes_per_token = _build_bytes_per_token(
            self.tokenizer, byte_level=_is_byte_level_tokenizer(t_name)
        ).to(self.device)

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

        # Offset-target alignment, bound from the dataset by the engine before
        # training. ``None`` means "not bound"; the offset is then recovered
        # from the batch whenever the target tail is padded.
        self.dataset_offset: int | None = None

    def move_to_device(self, batch: TextSequenceBatch) -> TextSequenceBatch:
        """Move a NamedTuple batch to the strategy device via the CUDA stream."""
        batch_type = type(batch)
        with self.stream:
            moved = tuple(self._to_device(item, self.device) for item in batch)
        self.stream_sync()
        return cast(TextSequenceBatch, batch_type(*moved))  # type: ignore[call-overload]

    def bind_dataset(self, dataset: object) -> None:
        """Capture ``dataset.offset`` for the tail accuracies.

        A target that borrows right context has no padded tail, so the batch
        no longer encodes the offset. The engine hands the dataset over
        before training; ``offset`` may live on the dataset or its config.
        """
        offset = getattr(dataset, "offset", None)
        if offset is None:
            offset = getattr(getattr(dataset, "config", None), "offset", None)
        if offset is not None:
            self.dataset_offset = int(offset)

    def _log_text_metrics(
        self,
        prefix: str,
        out: _ForwardOutput,
        batch: TextSequenceBatch,
        loss_item: float,
    ) -> None:
        """Log one batch's text metrics.

        Perplexity and token accuracy are cheap and computed inline, along
        with the tail accuracies (``last-token`` and, when the batch carries
        an offset target, ``offset-tokens``). The expensive corpus metrics
        (ROUGE, BLEU) are validation-only and owned by the tracker: the
        batch's predictions are handed over for buffering and scored at the
        epoch boundary in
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

        self._log_bits_per_byte(prefix, out, batch, mask)

        # Tail accuracies. ``mask`` is the target mask, so only "predicted"
        # (real target) positions count: input-only positions and an offset
        # target's dropped tail never enter these numbers.
        n_rows = int(mask.shape[0])
        target_counts = mask.sum(dim=1)
        has_target = target_counts > 0
        n_scored_rows = int(has_target.sum().item())
        if n_scored_rows > 0:
            row_idx = torch.arange(n_rows, device=preds.device)
            # Index of the final real target per row, read from the mask
            # itself so any padding layout (not just a contiguous tail) is
            # respected. Rows with no target fall back to position 0 and are
            # masked out by ``has_target``.
            last_idx = (
                mask.shape[1]
                - 1
                - mask.flip(1).long().argmax(dim=1)
            )
            last_hit = (
                preds[row_idx, last_idx] == batch.y[row_idx, last_idx]
            ) & has_target
            self.tracker.log_metric(
                f"{prefix}_last-token-accuracy",
                int(last_hit.sum().item()) / n_scored_rows,
                n_scored_rows,
            )

            # Prefer the offset bound from the dataset: an offset target that
            # borrows right context carries no padding to infer from. Fall
            # back to recovering it from a padded target tail, where the real
            # token count drops by exactly the offset. A plain offset-0
            # autoencoder scores no offset region.
            offset = self.dataset_offset
            if offset is None and batch.target_mask is not None:
                offset = int(
                    (batch.mask.sum(dim=1) - target_counts)
                    .clamp(min=0)
                    .max()
                    .item()
                )
            if offset:
                # Rank real targets from the end (1 = last); the final
                # ``offset`` ranks are the model's next-``offset``
                # predictions. Mean over those positions, each predicted
                # token weighted equally.
                from_end = mask.flip(1).long().cumsum(dim=1).flip(1)
                tail = mask & (from_end <= offset)
                n_tail = int(tail.sum().item())
                if n_tail > 0:
                    tail_correct = int(
                        ((preds == batch.y) & tail).sum().item()
                    )
                    self.tracker.log_metric(
                        f"{prefix}_offset-tokens-accuracy",
                        tail_correct / n_tail,
                        n_tail,
                    )

        # The tracker ignores the train prefix; validation predictions are
        # buffered for epoch-end corpus ROUGE/BLEU.
        self.tracker.buffer_predictions(
            prefix=prefix, preds=preds, targets=batch.y
        )

    def _log_bits_per_byte(
        self,
        prefix: str,
        out: _ForwardOutput,
        batch: TextSequenceBatch,
        mask: Tensor,
    ) -> None:
        """Log ``{prefix}_bits_per_byte`` for this batch's text tokens.

        The numerator is the *summed* nats over text tokens only: special ids
        (BOS/EOS/PAD) are replaced by the loss's ignore id so they leave both
        the sum and the byte denominator (they are zero in
        ``bytes_per_token``). The denominator is the batch's UTF-8 byte count.
        """
        byte_lens = self.bytes_per_token[batch.y]
        specials = torch.isin(batch.y, self._special_token_ids)
        # Exclude from the CE exactly the positions excluded from the byte
        # count: padding, specials, and any token that carries no text bytes
        # (a None/empty decode in the general path). Otherwise a zero-byte
        # token would contribute CE with no bytes and inflate the metric.
        metric_mask = mask & ~specials & (byte_lens > 0)
        targets = batch.y.masked_fill(~metric_mask, self._metric_ce.ignore_index)
        n_bytes = int(byte_lens[metric_mask].sum().item())
        if n_bytes == 0:
            return
        with torch.no_grad():
            ce_sum = self._metric_ce(out.logits, targets)
        self.tracker.log_metric(
            f"{prefix}_bits_per_byte",
            float(ce_sum.item()) / (n_bytes * math.log(2)),
            n_bytes,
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
