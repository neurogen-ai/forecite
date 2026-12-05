"""Training/validation engine.

The :class:`Engine` owns the epoch and batch loops so that the CLI apps only
need to construct an :class:`Experiment` and call ``fit``.  This makes a later
cloud-execution push an Engine implementation swap rather than a rewrite of the
apps.
"""

from __future__ import annotations

from itertools import chain
from logging import getLogger
from time import perf_counter
from typing import Protocol, TypeVar

import mlflow
import torch
from rich.progress import Progress
from torch import Tensor
from torch.utils.data import DataLoader

from neurogen.config.experiment import Experiment
from neurogen.config.runtime import RunContext
from neurogen.training.callbacks.early_stop import EarlyStopper
from neurogen.training.checkpointing import Checkpoint, capture_rng_state
from neurogen.training.tracking.best_metrics import BestState, update_best
from neurogen.training.tracking.log_lrs import log_lrs
from neurogen.utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)


class _HasBatchSize(Protocol):
    """Minimal batch shape used by the engine to advance progress bars.

    Either canonical batch type satisfies it structurally: ``TokenBatch``
    carries its size on ``x`` (the token sequence),
    :class:`~data.datasets.types.EmbeddingBatch` on ``emb``.
    """

    y: Tensor


T_Batch = TypeVar("T_Batch", bound=_HasBatchSize)
ProgressBars = tuple[Progress, Progress, Progress] | None


class Engine[T_Batch: _HasBatchSize]:
    """Epoch/batch loop driver for an :class:`Experiment`."""

    def __init__(
        self,
        *,
        experiment: Experiment[T_Batch],
        runtime: RunContext,
        progress: ProgressBars = None,
        initial_best: BestState | None = None,
        top_directions: dict[str, str] | None = None,
        early_stopper: EarlyStopper | None = None,
    ) -> None:
        self.experiment = experiment
        self.runtime = runtime
        self._progress = progress
        # Cross-epoch best tracking (v2.6b): ``initial_best`` seeds from a
        # resumed run's prior history; ``top_directions`` is the instance
        # config's ``_TOP_DIRECTIONS`` override merged over the default map.
        self._best: BestState = dict(initial_best) if initial_best else {}
        self._top_directions = top_directions
        self._step0_logged = False
        # Engine-owned early stopping: the pipeline hands in a stopper built
        # from the job's reference-run config; the pipeline reads the stop
        # state back off the engine after ``fit`` to set the run outcome and
        # MLflow tags.
        self._early_stopper = early_stopper
        self.stopped_early = False
        self.stop_metric: str | None = None
        self.stop_epoch: int | None = None
        self.stop_reason: str | None = None

        if progress is not None:
            self._epoch_task = progress[0].add_task(
                "Epochs", total=experiment.epochs
            )
            self._train_task = progress[1].add_task(
                "Train Examples",
                total=self._total_examples(experiment.train_loader),
            )
            self._val_task = progress[2].add_task(
                "Eval Examples",
                total=self._total_examples(experiment.val_loader),
            )

    def _advance(self, bar_idx: int, *, advance: int) -> None:
        """Advance one progress task when bars are active (headless-safe)."""
        if self._progress is None:
            return
        task = (self._train_task, self._val_task)[bar_idx]
        self._progress[bar_idx + 1].advance(task, advance=advance)

    def _reset(self, bar_idx: int, *, description: str, total: int) -> None:
        """Reset one progress task when bars are active (headless-safe)."""
        if self._progress is None:
            return
        task = (self._train_task, self._val_task)[bar_idx]
        bar = self._progress[bar_idx + 1]
        bar.reset(task, description=description, total=total)

    def _advance_epoch(self) -> None:
        """Advance the epoch task when bars are active (headless-safe)."""
        if self._progress is None:
            return
        self._progress[0].advance(self._epoch_task, advance=1)

    @staticmethod
    def _total_examples(loader: DataLoader[T_Batch]) -> int:
        """Derive progress totals from the sampler or dataset (J7)."""
        if loader.sampler is not None:
            return len(loader.sampler)
        return len(loader.dataset)

    @staticmethod
    def _batch_size(batch: T_Batch) -> int:
        """Batch size of either canonical batch type.

        ``TokenBatch`` carries its size on ``x`` (the token sequence);
        :class:`~data.datasets.types.EmbeddingBatch` has no token sequence
        and carries it on ``emb``. Byte-identical behaviour for
        ``TokenBatch``.
        """
        seq = batch.x if hasattr(batch, "x") else batch.emb  # type: ignore[attr-defined]
        return int(seq.shape[0])

    @staticmethod
    def _bind_dataset(loader: DataLoader[T_Batch], strategy: object) -> None:
        """Hand the dataset to a strategy that reads dataset-level config.

        ``TextSequenceStrategy`` uses this to capture ``dataset.offset`` for
        its offset-token metrics, which the batch cannot carry once the
        target borrows right context instead of padding its tail. No-op for
        strategies without the hook.
        """
        bind = getattr(strategy, "bind_dataset", None)
        if callable(bind):
            bind(getattr(loader, "dataset", None))

    @staticmethod
    def _set_dataset_epoch(loader: DataLoader[T_Batch], epoch: int) -> None:
        """Tell an epoch-aware dataset which virtual epoch it is drawing.

        ``TextSequenceDataset`` uses this to derive its random truncation offset
        from ``(seed, epoch, index)``. No-op for datasets without the hook.
        """
        dataset = getattr(loader, "dataset", None)
        set_epoch = getattr(dataset, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)

    def _sync_device(self) -> None:
        """Wait for queued accelerator work before reading the clock.

        Without this, CUDA kernel launches return before the work completes, so
        a timed epoch can finish while GPU work is still queued and the cost
        shows up in a later epoch instead. CPU runs need no barrier.
        """
        device = getattr(self.runtime, "device", None)
        if device is None:
            return
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    def train_epoch(self, epoch: int) -> float | None:
        """Run one training epoch and return its timed batch-loop seconds.

        The timer excludes loader iterator setup and the wait for the first
        batch, so worker startup does not appear as an epoch-1 spike. It also
        stops before ``flush_metrics``: this measures training work, not metric
        draining or reporting. Returns ``None`` when the loader yields no
        batches.
        """
        strategy = self.experiment.strategy
        strategy.start_epoch(epoch=epoch)
        self._set_dataset_epoch(self.experiment.train_loader, epoch)
        self._bind_dataset(self.experiment.train_loader, strategy)

        self._reset(
            0,
            description="Train Examples",
            total=self._total_examples(self.experiment.train_loader),
        )

        iterator = iter(self.experiment.train_loader)
        try:
            first_batch = next(iterator)
        except StopIteration:
            # Empty loader: still drain metric work, but there is no training
            # interval to time.
            strategy.flush_metrics()
            return None

        self._sync_device()
        t0 = perf_counter()
        for batch in chain((first_batch,), iterator):
            loss = strategy.training_step(batch)
            if not self._step0_logged:
                # First optimizer-visible batch of this process; its loss is
                # computed before this step's optimizer update (true step-0 on
                # a fresh run). Logged to separate parameter-initialisation
                # divergence from training-loop/backend drift across venues.
                # Post-resume it is the first post-resume batch.
                mlflow.set_tag("step0_train_loss", f"{loss:.10f}")
                self._step0_logged = True
            self._advance(0, advance=self._batch_size(batch))
        self._sync_device()
        t1 = perf_counter()

        # Drain any background metric work before the epoch is reported.
        strategy.flush_metrics()
        return t1 - t0

    def eval_epoch(
        self,
        epoch: int,
        *,
        loader: DataLoader[T_Batch] | None = None,
    ) -> None:
        """Run one evaluation epoch and compute ``val_*`` metrics."""
        loader = loader or self.experiment.val_loader
        strategy = self.experiment.strategy
        self._set_dataset_epoch(loader, epoch)
        self._bind_dataset(loader, strategy)

        # Stage the strategy's qualitative panel before the example loop. It
        # reads the model and its own dataset copy, not validation outputs, so
        # running it up front yields the same artifact but makes it available
        # before the (potentially slow) val pass and the tracker's corpus
        # scoring. Synchronous, and a failing hook must not fail the run.
        # ``getattr`` keeps test doubles without the hook working.
        showcase = getattr(strategy, "showcase", None)
        if callable(showcase):
            showcase(dataset=loader.dataset, epoch=epoch)

        self._reset(
            1,
            description="Eval Examples",
            total=self._total_examples(loader),
        )

        for batch in loader:
            _ = strategy.validation_step(batch)
            self._advance(1, advance=self._batch_size(batch))

        # Drain val metrics before the tracker reduces the epoch.
        strategy.flush_metrics()
        self.experiment.tracker.calc_metrics(prefix="val", step=epoch)

    def fit(
        self, *, start_epoch: int, run_id: str, experiment_id: str
    ) -> dict[str, float] | None:
        """Run the full training schedule.

        The loop mirrors the historical ``neurogen/apps/train.py`` flow lifted here in
        phase 5: train -> scheduler step -> checkpoint -> train report -> eval ->
        val report -> early-stop check.  An interval epoch is checkpointed before
        the eval pass, so a run that stops at that epoch still keeps the
        checkpoint.
        """
        strategy = self.experiment.strategy
        last_metrics: dict[str, float] | None = None

        if self._progress is not None:
            # The epoch bar shows absolute epochs completed, so seed it with
            # the epochs already covered before this invocation.
            self._progress[0].update(
                self._epoch_task,
                completed=max(
                    0, min(start_epoch - 1, self.experiment.epochs)
                ),
            )

        if self._early_stopper is not None:
            # Best-effort cache warm; a failure is only fatal once we need a
            # baseline at the end of an epoch (see below).
            _ = self._early_stopper.prime()

        for epoch in range(start_epoch, self.experiment.epochs + 1):
            log_lrs(strategy.scheduler, epoch)
            train_seconds = self.train_epoch(epoch)
            self._log_train_examples_per_second(epoch, train_seconds)
            strategy.scheduler_step()

            # Checkpoint after the optimizer and scheduler step and before the
            # eval pass, so an interval epoch is durable even if eval crashes. A
            # run that then stops early keeps that checkpoint.
            if (
                self.experiment.checkpoint_interval > 0
                and epoch % self.experiment.checkpoint_interval == 0
            ):
                state = Checkpoint(
                    model=self.experiment.model.state_dict(),
                    optimizer=strategy.optimizer.state_dict(),
                    scheduler=strategy.scheduler.state_dict(),
                    epoch=epoch,
                    rng=capture_rng_state(),
                )
                _ = self.experiment.checkpoints.save(
                    state=state,
                    run_id=run_id,
                    experiment_id=experiment_id,
                )

            self.experiment.tracker.calc_metrics(prefix="train", step=epoch)
            train_metrics = self.experiment.tracker.report(
                progress_bar=(
                    self._progress[0] if self._progress is not None else None
                ),
                epoch=epoch,
            )
            if train_metrics:
                mlflow.log_metrics(
                    train_metrics, step=epoch, synchronous=False
                )
            self.experiment.tracker.clear()

            val_metrics: dict[str, float] = {}
            if (
                self.experiment.eval_interval > 0
                and epoch % self.experiment.eval_interval == 0
            ):
                self.eval_epoch(epoch)
                val_metrics = self.experiment.tracker.report(
                    progress_bar=(
                        self._progress[0] if self._progress is not None else None
                    ),
                    epoch=epoch,
                )
                if val_metrics:
                    mlflow.log_metrics(
                        val_metrics, step=epoch, synchronous=False
                    )
                self.experiment.tracker.clear()

            metrics = {**train_metrics, **val_metrics}
            last_metrics = metrics
            if metrics:
                self._log_best(metrics, epoch)
            self._advance_epoch()

            if self._early_stopper is not None:
                if not self._early_stopper.refresh(epoch):
                    logger.error(
                        "Early stopping: no reference cache available; "
                        "ending run at epoch %d",
                        epoch,
                    )
                    self.stopped_early = True
                    self.stop_reason = "reference_unavailable"
                    break
                if metrics and self._early_stopper.should_stop(metrics, epoch):
                    self.stopped_early = True
                    self.stop_metric = self._early_stopper.stop_metric
                    self.stop_epoch = self._early_stopper.stop_epoch
                    # The stopper owns the detailed reason and log; a stopper
                    # without one (tests, older fakes) reports a threshold stop.
                    self.stop_reason = (
                        getattr(self._early_stopper, "stop_reason", None) or "threshold"
                    )
                    logger.warning(
                        "Early stopping at epoch %d: metric %r (reason %s)",
                        epoch,
                        self.stop_metric,
                        self.stop_reason,
                    )
                    break
        # Stop any background worker now that the run is done; daemon threads
        # would otherwise outlive a completed run.
        strategy.close()
        self._log_best_tags()
        return last_metrics

    def _log_train_examples_per_second(
        self, epoch: int, train_seconds: float | None
    ) -> None:
        """Log per-epoch training examples per second to MLflow.

        The numerator is the training sampler length, not a per-batch sum:
        experiments keep batches aligned with the sampler (including virtual
        epochs), and counting inside the hot loop is not worth the cost.
        """
        if train_seconds is None or train_seconds <= 0:
            return
        examples = self._total_examples(self.experiment.train_loader)
        if examples <= 0:
            return
        mlflow.log_metric(
            "train_examples_per_second",
            examples / train_seconds,
            step=epoch,
            synchronous=False,
        )

    def _log_best(self, metrics: dict[str, float], epoch: int) -> None:
        """Update best-so-far and write ``top.*`` tags on change (v2.6b).

        Whenever a metric sets a new best this epoch, its ``top.<metric>``
        and ``top.<metric>-epoch`` tags are written immediately, so a run
        that is interrupted still carries the best it reached. The
        end-of-fit flush in :meth:`_log_best_tags` covers a carried
        ``initial_best`` that never improves.
        """
        changed = update_best(self._best, metrics, epoch, override=self._top_directions)
        for name in changed:
            _value, _epoch = self._best[name]
            mlflow.set_tag(f"top.{name}", _value)
            mlflow.set_tag(f"top.{name}-epoch", _epoch)

    def _log_best_tags(self) -> None:
        """Flush end-of-fit run tags from in-memory best state (v2.6b).

        Written from memory, not the store, so the final tag values are
        exact even with ``synchronous=False`` logging lag (F3). This is the
        only write for a carried ``initial_best`` that never improves.
        """
        for name, (value, epoch) in self._best.items():
            mlflow.set_tag(f"top.{name}", value)
            mlflow.set_tag(f"top.{name}-epoch", epoch)
