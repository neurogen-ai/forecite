import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from datetime import datetime, timezone
from logging import getLogger
from typing import Any, Generic, Protocol, TypeVar, cast, runtime_checkable

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, InstanceOf
from torch import Tensor
from torch.cuda import StreamContext
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from neurogen.config.numerics import NumericsConfig
from neurogen.training.diagnostics import NaNDiagnosticsConfig, NaNInspector
from neurogen.training.optimizers.specs import OptimizerSpec
from neurogen.training.schedulers import LRSchedulerSpec
from neurogen.training.tracking.base import MetricTracker
from neurogen.training.tracking.text_showcase import ShowcaseConfig

logger = getLogger(__name__)

T_Batch = TypeVar("T_Batch")


@runtime_checkable
class Strategy(Protocol[T_Batch]):
    """Lightning-compatible strategy contract (F1/F4).

    The engine drives training/validation by calling these hooks.  Strategies
    own optimizer/scheduler construction, device placement, the per-batch step,
    and any setup such as applying the experiment's ``NumericsConfig`` (J10).
    """

    def configure_optimizers(self) -> tuple[Optimizer, LRScheduler]: ...

    def start_epoch(self, *, epoch: int) -> None: ...

    def move_to_device(self, batch: T_Batch) -> T_Batch: ...

    def training_step(self, batch: T_Batch) -> float: ...

    def validation_step(self, batch: T_Batch) -> float: ...

    def flush_metrics(self) -> None: ...

    def bind_dataset(self, dataset: Any) -> None: ...

    def showcase(self, *, dataset: Any, epoch: int | None = None) -> None:
        """Emit heavy, strategy-owned eval artifacts for one eval pass."""
        ...

    def close(self) -> None: ...

    def set_nan_diagnostics(self, enabled: bool) -> None: ...

    def set_batch_size(self, batch_size: int) -> None: ...

    def scheduler_step(self) -> None: ...

    def load_optimizer_state(
        self,
        *,
        optimizer: Optimizer,
        scheduler: LRScheduler,
    ) -> None: ...


class StrategyConfig(BaseModel):
    """Keyword-only configuration shared by all strategies.

    Runtime concerns such as ``device`` and ``stream`` are injected by the
    caller; experiment-relevant values (optimizer/schedulers specs, the
    ``numerics`` contract) are declared here.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    model: InstanceOf[nn.Module]
    loss_fn: InstanceOf[nn.Module]
    tracker: InstanceOf[MetricTracker]
    optimizer_spec: OptimizerSpec
    scheduler_spec: LRSchedulerSpec
    stream: InstanceOf[StreamContext] | InstanceOf[nullcontext[None]]
    device: torch.device  # type: ignore[reportMissingTypeArgument]
    examples_per_epoch: int
    # Target examples per optimizer step. The strategy derives
    # ``accumulation_steps = accumulation_examples // batch_size`` once the
    # experiment resolves its batch size.
    accumulation_examples: int = 1
    numerics: NumericsConfig = NumericsConfig()
    # Qualitative generated-text panel settings. ``None`` (the default) leaves
    # existing runs and param collection unchanged; text strategies fall back
    # to ``ShowcaseConfig()`` defaults.
    showcase: ShowcaseConfig | None = None
    # Failure-time diagnostics. Weights and accumulated gradients are always
    # probed when a non-finite loss is detected; ``nan_diagnostics`` opts into
    # activation capture on top of that (per-step forward-hook reductions), so
    # it stays off on real runs unless a debug run asks for it.
    nan_diagnostics: bool = False
    nan_max_rows: int = 50


class BaseStrategy(ABC, Generic[T_Batch]):
    """Shared strategy machinery: counters, device placement, accumulation,
    optimizer/scheduler construction, and resume helpers.
    """

    config = StrategyConfig

    def __init__(self, config: StrategyConfig) -> None:
        config.numerics.apply()

        self.config = config
        self.numerics = config.numerics
        self.model = config.model
        self.loss_fn = config.loss_fn
        self.tracker = config.tracker
        self.device = config.device
        self.stream = config.stream
        # The injected context hides the real stream (``StreamContext.stream``
        # on CUDA, absent on ``nullcontext``); keep it for ``stream_sync``.
        self._cuda_stream = getattr(config.stream, "stream", None)
        self.accumulation_examples = config.accumulation_examples
        # Until the experiment resolves a batch size, one batch is one
        # optimizer step. ``set_batch_size`` replaces this with the derived
        # value; the probe only needs a working step, not the final count.
        self.accumulation_steps = 1
        self.examples_per_epoch = config.examples_per_epoch

        self.optimizer, self.scheduler = self.configure_optimizers()

        self.nan_inspector = NaNInspector(
            self.model,
            config=NaNDiagnosticsConfig(
                max_rows=config.nan_max_rows,
                capture_activations=config.nan_diagnostics,
            ),
            logger=logger,
        )
        if config.nan_diagnostics:
            self.nan_inspector.install_hooks()

        self.epoch_i: int | None = None
        self._batch_i: int | None = None
        self._batch_steps_i: int | None = None
        self._total_steps_i: int | None = None

    def stream_sync(self) -> None:
        """Order the caller's stream behind this strategy's H2D stream.

        ``move_to_device`` copies on ``self.stream``; the forward then runs on
        the caller's stream. Waiting only on that stream lets the next batch's
        H2D overlap the current step's backward, whereas
        ``torch.cuda.synchronize`` would drain the whole device.
        """
        if self._cuda_stream is not None:
            torch.cuda.current_stream().wait_stream(self._cuda_stream)

    def numerics_context(self) -> AbstractContextManager[None]:
        """Return this run's autocast region for forward + loss.

        ``NumericsConfig.autocast_context`` owns the policy: ``autocast=False``
        yields an explicitly autocast-disabled region, ``autocast=True`` casts
        to ``autocast_dtype``. The device type comes from ``self.device`` so
        CPU and CUDA runs get the matching region. Strategies wrap only their
        precision-sensitive forward/backward-adjacent region; the engine stays
        numerics-agnostic.
        """
        return self.numerics.autocast_context(self.device.type)

    def configure_optimizers(self) -> tuple[Optimizer, LRScheduler]:
        """Build optimizer + scheduler from the injected specs (F4/J2)."""
        optimizer = self.config.optimizer_spec.build(params=self.model.parameters())
        scheduler = self.config.scheduler_spec.build(optimizer=optimizer)
        return optimizer, scheduler

    @property
    def batch_i(self) -> int:
        assert self._batch_i is not None
        return self._batch_i

    def start_epoch(self, *, epoch: int) -> None:
        """Reset per-epoch counters."""
        self.epoch_i = epoch
        self._batch_i = 0
        self._batch_steps_i = 0
        self._total_steps_i = 0

    def _to_device(self, value: Any, device: torch.device) -> Any:
        """Move a tensor (or nested object implementing ``.to``) to ``device``."""
        if hasattr(value, "to") and callable(value.to):
            return value.to(device, non_blocking=True)
        return value

    @abstractmethod
    def move_to_device(self, batch: T_Batch) -> T_Batch: ...

    def flush_metrics(self) -> None:
        """Flush any asynchronous metric work (default: nothing to flush).

        Strategies that compute metrics on a background worker override this
        so the engine can drain them before ``report``/``clear``.
        """
        return

    def bind_dataset(self, dataset: Any) -> None:  # noqa: ARG002
        """Record the dataset the run draws batches from (default: nothing).

        Called by the engine before training so a strategy can read
        dataset-level config the batch does not carry. Text-sequence
        strategies override this to capture ``dataset.offset`` for their
        offset-token metrics.
        """
        return

    def showcase(self, *, dataset: Any, epoch: int | None = None) -> None:  # noqa: ARG002
        """Emit heavy, strategy-owned eval artifacts for one eval pass.

        Called by the engine once at the start of every ``eval_epoch``, before
        the validation loop. Override it when the scalar ``val_*`` metrics are
        not enough: a text strategy generates comparison panels, a
        classification strategy can render a confusion matrix or dump
        misclassified examples, and so on.

        The hook owns its artifact format and its own failure handling (a
        showcase failure must not fail the run), and writes to the active
        MLflow run when one exists. ``dataset`` is the eval loader's dataset,
        so the hook reads examples directly, and ``epoch`` names the eval step
        for per-window artifacts.
        """
        return

    def set_nan_diagnostics(self, enabled: bool) -> None:
        """Turn forward-hook activation capture on or off at runtime.

        Weights and accumulated gradients are probed on every non-finite loss
        regardless; this only controls the activation section. The train
        pipeline calls this once, after the experiment is built, with the
        ``--diagnose-nan`` flag so a debug run can opt in without rebuilding
        the strategy.
        """
        self.nan_inspector.config.capture_activations = enabled
        if enabled:
            self.nan_inspector.install_hooks()
        else:
            self.nan_inspector.remove_hooks()

    def guard_finite_loss(self, loss_cpu_item: float) -> None:
        """Raise on a non-finite loss after emitting NaN diagnostics.

        Call this immediately after ``backward`` and before the optimizer
        step: a poisoned update must never be applied, and the accumulated
        gradients are only still attached to the parameters before
        ``zero_grad``. A diagnostics failure is logged, never allowed to mask
        the original error.
        """
        if math.isfinite(loss_cpu_item):
            return
        report_text: str | None = None
        try:
            report_text = self.nan_inspector.report(
                loss=loss_cpu_item, step=self._total_steps_i
            )
        except Exception:
            logger.exception("NaN diagnostics failed")
        if report_text is not None:
            self._log_nan_report_artifact(report_text)
        raise RuntimeError("Loss is NaN, training collapsed")

    def _log_nan_report_artifact(self, report_text: str) -> None:
        """Attach the NaN report to the active MLflow run.

        The local ``logs/`` copy does not survive an ephemeral venue such as a
        Modal container, so the report is also uploaded as a run artifact. A
        missing run or an upload failure is logged, never raised: the caller
        must still observe the original ``RuntimeError``.
        """
        try:
            import mlflow

            if mlflow.active_run() is None:
                logger.warning("No active MLflow run; NaN report not uploaded")
                return
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            suffix = "-approx" if self.nan_inspector.approx else ""
            step = self._total_steps_i
            step_label = step if step is not None else "unknown"
            mlflow.log_text(
                report_text,
                f"diagnostics/nan_report_step{step_label}_{stamp}{suffix}.txt",
            )
        except Exception:
            logger.exception("failed to upload NaN report artifact")

    def close(self) -> None:
        """Release strategy-owned resources (default: nothing to release)."""
        self.nan_inspector.remove_hooks()

    def set_batch_size(self, batch_size: int) -> None:
        """Derive the accumulation step count from the resolved batch size.

        ``accumulation_examples`` is the target number of examples per
        optimizer step. When the target is at least one batch, floor division
        keeps the effective batch at or below it. A target smaller than the
        batch clamps to one step. A non-divisible pair logs a warning because
        the effective batch then drifts from the declared value.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.accumulation_steps = max(1, self.accumulation_examples // batch_size)
        effective = batch_size * self.accumulation_steps
        if (
            self.accumulation_examples >= batch_size
            and self.accumulation_examples % batch_size
        ):
            logger.warning(
                "accumulation_examples=%d is not divisible by batch_size=%d; "
                "using %d accumulation steps for an effective batch of %d",
                self.accumulation_examples,
                batch_size,
                self.accumulation_steps,
                effective,
            )

    def scheduler_step(self) -> None:
        """Advance the learning-rate scheduler once per epoch."""
        self.scheduler.step()

    def load_optimizer_state(
        self,
        *,
        optimizer: Optimizer | Mapping[str, Any],
        scheduler: LRScheduler | Mapping[str, Any],
    ) -> None:
        """Restore optimizer/scheduler state during resume (J3).

        Accepts either live objects (for tests/interop) or raw state dicts
        (from :class:`Checkpoint`).
        """
        if isinstance(optimizer, Mapping):
            self.optimizer.load_state_dict(optimizer)
        else:
            self.optimizer.load_state_dict(optimizer.state_dict())

        if isinstance(scheduler, Mapping):
            self.scheduler.load_state_dict(scheduler)
        else:
            self.scheduler.load_state_dict(scheduler.state_dict())
