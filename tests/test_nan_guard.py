"""BaseStrategy NaN guard: report-then-raise and hook lifecycle.

The unit tests use a partial ``_StubStrategy`` (built with ``object.__new__``,
as in ``test_strategy_numerics_context.py``).  The behaviour test builds a real
``ClassificationStrategy`` over a tiny linear model and proves that a
non-finite loss raises before ``optimizer.step`` can poison the weights.
"""

import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import neurogen.training.strategies.base  # noqa: F401 — breaks circular import
from neurogen.data.datasets.types import TokenBatch
from neurogen.training.losses import BinaryCrossEntropyLoss
from neurogen.training.optimizers.specs import AdamWSpec
from neurogen.training.schedulers import WarmupCosineSpec
from neurogen.training.strategies.base import BaseStrategy, StrategyConfig
from neurogen.training.strategies.classification import ClassificationStrategy
from neurogen.training.tracking.base import MetricTracker


class _StubStrategy(BaseStrategy):
    def configure_optimizers(self):  # type: ignore[override]
        return None, None

    def move_to_device(self, batch):  # type: ignore[override]
        return batch


class _FakeInspector:
    """Records report/hook calls without touching a real model."""

    def __init__(self) -> None:
        self.reports: list[tuple[float, int | None]] = []
        self.installs = 0
        self.removes = 0
        self.config = SimpleNamespace(capture_activations=False)
        self.approx = False

    def report(self, *, loss, step=None):  # type: ignore[no-untyped-def]
        self.reports.append((loss, step))
        return "report"

    def install_hooks(self) -> None:
        self.installs += 1

    def remove_hooks(self) -> None:
        self.removes += 1


def _strategy() -> _StubStrategy:
    strategy = object.__new__(_StubStrategy)
    strategy.nan_inspector = _FakeInspector()  # type: ignore[assignment]
    strategy._total_steps_i = 7
    return strategy


def test_guard_reports_then_raises_on_nan() -> None:
    strategy = _strategy()

    with pytest.raises(RuntimeError, match="Loss is NaN, training collapsed"):
        strategy.guard_finite_loss(float("nan"))

    assert len(strategy.nan_inspector.reports) == 1
    loss, step = strategy.nan_inspector.reports[0]
    assert math.isnan(loss)
    assert step == 7


def test_guard_reports_then_raises_on_inf() -> None:
    strategy = _strategy()

    with pytest.raises(RuntimeError, match="Loss is NaN, training collapsed"):
        strategy.guard_finite_loss(float("inf"))

    assert len(strategy.nan_inspector.reports) == 1


def test_guard_is_noop_on_finite_loss() -> None:
    strategy = _strategy()

    strategy.guard_finite_loss(0.5)

    assert strategy.nan_inspector.reports == []


def test_set_nan_diagnostics_installs_and_removes_hooks() -> None:
    strategy = _strategy()

    strategy.set_nan_diagnostics(True)
    assert strategy.nan_inspector.installs == 1
    assert strategy.nan_inspector.config.capture_activations is True

    strategy.set_nan_diagnostics(False)
    assert strategy.nan_inspector.removes == 1
    assert strategy.nan_inspector.config.capture_activations is False


def test_close_removes_hooks() -> None:
    strategy = _strategy()

    strategy.close()

    assert strategy.nan_inspector.removes == 1


def test_guard_uploads_report_artifact(monkeypatch) -> None:
    import mlflow

    calls: dict[str, str] = {}
    monkeypatch.setattr(mlflow, "active_run", lambda: object())
    monkeypatch.setattr(
        mlflow,
        "log_text",
        lambda text, artifact_file: calls.update(
            text=text, artifact_file=artifact_file
        ),
    )
    strategy = _strategy()

    with pytest.raises(RuntimeError, match="Loss is NaN, training collapsed"):
        strategy.guard_finite_loss(float("nan"))

    assert calls["text"] == "report"
    assert calls["artifact_file"].startswith("diagnostics/nan_report_step7_")
    assert calls["artifact_file"].endswith(".txt")


def test_guard_marks_approx_artifact(monkeypatch) -> None:
    import mlflow

    calls: dict[str, str] = {}
    monkeypatch.setattr(mlflow, "active_run", lambda: object())
    monkeypatch.setattr(
        mlflow,
        "log_text",
        lambda text, artifact_file: calls.update(
            text=text, artifact_file=artifact_file
        ),
    )
    strategy = _strategy()
    strategy.nan_inspector.approx = True

    with pytest.raises(RuntimeError, match="Loss is NaN, training collapsed"):
        strategy.guard_finite_loss(float("nan"))

    assert calls["artifact_file"].startswith("diagnostics/nan_report_step7_")
    assert calls["artifact_file"].endswith("-approx.txt")


def test_guard_skips_artifact_upload_without_active_run(monkeypatch) -> None:
    import mlflow

    uploaded: list[object] = []

    def _record(*args: object) -> None:
        uploaded.append(args)

    monkeypatch.setattr(mlflow, "active_run", lambda: None)
    monkeypatch.setattr(mlflow, "log_text", _record)
    strategy = _strategy()

    with pytest.raises(RuntimeError, match="Loss is NaN, training collapsed"):
        strategy.guard_finite_loss(float("nan"))

    assert uploaded == []


def test_guard_survives_artifact_upload_failure(monkeypatch) -> None:
    import mlflow

    monkeypatch.setattr(mlflow, "active_run", lambda: object())

    def _boom(text: str, artifact_file: str) -> None:
        raise RuntimeError("upload boom")

    monkeypatch.setattr(mlflow, "log_text", _boom)
    strategy = _strategy()

    # The upload failure must not replace the training-collapse error.
    with pytest.raises(RuntimeError, match="Loss is NaN, training collapsed"):
        strategy.guard_finite_loss(float("nan"))


class _NaNLogitsModel(nn.Module):
    """Linear model whose output is forced non-finite while weights stay finite.

    Multiplying by NaN keeps ``linear.weight`` itself finite, so a poisoned
    optimizer step (NaN gradient) would be visible as a NaN weight afterwards.
    """

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 1)

    def forward(self, batch: TokenBatch) -> SimpleNamespace:
        logits = self.linear(batch.x.float()) * float("nan")
        return SimpleNamespace(logits=logits)


def _nan_batch() -> TokenBatch:
    return TokenBatch(
        id=torch.tensor([1.0, 2.0]),
        x=torch.randn(2, 4),
        y=torch.zeros(2, 1),
        mask=torch.ones(2, 4, dtype=torch.bool),
        weight=None,
        date=None,
    )


def test_non_finite_loss_does_not_step_the_optimizer() -> None:
    model = _NaNLogitsModel()
    strategy = ClassificationStrategy(
        config=StrategyConfig(
            model=model,
            loss_fn=BinaryCrossEntropyLoss(config=None),
            tracker=MetricTracker(device=torch.device("cpu"), dtype=torch.float32),
            optimizer_spec=AdamWSpec(lr=1e-3, weight_decay=0.0),
            scheduler_spec=WarmupCosineSpec(
                milestones=(1,),
                warmup_start_factor=0.1,
                eta_min=1e-6,
                interval=10,
            ),
            stream=nullcontext(),
            device=torch.device("cpu"),
            examples_per_epoch=2,
            accumulation_examples=1,
        )
    )
    strategy.start_epoch(epoch=1)
    weight_before = model.linear.weight.detach().clone()

    with pytest.raises(RuntimeError, match="Loss is NaN, training collapsed"):
        strategy.training_step(_nan_batch())

    # A step with the NaN gradient would have made the weight NaN; it must be
    # bit-identical to its pre-step value.
    assert torch.isfinite(model.linear.weight).all()
    assert torch.equal(model.linear.weight, weight_before)
