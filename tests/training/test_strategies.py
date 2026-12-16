"""Behaviour of the shared strategy machinery and the classification strategy.

``BaseStrategy`` owns the parts every strategy shares: optimizer/scheduler
construction, accumulation-step derivation, the numerics autocast context, the
H2D stream sync, and the NaN guard. :class:`ClassificationStrategy` runs the
shared step loop over a ``TokenBatch`` and stores raw logits only; the trackers
derive probabilities from those logits.

Everything here is driven through the public surface: a real strategy config
(with a tiny model) or a ``build_strategy`` helper filling only the attributes
a step path reads, plus recording fakes at the tracker/model boundary.
"""

import logging
import math
from contextlib import nullcontext
from types import SimpleNamespace

import mlflow
import pytest
import torch
import torch.nn as nn

import neurogen.training.strategies.base  # noqa: F401 — breaks circular import
from neurogen.config.numerics import NumericsConfig
from neurogen.data.datasets.types import TokenBatch
from neurogen.training.losses import BinaryCrossEntropyLoss, CrossEntropyLoss
from neurogen.training.optimizers.specs import AdamWSpec
from neurogen.training.schedulers import WarmupCosineSpec
from neurogen.training.strategies.base import BaseStrategy, StrategyConfig
from neurogen.training.strategies.classification import ClassificationStrategy
from neurogen.training.tracking.base import MetricTracker
from neurogen.training.tracking.multiclass_classification_tracker import (
    MulticlassClassificationTracker,
)

CPU = torch.device("cpu")


# --------------------------------------------------------------------------
# Fakes at the strategy boundary
# --------------------------------------------------------------------------


class RecordingTracker:
    """Records store feeds and logged metrics; accepts every other tracker call."""

    def __init__(self) -> None:
        self.feeds: list[tuple[tuple[torch.Tensor, ...], tuple[str, ...]]] = []
        self.metrics: list[tuple[str, float, int | None]] = []
        self.batch_metrics: list[tuple[str, float, int]] = []

    def process_values(
        self, values: tuple[torch.Tensor, ...], store_names: tuple[str, ...]
    ) -> None:
        self.feeds.append((values, store_names))

    def log_metric(self, name: str, value: float, weight: int | None = None) -> None:
        self.metrics.append((name, value, weight))

    def log_batch_metric(self, name: str, value: float, step: int) -> None:
        self.batch_metrics.append((name, value, step))

    def feed_names(self) -> list[str]:
        return [names[0] for _, names in self.feeds]

    def feed(self, name: str) -> tuple[torch.Tensor, ...]:
        return next(values for values, names in self.feeds if names == (name,))

    def metric_names(self) -> list[str]:
        return [name for name, _, _ in self.metrics]


class StubModel:
    """No-parameter model stand-in returning fixed logits."""

    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits
        self.modes: list[str] = []

    def train(self) -> "StubModel":
        self.modes.append("train")
        return self

    def eval(self) -> "StubModel":
        self.modes.append("eval")
        return self

    def forward(self, batch: TokenBatch) -> SimpleNamespace:  # noqa: ARG002
        return SimpleNamespace(logits=self.logits)


class StubLoss:
    """Grad-carrying constant loss so ``backward`` works without a real model."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, out: object, batch: TokenBatch) -> torch.Tensor:  # noqa: ARG002
        self.calls += 1
        assert out.logits.shape[0] == batch.y.shape[0]
        return torch.tensor(0.5, requires_grad=True)


class RecordingMulticlassTracker(MulticlassClassificationTracker):
    """Real multiclass tracker that records the store names the strategy feeds."""

    def __init__(self) -> None:
        super().__init__(device=CPU, dtype=torch.float32, n_classes=3)
        self.fed_names: list[str] = []

    def process_values(
        self, values: tuple[torch.Tensor, ...], store_names: tuple[str, ...]
    ) -> None:
        self.fed_names.extend(store_names)
        super().process_values(values, store_names)


class _PlainStrategy(BaseStrategy):
    """Concrete strategy using the inherited optimizer construction."""

    def move_to_device(self, batch):  # type: ignore[override]
        return batch


class _FakeInspector:
    """Records NaN report/hook calls without touching a real model."""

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


class _RecordingAutocast:
    """Records ``torch.autocast`` calls and yields a no-op region."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def __call__(self, *args: object, **kwargs: object):
        self.calls.append((args, kwargs))
        return nullcontext()


class _RecordingStream:
    """Records ``wait_stream`` targets; stands in for ``torch.cuda.Stream``."""

    def __init__(self) -> None:
        self.waited_on: list[object] = []

    def wait_stream(self, other: object) -> None:
        self.waited_on.append(other)


class _FakeStateStore:
    """Optimizer/scheduler stand-in that records state-dict round trips."""

    def __init__(self) -> None:
        self.loaded: list[dict[str, int]] = []
        self.steps = 0
        self.zero_grads = 0
        self._state = {"counter": 0}

    def state_dict(self) -> dict[str, int]:
        return dict(self._state)

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.loaded.append(state)

    def step(self) -> None:
        self.steps += 1

    def zero_grad(self, *, set_to_none: bool = True) -> None:  # noqa: ARG002
        self.zero_grads += 1


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------


def batch(id_values: list[float]) -> TokenBatch:
    rows = len(id_values)
    return TokenBatch(
        id=torch.tensor(id_values),
        x=torch.zeros(rows, 3, dtype=torch.long),
        y=torch.zeros(rows, 1),
        mask=torch.ones(rows, 3, dtype=torch.bool),
        weight=None,
        date=None,
    )


def multiclass_batch(ids: list[float], y: list[int]) -> TokenBatch:
    """Three-row batch whose ``y`` carries long class indices shaped ``(3, 1)``."""
    rows = len(y)
    return TokenBatch(
        id=torch.tensor(ids),
        x=torch.zeros(rows, 3, dtype=torch.long),
        y=torch.tensor(y, dtype=torch.long).unsqueeze(-1),
        mask=torch.ones(rows, 3, dtype=torch.bool),
        weight=None,
        date=None,
    )


def partial_strategy() -> ClassificationStrategy:
    """Build a ``ClassificationStrategy`` without the pydantic/optimizer stack.

    Only the attributes the shared helpers and the step paths read are set, so
    a unit case stays fast; the batch counters start at a fresh epoch.
    """
    strategy = object.__new__(ClassificationStrategy)
    strategy.numerics = NumericsConfig()
    strategy.device = CPU
    strategy.stream = nullcontext()
    strategy.stream_sync = lambda: None
    strategy.accumulation_steps = 2
    strategy.examples_per_epoch = 4
    # ``start_epoch`` is the public way to open a fresh epoch: it anchors the
    # epoch index and resets the per-epoch batch and step counters.
    strategy.start_epoch(epoch=1)
    return strategy


def classification_strategy() -> tuple[
    ClassificationStrategy, RecordingTracker, StubLoss
]:
    tracker = RecordingTracker()
    loss = StubLoss()
    strategy = partial_strategy()
    strategy.model = StubModel(torch.zeros(2, 1))
    strategy.loss_fn = loss
    strategy.tracker = tracker
    strategy.optimizer = _FakeStateStore()
    return strategy, tracker, loss


def nan_guard_strategy() -> tuple[ClassificationStrategy, _FakeInspector]:
    """Strategy that has run two two-row batches, i.e. at training step 4.

    The step position is arranged through the public step path: the NaN report
    and its artifact name encode it, so the counter is never written directly.
    """
    strategy, _, _ = classification_strategy()
    inspector = _FakeInspector()
    strategy.nan_inspector = inspector  # type: ignore[assignment]
    for _ in range(2):
        strategy.training_step(batch([1.0, 2.0]))
    return strategy, inspector


def base_strategy(**overrides) -> _PlainStrategy:
    """Build a real ``BaseStrategy`` over a tiny model and the real specs."""
    config = dict(
        model=nn.Linear(4, 1),
        loss_fn=BinaryCrossEntropyLoss(config=None),
        tracker=MetricTracker(device=CPU, dtype=torch.float32),
        optimizer_spec=AdamWSpec(lr=1e-3, weight_decay=0.0),
        scheduler_spec=WarmupCosineSpec(
            milestones=(1,),
            warmup_start_factor=0.1,
            eta_min=1e-6,
            interval=10,
        ),
        stream=nullcontext(),
        device=CPU,
        examples_per_epoch=2,
        accumulation_examples=1,
    )
    config.update(overrides)
    return _PlainStrategy(StrategyConfig(**config))


class TestBaseContract:
    """Optimizer construction, counters, scheduler step, resume state."""

    def test_configure_optimizers_builds_every_model_parameter(self) -> None:
        strategy = base_strategy()

        assert isinstance(strategy.optimizer, torch.optim.AdamW)
        assert strategy.optimizer.defaults["lr"] == 1e-3
        assert [id(p) for p in strategy.optimizer.param_groups[0]["params"]] == [
            id(p) for p in strategy.model.parameters()
        ]
        assert isinstance(strategy.scheduler, torch.optim.lr_scheduler.LRScheduler)

    def test_start_epoch_anchors_batch_steps_to_the_epoch_start(self) -> None:
        strategy, tracker, _ = classification_strategy()

        strategy.start_epoch(epoch=3)
        strategy.training_step(batch([1.0, 2.0]))

        assert strategy.epoch_i == 3
        # The first batch of epoch 3 is emitted at the epoch's first example:
        # ``(epoch - 1) * examples_per_epoch + examples seen so far``.
        assert [(name, step) for name, _, step in tracker.batch_metrics] == [
            ("train_loss-batch", 8)
        ]

    def test_scheduler_step_advances_the_scheduler(self) -> None:
        strategy = partial_strategy()
        scheduler = _FakeStateStore()
        strategy.scheduler = scheduler

        strategy.scheduler_step()

        assert scheduler.steps == 1
        assert scheduler.loaded == []

    @pytest.mark.parametrize(
        "state_kind",
        [
            pytest.param("live", id="live-objects"),
            pytest.param("mapping", id="raw-state-dicts"),
        ],
    )
    def test_load_optimizer_state_accepts_live_objects_or_state_dicts(
        self, state_kind: str
    ) -> None:
        strategy = partial_strategy()
        optimizer, scheduler = _FakeStateStore(), _FakeStateStore()
        optimizer._state = {"opt": 1}
        scheduler._state = {"sched": 2}
        strategy.optimizer, strategy.scheduler = optimizer, scheduler

        optimizer_state = optimizer if state_kind == "live" else {"opt": 1}
        scheduler_state = scheduler if state_kind == "live" else {"sched": 2}
        strategy.load_optimizer_state(
            optimizer=optimizer_state, scheduler=scheduler_state
        )

        assert strategy.optimizer.loaded == [{"opt": 1}]
        assert strategy.scheduler.loaded == [{"sched": 2}]


class TestClassification:
    """The strategy feeds raw logits only and calls the selected loss."""

    def test_training_step_feeds_logits_only_and_calls_selected_loss(self) -> None:
        strategy, tracker, loss = classification_strategy()

        strategy.training_step(batch([1.0, 2.0]))

        assert loss.calls == 1
        assert tracker.feed_names() == ["train_y", "train_ids", "train_logits"]
        assert "train_probs" not in tracker.feed_names()

    def test_validation_step_feeds_logits_only_and_calls_selected_loss(self) -> None:
        strategy, tracker, loss = classification_strategy()

        strategy.validation_step(batch([1.0, 2.0]))

        assert loss.calls == 1
        assert tracker.feed_names() == ["val_y", "val_ids", "val_logits"]
        assert "val_probs" not in tracker.feed_names()

    def test_training_step_emits_batch_steps_and_steps_at_the_accumulation_boundary(
        self,
    ) -> None:
        strategy, tracker, _ = classification_strategy()

        returned = strategy.training_step(batch([1.0, 2.0]))
        strategy.training_step(batch([1.0, 2.0]))

        assert returned == pytest.approx(0.5)
        # The loss is logged per batch, weighted by the batch size.
        assert ("train_loss", pytest.approx(0.5), 2) in tracker.metrics
        # Batch steps count examples seen since the epoch started, so the
        # second batch of two rows lands two steps later.
        assert [(name, step) for name, _, step in tracker.batch_metrics] == [
            ("train_loss-batch", 0),
            ("train_loss-batch", 2),
        ]
        # ``accumulation_steps=2``: only the second batch triggers a step,
        # and the update clears the accumulated gradients.
        assert strategy.optimizer.steps == 1
        assert strategy.optimizer.zero_grads == 1

    def test_multiclass_tracker_scores_the_logits_the_strategy_feeds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The seam: strategy stores logits, the real CE loss and multiclass
        tracker turn them into accuracy and per-class metrics."""

        class _LogitStubModel(StubModel):
            """Returns grad-carrying ``(3, 3)`` logits that predict ``0, 1, 2``."""

            def __init__(self) -> None:
                super().__init__(torch.eye(3) * 2.0)
                self.logits.requires_grad_(True)

        monkeypatch.setattr(mlflow, "log_figure", lambda *args, **kwargs: None)
        monkeypatch.setattr(mlflow, "log_text", lambda *args, **kwargs: None)
        tracker = RecordingMulticlassTracker()
        strategy = partial_strategy()
        strategy.model = _LogitStubModel()
        strategy.loss_fn = CrossEntropyLoss(n_classes=3)
        strategy.tracker = tracker
        strategy.optimizer = _FakeStateStore()

        strategy.training_step(multiclass_batch([1.0, 2.0, 3.0], [0, 1, 2]))
        strategy.validation_step(multiclass_batch([4.0, 5.0, 6.0], [0, 2, 1]))

        tracker.calc_metrics(prefix="train", step=0)
        tracker.calc_metrics(prefix="val", step=0)

        # Raw logits are the only model output the tracker is fed.
        assert tracker.fed_names == [
            "train_y",
            "train_ids",
            "train_logits",
            "val_y",
            "val_ids",
            "val_logits",
        ]
        scores = {
            name: points[0].score for name, points in tracker.metric_store.items()
        }
        # Fixed logits predict 0/1/2, so the train batch is perfect while the
        # val batch (0, 2, 1) scores one of three.
        assert scores["train_accuracy"] == pytest.approx(1.0)
        assert scores["val_accuracy"] == pytest.approx(1.0 / 3.0)
        for class_index in range(3):
            assert f"train_precision:class-{class_index}" in scores
            assert f"val_recall:class-{class_index}" in scores

    def test_validation_steps_do_not_move_the_training_batch_step(self) -> None:
        strategy, tracker, _ = classification_strategy()

        returned = strategy.validation_step(batch([1.0, 2.0]))

        assert returned == pytest.approx(0.5)
        assert ("val_loss", pytest.approx(0.5), 2) in tracker.metrics
        assert tracker.metric_names() == ["val_loss"]
        assert tracker.batch_metrics == []

        strategy.training_step(batch([1.0, 2.0]))

        # The validation batch consumed no train step: the first training
        # batch still emits batch step 0 and stays inside the accumulation
        # window.
        assert [(name, step) for name, _, step in tracker.batch_metrics] == [
            ("train_loss-batch", 0)
        ]
        assert strategy.optimizer.steps == 0
        assert strategy.optimizer.zero_grads == 0


class TestAccumulation:
    """``set_batch_size`` derives the accumulation step count."""

    @pytest.mark.parametrize(
        ("accumulation_examples", "batch_size", "expected_steps", "warns"),
        [
            pytest.param(32, 8, 4, False, id="exact-division"),
            pytest.param(10, 4, 2, True, id="partial-division-floors"),
            pytest.param(4, 8, 1, False, id="target-smaller-than-batch-clamps"),
            pytest.param(1, 1, 1, False, id="one-example-per-step"),
        ],
    )
    def test_set_batch_size_derives_steps(
        self,
        accumulation_examples: int,
        batch_size: int,
        expected_steps: int,
        warns: bool,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        strategy = partial_strategy()
        strategy.accumulation_examples = accumulation_examples

        with caplog.at_level(logging.WARNING):
            strategy.set_batch_size(batch_size)

        assert strategy.accumulation_steps == expected_steps
        if warns:
            assert "not divisible" in caplog.text
        else:
            assert "not divisible" not in caplog.text

    def test_set_batch_size_rejects_a_non_positive_batch_size(self) -> None:
        strategy = partial_strategy()
        strategy.accumulation_examples = 8

        with pytest.raises(ValueError, match="must be positive"):
            strategy.set_batch_size(0)


class TestNanGuard:
    """The NaN guard reports then raises, and the hook lifecycle is explicit."""

    @pytest.mark.parametrize(
        ("value", "raises"),
        [
            pytest.param(float("nan"), True, id="nan"),
            pytest.param(float("inf"), True, id="inf"),
            pytest.param(0.5, False, id="finite-is-noop"),
        ],
    )
    def test_guard_reports_then_raises(
        self, value: float, raises: bool
    ) -> None:
        strategy, inspector = nan_guard_strategy()

        if raises:
            with pytest.raises(
                RuntimeError, match="Loss is NaN, training collapsed"
            ):
                strategy.guard_finite_loss(value)
            assert len(inspector.reports) == 1
            loss, step = inspector.reports[0]
            assert not math.isfinite(loss)
            # The report names the training step the run had reached.
            assert step == 4
        else:
            strategy.guard_finite_loss(value)
            assert inspector.reports == []

    def test_set_nan_diagnostics_installs_and_removes_hooks(self) -> None:
        strategy, inspector = nan_guard_strategy()

        strategy.set_nan_diagnostics(True)
        assert inspector.installs == 1
        assert inspector.config.capture_activations is True

        strategy.set_nan_diagnostics(False)
        assert inspector.removes == 1
        assert inspector.config.capture_activations is False

    def test_close_removes_hooks(self) -> None:
        strategy, inspector = nan_guard_strategy()

        strategy.close()

        assert inspector.removes == 1

    @pytest.mark.parametrize(
        ("active_run", "approx", "upload_fails", "expected_suffix"),
        [
            pytest.param(object(), False, False, ".txt", id="uploads-report"),
            pytest.param(object(), True, False, "-approx.txt", id="approx-marker"),
            pytest.param(None, False, False, None, id="no-active-run-skips-upload"),
            pytest.param(object(), False, True, None, id="upload-failure-is-swallowed"),
        ],
    )
    def test_guard_attaches_report_artifact(
        self,
        monkeypatch: pytest.MonkeyPatch,
        active_run: object | None,
        approx: bool,
        upload_fails: bool,
        expected_suffix: str | None,
    ) -> None:
        import mlflow

        uploaded: list[tuple[str, str]] = []

        def _log_text(text: str, artifact_file: str) -> None:
            if upload_fails:
                raise RuntimeError("upload boom")
            uploaded.append((text, artifact_file))

        monkeypatch.setattr(mlflow, "active_run", lambda: active_run)
        monkeypatch.setattr(mlflow, "log_text", _log_text)
        strategy, inspector = nan_guard_strategy()
        inspector.approx = approx

        # A failed upload must not replace the training-collapse error.
        with pytest.raises(RuntimeError, match="Loss is NaN, training collapsed"):
            strategy.guard_finite_loss(float("nan"))

        if expected_suffix is None:
            assert uploaded == []
        else:
            assert len(uploaded) == 1
            text, artifact_file = uploaded[0]
            assert text == "report"
            assert artifact_file.startswith("diagnostics/nan_report_step4_")
            assert artifact_file.endswith(expected_suffix)

    def test_non_finite_loss_does_not_step_the_optimizer(self) -> None:
        """Regression: the guard must fire before ``optimizer.step``.

        Multiplying the logits by NaN keeps ``linear.weight`` itself finite, so
        a poisoned optimizer step (NaN gradient) would show up as a NaN weight
        afterwards.
        """

        class _NaNLogitsModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(4, 1)

            def forward(self, batch: TokenBatch) -> SimpleNamespace:
                logits = self.linear(batch.x.float()) * float("nan")
                return SimpleNamespace(logits=logits)

        model = _NaNLogitsModel()
        strategy = ClassificationStrategy(
            config=StrategyConfig(
                model=model,
                loss_fn=BinaryCrossEntropyLoss(config=None),
                tracker=MetricTracker(device=CPU, dtype=torch.float32),
                optimizer_spec=AdamWSpec(lr=1e-3, weight_decay=0.0),
                scheduler_spec=WarmupCosineSpec(
                    milestones=(1,),
                    warmup_start_factor=0.1,
                    eta_min=1e-6,
                    interval=10,
                ),
                stream=nullcontext(),
                device=CPU,
                examples_per_epoch=2,
                accumulation_examples=1,
            )
        )
        strategy.start_epoch(epoch=1)
        nan_batch = TokenBatch(
            id=torch.tensor([1.0, 2.0]),
            x=torch.randn(2, 4),
            y=torch.zeros(2, 1),
            mask=torch.ones(2, 4, dtype=torch.bool),
            weight=None,
            date=None,
        )
        weight_before = model.linear.weight.detach().clone()

        with pytest.raises(RuntimeError, match="Loss is NaN, training collapsed"):
            strategy.training_step(nan_batch)

        # Bit-identical to its pre-step value: no update was applied.
        assert torch.isfinite(model.linear.weight).all()
        assert torch.equal(model.linear.weight, weight_before)


class TestNumericsContext:
    """The strategy owns the autocast region; the engine stays agnostic."""

    @pytest.mark.parametrize(
        ("device", "numerics", "expected_args", "expected_kwargs"),
        [
            pytest.param(
                CPU,
                NumericsConfig(),
                ("cpu",),
                {"enabled": False},
                id="autocast-disabled-by-default",
            ),
            pytest.param(
                CPU,
                NumericsConfig(autocast=True, autocast_dtype="bf16"),
                ("cpu",),
                {"dtype": torch.bfloat16},
                id="autocast-to-configured-dtype",
            ),
            pytest.param(
                torch.device("cuda"),
                NumericsConfig(),
                ("cuda",),
                {"enabled": False},
                id="device-type-comes-from-strategy",
            ),
        ],
    )
    def test_numerics_context_builds_the_autocast_region(
        self,
        monkeypatch: pytest.MonkeyPatch,
        device: torch.device,
        numerics: NumericsConfig,
        expected_args: tuple[object, ...],
        expected_kwargs: dict[str, object],
    ) -> None:
        recorder = _RecordingAutocast()
        monkeypatch.setattr(torch, "autocast", recorder)
        strategy = object.__new__(_PlainStrategy)
        strategy.numerics = numerics
        strategy.device = device

        with strategy.numerics_context():
            pass

        assert recorder.calls == [(expected_args, expected_kwargs)]


class TestStreamSync:
    """H2D ordering waits the caller's stream, never the whole device."""

    def test_stream_sync_waits_current_stream_on_h2d_stream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        current = _RecordingStream()
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
        h2d_stream = object()
        strategy = base_strategy(stream=torch.cuda.stream(h2d_stream))

        strategy.stream_sync()

        # The caller's stream is ordered behind the injected H2D stream only.
        assert current.waited_on == [h2d_stream]

    def test_stream_sync_is_noop_without_cuda_stream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[None] = []
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: calls.append(None))
        strategy = base_strategy(stream=nullcontext())

        strategy.stream_sync()

        assert calls == []


class TestStoreFeed:
    """Id stores receive real ids; an all-NaN fallback batch is skipped."""

    @pytest.mark.parametrize(
        ("phase", "store", "expected_ids"),
        [
            pytest.param("training", "train_ids", [1.0, 2.0], id="train-ids"),
            pytest.param("validation", "val_ids", [7.0, 8.0], id="val-ids"),
        ],
    )
    def test_real_ids_reach_the_store(
        self, phase: str, store: str, expected_ids: list[float]
    ) -> None:
        strategy, tracker, _ = classification_strategy()
        step = (
            strategy.training_step
            if phase == "training"
            else strategy.validation_step
        )

        step(batch(expected_ids))

        assert torch.equal(tracker.feed(store)[0], torch.tensor(expected_ids))
        assert f"{store[:3]}_probs" not in tracker.feed_names()

    @pytest.mark.parametrize(
        ("phase", "store", "other_feeds"),
        [
            pytest.param(
                "training",
                "train_ids",
                ["train_y", "train_logits"],
                id="train-all-nan-skipped",
            ),
            pytest.param(
                "validation",
                "val_ids",
                ["val_y", "val_logits"],
                id="val-all-nan-skipped",
            ),
        ],
    )
    def test_all_nan_fallback_batch_skips_the_id_store(
        self, phase: str, store: str, other_feeds: list[str]
    ) -> None:
        strategy, tracker, _ = classification_strategy()
        step = (
            strategy.training_step
            if phase == "training"
            else strategy.validation_step
        )

        step(batch([float("nan"), float("nan")]))

        # The batch is still processed: only the id feed is skipped.
        assert store not in tracker.feed_names()
        assert tracker.feed_names() == other_feeds
        assert f"{store[:3]}_probs" not in tracker.feed_names()

    def test_partially_nan_batch_still_feeds(self) -> None:
        """The guard skips only fully-NaN batches (``torch.isnan(id).all()``)."""
        strategy, tracker, _ = classification_strategy()

        strategy.training_step(batch([1.0, float("nan")]))

        assert "train_ids" in tracker.feed_names()
        assert "train_probs" not in tracker.feed_names()
