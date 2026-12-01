"""Unit tests for the engine-owned early-stopping callback."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import pytest

from neurogen.training.callbacks.early_stop import (
    EarlyStopConfig,
    EarlyStopMode,
    EarlyStopRule,
    EarlyStopper,
    build_early_stop_config,
    extract_top_directions,
    parse_metric_spec,
    parse_mode_token,
)


@dataclass
class _RunData:
    metrics: dict[str, float] = field(default_factory=dict)
    params: dict[str, str] = field(default_factory=dict)


@dataclass
class _RunInfo:
    run_id: str


@dataclass
class _Run:
    info: _RunInfo
    data: _RunData


@dataclass
class _MetricPoint:
    """One ``get_metric_history`` point: ``.value`` at ``.step``."""

    value: float
    step: int


class _FakeClient:
    def __init__(
        self,
        runs: list[_Run] | None = None,
        *,
        raises: bool = False,
        per_filter: dict[str, list[_Run]] | None = None,
        failing_filters: set[str] | None = None,
        history: dict[tuple[str, str], list[_MetricPoint]] | None = None,
        failing_history: set[tuple[str, str]] | None = None,
    ):
        self.runs = list(runs or [])
        self.raises = raises
        self.per_filter = per_filter
        self.failing_filters = failing_filters or set()
        self.history = history or {}
        self.failing_history = failing_history or set()
        self.calls: list[dict[str, object]] = []
        self.history_calls: list[tuple[str, str]] = []

    def search_runs(
        self,
        *,
        experiment_ids: list[str],
        filter_string: str = "",
        max_results: int = 200,
    ) -> list[_Run]:
        self.calls.append(
            {
                "experiment_ids": list(experiment_ids),
                "filter_string": filter_string,
                "max_results": max_results,
            }
        )
        if filter_string in self.failing_filters:
            raise RuntimeError("mlflow down")
        if self.per_filter is not None:
            return list(self.per_filter.get(filter_string, []))
        if self.raises:
            raise RuntimeError("mlflow down")
        return self.runs

    def get_metric_history(
        self, run_id: str, key: str
    ) -> list[_MetricPoint]:
        self.history_calls.append((run_id, key))
        if (run_id, key) in self.failing_history:
            raise RuntimeError("history down")
        return list(self.history.get((run_id, key), []))


def _point(value: float, step: int) -> _MetricPoint:
    return _MetricPoint(value=value, step=step)


def _run(run_id: str, **metrics: float) -> _Run:
    return _Run(info=_RunInfo(run_id), data=_RunData(metrics=dict(metrics)))


def _rule(
    metric: str,
    *,
    threshold: float = 0.05,
    patience: int = 2,
    direction: str = "max",
    mode: EarlyStopMode = EarlyStopMode.all_any_epoch,
    selector_metric: str | None = None,
    selector_direction: str | None = None,
) -> EarlyStopRule:
    return EarlyStopRule(
        metric=metric,
        threshold=threshold,
        patience=patience,
        direction=direction,
        mode=mode,
        selector_metric=selector_metric,
        selector_direction=selector_direction,
    )


def _stopper(
    *rules: EarlyStopRule,
    client: _FakeClient,
    parent_ids: tuple[str, ...] = (),
    run_names: tuple[str, ...] = (),
    mode: EarlyStopMode = EarlyStopMode.all_any_epoch,
    selector_metric: str | None = None,
    selector_direction: str | None = None,
    current_params: dict[str, str] | None = None,
) -> EarlyStopper:
    """Build a stopper; ``mode``/``selector_*`` default rules without their own.

    A rule that already carries a mode or selector keeps it, so mixed-mode
    tests set the mode on ``_rule`` and leave the helper defaults alone.
    """
    resolved = tuple(
        replace(
            rule,
            mode=mode,
            selector_metric=selector_metric,
            selector_direction=selector_direction,
        )
        if rule.mode is EarlyStopMode.all_any_epoch
        and rule.selector_metric is None
        else rule
        for rule in rules
    )
    return EarlyStopper(
        config=EarlyStopConfig(
            rules=resolved,
            parent_ids=parent_ids,
            run_names=run_names,
            default_mode=mode,
            default_selector_metric=selector_metric,
            default_selector_direction=selector_direction,
        ),
        client=client,
        experiment_id="exp-1",
        current_run_id="self",
        current_params=current_params,
    )


def test_reference_filters_use_one_and_only_query_per_predicate() -> None:
    stopper = _stopper(
        _rule("val_accuracy"),
        client=_FakeClient(),
        parent_ids=("p1", "p2"),
        run_names=("r1",),
    )
    assert stopper.reference_filters() == [
        'attributes.run_id != "self" AND '
        'tags.mlflow.parentRunId = "p1"',
        'attributes.run_id != "self" AND '
        'tags.mlflow.parentRunId = "p2"',
        'attributes.run_id != "self" AND '
        'attributes.run_name = "r1"',
    ]


def test_reference_filters_without_filters_only_excludes_self() -> None:
    stopper = _stopper(_rule("val_accuracy"), client=_FakeClient())
    assert stopper.reference_filters() == ['attributes.run_id != "self"']


def test_reference_filters_never_contain_or_or_parentheses() -> None:
    stopper = _stopper(
        _rule("val_accuracy"),
        client=_FakeClient(),
        parent_ids=("p1", "p2"),
        run_names=("r1",),
    )
    for filter_string in stopper.reference_filters():
        assert " OR " not in filter_string
        assert "(" not in filter_string
        assert ")" not in filter_string


def test_refresh_picks_best_value_in_each_direction() -> None:
    client = _FakeClient(
        [
            _run("a", val_accuracy=0.7, val_MAE=0.2),
            _run("b", val_accuracy=0.9, val_MAE=0.1),
        ]
    )
    stopper = _stopper(
        _rule("val_accuracy", direction="max"),
        _rule("val_MAE", direction="min"),
        client=client,
    )

    assert stopper.refresh(1) is True
    assert stopper.baselines == {"val_accuracy": 0.9, "val_MAE": 0.1}
    assert stopper.reference_run_ids == ("a", "b")
    assert stopper.last_good_epoch == 1


def test_stops_only_after_patience_failed_evaluations() -> None:
    client = _FakeClient([_run("a", val_accuracy=1.0)])
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2),
        client=client,
    )
    assert stopper.refresh(1) is True

    assert stopper.should_stop({"val_accuracy": 0.5}, 1) is False
    assert stopper.should_stop({"val_accuracy": 0.5}, 2) is True
    assert stopper.stopped is True
    assert stopper.stop_metric == "val_accuracy"
    assert stopper.stop_epoch == 2


def test_passing_evaluation_resets_patience() -> None:
    client = _FakeClient([_run("a", val_accuracy=1.0)])
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2),
        client=client,
    )
    assert stopper.refresh(1) is True

    assert stopper.should_stop({"val_accuracy": 0.5}, 1) is False
    assert stopper.should_stop({"val_accuracy": 0.95}, 2) is False
    assert stopper.should_stop({"val_accuracy": 0.5}, 3) is False
    assert stopper.should_stop({"val_accuracy": 0.5}, 4) is True
    assert stopper.stop_epoch == 4


def test_metric_absent_from_epoch_does_not_touch_counter() -> None:
    client = _FakeClient([_run("a", val_accuracy=1.0)])
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2),
        client=client,
    )
    assert stopper.refresh(1) is True

    # val_accuracy not evaluated this epoch: no increment, no reset.
    assert stopper.should_stop({"val_loss": 100.0}, 1) is False
    assert stopper.should_stop({"val_accuracy": 0.5}, 2) is False
    assert stopper.should_stop({"val_accuracy": 0.5}, 3) is True


def test_static_baseline_keeps_a_plain_threshold_reason() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=1.0)],
        history={("a", "val_accuracy"): [_point(1.0, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2),
        client=client,
    )
    assert stopper.refresh(1) is True

    assert stopper.should_stop({"val_accuracy": 0.5}, 1) is False
    assert stopper.should_stop({"val_accuracy": 0.95}, 2) is False
    assert stopper.should_stop({"val_accuracy": 0.5}, 3) is False
    assert stopper.should_stop({"val_accuracy": 0.5}, 4) is True
    assert stopper.stop_reason == "threshold"
    assert stopper.stop_epoch == 4


def test_retroactive_stop_when_the_baseline_tightens_mid_run() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=1.0)],
        history={("a", "val_accuracy"): [_point(1.0, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=3),
        client=client,
    )
    assert stopper.refresh(1) is True

    # Every value clears the looser 1.0 baseline.
    assert stopper.should_stop({"val_accuracy": 1.15}, 1) is False
    assert stopper.should_stop({"val_accuracy": 0.95}, 2) is False
    assert stopper.should_stop({"val_accuracy": 0.95}, 3) is False

    # A stricter reference point lands.  Under 1.2 only epoch 1 passed, so the
    # trailing count jumps straight to patience even though the current value
    # fails for the first time.
    client.history[("a", "val_accuracy")] = [
        _point(1.0, 1),
        _point(1.2, 4),
    ]
    assert stopper.refresh(4) is True
    assert stopper.baselines == {"val_accuracy": 1.2}

    assert stopper.should_stop({"val_accuracy": 0.95}, 4) is True
    assert stopper.stop_reason == "baseline_moved"
    assert stopper.stop_epoch == 4
    assert stopper.last_passing_epoch == 1


def test_loosening_baseline_recomputes_the_counter_down() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=1.0)],
        history={("a", "val_accuracy"): [_point(1.2, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=3),
        client=client,
    )
    assert stopper.refresh(1) is True

    assert stopper.should_stop({"val_accuracy": 0.95}, 1) is False
    assert stopper.should_stop({"val_accuracy": 0.95}, 2) is False

    # The reference loosens; 0.95 now sits inside the band, so the trailing
    # count recomputes to zero and the run keeps going.
    client.history[("a", "val_accuracy")] = [_point(1.0, 1)]
    assert stopper.refresh(3) is True
    assert stopper.should_stop({"val_accuracy": 0.95}, 3) is False
    assert stopper.stopped is False


def test_absent_epoch_between_a_pass_does_not_break_the_streak() -> None:
    client = _FakeClient([_run("a", val_accuracy=1.0)])
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2),
        client=client,
    )
    assert stopper.refresh(1) is True

    assert stopper.should_stop({"val_accuracy": 0.5}, 1) is False
    assert stopper.should_stop({}, 2) is False
    assert stopper.should_stop({"val_accuracy": 0.95}, 3) is False
    assert stopper.should_stop({"val_accuracy": 0.5}, 4) is False
    assert stopper.should_stop({"val_accuracy": 0.5}, 5) is True
    assert stopper.stop_epoch == 5


def test_a_baseline_move_on_one_metric_does_not_affect_another() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=1.0, val_loss=1.0)],
        history={
            ("a", "val_accuracy"): [_point(1.0, 1)],
            ("a", "val_loss"): [_point(1.0, 1)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2, direction="max"),
        _rule("val_loss", threshold=0.1, patience=5, direction="min"),
        client=client,
    )
    assert stopper.refresh(1) is True
    assert stopper.baselines == {
        "val_accuracy": 1.0,
        "val_loss": 1.0,
    }

    # val_accuracy fails once; val_loss sits inside its band.
    assert stopper.should_stop(
        {"val_accuracy": 0.5, "val_loss": 1.0}, 1
    ) is False

    # val_loss tightens sharply, but only val_accuracy reaches patience, and
    # its own baseline did not move, so the reason stays a plain threshold.
    client.history[("a", "val_loss")] = [_point(0.5, 1)]
    assert stopper.refresh(2) is True
    assert stopper.baselines == {
        "val_accuracy": 1.0,
        "val_loss": 0.5,
    }

    assert stopper.should_stop(
        {"val_accuracy": 0.5, "val_loss": 2.0}, 2
    ) is True
    assert stopper.stop_metric == "val_accuracy"
    assert stopper.stop_reason == "threshold"


def test_retroactive_stop_logs_the_moved_baseline(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=1.0)],
        history={("a", "val_accuracy"): [_point(1.0, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=3),
        client=client,
    )
    assert stopper.refresh(1) is True
    assert stopper.should_stop({"val_accuracy": 1.15}, 1) is False
    assert stopper.should_stop({"val_accuracy": 0.95}, 2) is False
    assert stopper.should_stop({"val_accuracy": 0.95}, 3) is False
    client.history[("a", "val_accuracy")] = [
        _point(1.0, 1),
        _point(1.2, 4),
    ]
    assert stopper.refresh(4) is True

    with caplog.at_level(logging.WARNING):
        assert stopper.should_stop({"val_accuracy": 0.95}, 4) is True

    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "baseline_moved" in message and "previous 1.0" in message
        for message in messages
    )


def test_search_merges_one_query_per_predicate() -> None:
    base = 'attributes.run_id != "self"'
    client = _FakeClient(
        per_filter={
            f'{base} AND tags.mlflow.parentRunId = "p1"': [
                _run("a", val_accuracy=0.7)
            ],
            f'{base} AND tags.mlflow.parentRunId = "p2"': [
                _run("b", val_accuracy=0.9)
            ],
        }
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        parent_ids=("p1", "p2"),
    )

    assert stopper.refresh(1) is True
    assert stopper.reference_run_ids == ("a", "b")
    assert stopper.baselines == {"val_accuracy": 0.9}


def test_search_dedupes_runs_returned_by_multiple_predicates() -> None:
    base = 'attributes.run_id != "self"'
    shared = _run("a", val_accuracy=0.8)
    client = _FakeClient(
        per_filter={
            f'{base} AND tags.mlflow.parentRunId = "p1"': [shared],
            f'{base} AND attributes.run_name = "r1"': [shared],
        }
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        parent_ids=("p1",),
        run_names=("r1",),
    )

    assert stopper.refresh(1) is True
    assert stopper.reference_run_ids == ("a",)


def test_partial_search_failure_uses_successful_predicates() -> None:
    base = 'attributes.run_id != "self"'
    failed = f'{base} AND tags.mlflow.parentRunId = "p1"'
    succeeded = f'{base} AND tags.mlflow.parentRunId = "p2"'
    client = _FakeClient(
        per_filter={succeeded: [_run("b", val_accuracy=0.9)]},
        failing_filters={failed},
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        parent_ids=("p1", "p2"),
    )

    assert stopper.refresh(1) is True
    assert stopper.reference_run_ids == ("b",)
    assert stopper.baselines == {"val_accuracy": 0.9}


def test_all_search_predicates_failing_returns_no_cache() -> None:
    base = 'attributes.run_id != "self"'
    client = _FakeClient(
        failing_filters={
            f'{base} AND tags.mlflow.parentRunId = "p1"',
            f'{base} AND tags.mlflow.parentRunId = "p2"',
        }
    )
    stopper = _stopper(
        _rule("val_accuracy", patience=1),
        client=client,
        parent_ids=("p1", "p2"),
    )

    assert stopper.refresh(1) is False


def test_generated_filters_parse_in_mlflow() -> None:
    mlflow_search = pytest.importorskip("mlflow.utils.search_utils")
    stopper = _stopper(
        _rule("val_accuracy"),
        client=_FakeClient(),
        parent_ids=("p1", "p2"),
        run_names=("r1",),
    )
    for filter_string in stopper.reference_filters():
        mlflow_search.SearchUtils.parse_search_filter(filter_string)


def test_refresh_without_cache_returns_false_and_does_not_stop() -> None:
    client = _FakeClient(raises=True)
    stopper = _stopper(
        _rule("val_accuracy", patience=1),
        client=client,
    )

    assert stopper.refresh(1) is False
    assert stopper.should_stop({"val_accuracy": 0.0}, 1) is False
    assert stopper.stopped is False


def test_failed_refresh_after_success_keeps_cached_baselines() -> None:
    client = _FakeClient([_run("a", val_accuracy=0.9)])
    stopper = _stopper(_rule("val_accuracy"), client=client)
    assert stopper.refresh(1) is True

    client.raises = True
    assert stopper.refresh(2) is True
    assert stopper.baselines == {"val_accuracy": 0.9}


def test_metric_absent_from_all_reference_runs_is_skipped() -> None:
    client = _FakeClient([_run("a", val_loss=0.1)])
    stopper = _stopper(_rule("val_accuracy"), client=client)

    assert stopper.refresh(1) is True
    assert stopper.baselines == {}
    # No baseline -> the rule cannot evaluate and never stops the run.
    assert stopper.should_stop({"val_accuracy": 0.0}, 1) is False


# --- all_at_epoch mode (EarlyStopMode.all_at_epoch) -------------------------------


def test_all_at_epoch_mode_picks_best_reference_value_at_the_matching_step() -> None:
    client = _FakeClient(
        [
            _run("a", val_accuracy=0.1, val_MAE=0.9),
            _run("b", val_accuracy=0.2, val_MAE=0.8),
        ],
        history={
            ("a", "val_accuracy"): [
                _point(0.7, 1),
                _point(0.95, 2),
                _point(0.2, 3),
            ],
            ("b", "val_accuracy"): [_point(0.8, 2)],
            ("a", "val_MAE"): [_point(0.4, 2), _point(0.9, 3)],
            ("b", "val_MAE"): [_point(0.3, 2)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy", direction="max"),
        _rule("val_MAE", direction="min"),
        client=client,
        mode=EarlyStopMode.all_at_epoch,
    )

    assert stopper.refresh(2) is True
    # Best among the step-2 points only; every other step is ignored.
    assert stopper.baselines == {"val_accuracy": 0.95, "val_MAE": 0.3}


def test_all_at_epoch_mode_ignores_references_without_a_point_at_the_step() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.9), _run("b", val_accuracy=0.9)],
        history={
            ("a", "val_accuracy"): [_point(0.7, 1)],
            ("b", "val_accuracy"): [_point(0.8, 2)],
        },
    )
    stopper = _stopper(_rule("val_accuracy"), client=client, mode=EarlyStopMode.all_at_epoch)

    assert stopper.refresh(2) is True
    # "a" has no step-2 point, so only "b" contributes.
    assert stopper.baselines == {"val_accuracy": 0.8}


def test_all_at_epoch_mode_with_no_reference_point_at_the_step_is_inert() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.9)],
        history={("a", "val_accuracy"): [_point(0.9, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2),
        client=client,
        mode=EarlyStopMode.all_at_epoch,
    )

    assert stopper.refresh(2) is True
    assert stopper.baselines == {}
    # No baseline -> no counter change and no stop, even with patience 2.
    assert stopper.should_stop({"val_accuracy": 0.0}, 2) is False
    assert stopper.should_stop({"val_accuracy": 0.0}, 2) is False
    assert stopper.stopped is False

    # A later step with a reference point counts from zero.
    client.history[("a", "val_accuracy")] = [_point(0.9, 3)]
    assert stopper.refresh(3) is True
    assert stopper.should_stop({"val_accuracy": 0.0}, 3) is False
    assert stopper.should_stop({"val_accuracy": 0.0}, 3) is True


def test_all_at_epoch_prime_has_no_step_baselines() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.9)],
        history={("a", "val_accuracy"): [_point(0.9, 1)]},
    )
    stopper = _stopper(_rule("val_accuracy"), client=client, mode=EarlyStopMode.all_at_epoch)

    assert stopper.prime() is True
    assert stopper.baselines == {}


def test_all_at_epoch_history_read_failure_skips_that_reference() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.9), _run("b", val_accuracy=0.9)],
        history={("b", "val_accuracy"): [_point(0.8, 1)]},
        failing_history={("a", "val_accuracy")},
    )
    stopper = _stopper(_rule("val_accuracy"), client=client, mode=EarlyStopMode.all_at_epoch)

    assert stopper.refresh(1) is True
    assert stopper.baselines == {"val_accuracy": 0.8}


def test_all_at_epoch_failed_refresh_keeps_cached_per_epoch_baselines() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.9)],
        history={("a", "val_accuracy"): [_point(0.9, 1)]},
    )
    stopper = _stopper(_rule("val_accuracy"), client=client, mode=EarlyStopMode.all_at_epoch)

    # No snapshot yet: a failed search reports "no cache".
    client.raises = True
    assert stopper.refresh(1) is False

    client.raises = False
    assert stopper.refresh(1) is True
    assert stopper.baselines == {"val_accuracy": 0.9}

    # A later failed refresh keeps the view and the cached baseline so every
    # mode can still re-judge its history against the last known reference.
    client.raises = True
    assert stopper.refresh(2) is True
    assert stopper.baselines == {"val_accuracy": 0.9}


def test_all_at_epoch_mode_warns_once_per_mismatched_param(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(
        [
            _Run(
                info=_RunInfo("a"),
                data=_RunData(
                    metrics={"val_accuracy": 0.9},
                    params={"examples_per_epoch": "200", "EPOCHS": "8"},
                ),
            )
        ],
        history={("a", "val_accuracy"): [_point(0.9, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.all_at_epoch,
        current_params={"examples_per_epoch": "100", "EPOCHS": "8"},
    )

    with caplog.at_level(logging.WARNING):
        assert stopper.refresh(1) is True
        assert stopper.refresh(2) is True

    warnings = [
        record.getMessage()
        for record in caplog.records
        if "step-aligned comparison" in record.getMessage()
    ]
    assert len(warnings) == 1
    message = warnings[0]
    assert "a" in message
    assert "examples_per_epoch" in message
    assert "200" in message and "100" in message
    # The matching EPOCHS value is not a mismatch.
    assert "EPOCHS" not in message


# --- all_any_epoch mode (EarlyStopMode.all_any_epoch) ----------------------------------------


def test_all_any_epoch_mode_scans_all_history_steps_including_future_ones() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.6)],
        history={
            ("a", "val_accuracy"): [
                _point(0.7, 1),
                _point(0.95, 2),
                _point(0.8, 3),
            ]
        },
    )
    stopper = _stopper(_rule("val_accuracy"), client=client)

    assert stopper.refresh(2) is True
    # Step 3 lies beyond the current epoch but still counts.
    assert stopper.baselines == {"val_accuracy": 0.95}


def test_all_any_epoch_mode_picks_min_for_minimised_metric_across_steps() -> None:
    client = _FakeClient(
        [_run("a", val_MAE=0.6)],
        history={
            ("a", "val_MAE"): [
                _point(0.5, 1),
                _point(0.2, 2),
                _point(0.4, 3),
            ]
        },
    )
    stopper = _stopper(_rule("val_MAE", direction="min"), client=client)

    assert stopper.refresh(2) is True
    assert stopper.baselines == {"val_MAE": 0.2}


def test_all_any_epoch_mode_prime_populates_baselines_from_history() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.6)],
        history={("a", "val_accuracy"): [_point(0.9, 1)]},
    )
    stopper = _stopper(_rule("val_accuracy"), client=client)

    assert stopper.prime() is True
    assert stopper.baselines == {"val_accuracy": 0.9}


def test_all_any_epoch_mode_falls_back_to_snapshot_when_history_is_empty() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.6)],
        history={("a", "val_accuracy"): []},
    )
    stopper = _stopper(_rule("val_accuracy"), client=client)

    assert stopper.refresh(1) is True
    assert stopper.baselines == {"val_accuracy": 0.6}
    # The reference run is read once; the current run is read once for the
    # self-history merge that supports resume.
    assert [
        call for call in client.history_calls if call[0] != "self"
    ] == [("a", "val_accuracy")]
    assert ("self", "val_accuracy") in client.history_calls


def test_all_any_epoch_mode_history_read_failure_skips_that_reference() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.95), _run("b", val_accuracy=0.8)],
        history={("b", "val_accuracy"): [_point(0.8, 1)]},
        failing_history={("a", "val_accuracy")},
    )
    stopper = _stopper(_rule("val_accuracy"), client=client)

    assert stopper.refresh(1) is True
    # "a" is skipped on the failed read; its 0.95 snapshot is not used.
    assert stopper.baselines == {"val_accuracy": 0.8}


def test_all_any_epoch_mode_ignores_nan_and_infinite_points() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.6)],
        history={
            ("a", "val_accuracy"): [
                _point(float("nan"), 1),
                _point(float("inf"), 2),
                _point(0.7, 3),
            ]
        },
    )
    stopper = _stopper(_rule("val_accuracy"), client=client)

    assert stopper.refresh(1) is True
    assert stopper.baselines == {"val_accuracy": 0.7}


# --- all_to_epoch mode (EarlyStopMode.all_to_epoch) ----------------------


def test_all_to_epoch_picks_best_at_or_before_the_epoch() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.6)],
        history={
            ("a", "val_accuracy"): [
                _point(0.7, 1),
                _point(0.95, 2),
                _point(0.8, 3),
                _point(0.99, 4),
            ]
        },
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.all_to_epoch,
    )

    assert stopper.refresh(3) is True
    # Step 3 is included, step 4 is excluded even though it is better.
    assert stopper.baselines == {"val_accuracy": 0.95}


def test_all_to_epoch_includes_the_current_epoch() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.6)],
        history={
            ("a", "val_accuracy"): [
                _point(0.4, 1),
                _point(0.9, 2),
            ]
        },
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.all_to_epoch,
    )

    assert stopper.refresh(2) is True
    assert stopper.baselines == {"val_accuracy": 0.9}


def test_all_to_epoch_picks_min_for_minimised_metric() -> None:
    client = _FakeClient(
        [_run("a", val_MAE=0.6)],
        history={
            ("a", "val_MAE"): [
                _point(0.5, 1),
                _point(0.2, 2),
                _point(0.1, 3),
            ]
        },
    )
    stopper = _stopper(
        _rule("val_MAE", direction="min"),
        client=client,
        mode=EarlyStopMode.all_to_epoch,
    )

    assert stopper.refresh(2) is True
    # Step 3 is excluded, so the best is 0.2 not 0.1.
    assert stopper.baselines == {"val_MAE": 0.2}


def test_all_to_epoch_takes_best_across_reference_runs() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.5), _run("b", val_accuracy=0.5)],
        history={
            ("a", "val_accuracy"): [_point(0.7, 1), _point(0.8, 2)],
            ("b", "val_accuracy"): [_point(0.9, 1)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.all_to_epoch,
    )

    assert stopper.refresh(2) is True
    assert stopper.baselines == {"val_accuracy": 0.9}


def test_all_to_epoch_has_no_snapshot_fallback() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.9)],
        history={("a", "val_accuracy"): [_point(0.8, 3)]},
    )
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2),
        client=client,
        mode=EarlyStopMode.all_to_epoch,
    )

    assert stopper.refresh(2) is True
    # Only a future point exists, so the rule is inert: no snapshot fallback.
    assert stopper.baselines == {}
    assert stopper.should_stop({"val_accuracy": 0.0}, 2) is False
    assert stopper.stopped is False


def test_all_to_epoch_prime_has_no_baselines() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.9)],
        history={("a", "val_accuracy"): [_point(0.9, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.all_to_epoch,
    )

    assert stopper.prime() is True
    assert stopper.baselines == {}


def test_all_to_epoch_history_read_failure_skips_that_reference() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.95), _run("b", val_accuracy=0.8)],
        history={("b", "val_accuracy"): [_point(0.8, 1)]},
        failing_history={("a", "val_accuracy")},
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.all_to_epoch,
    )

    assert stopper.refresh(1) is True
    # "a" is skipped on the failed read; its 0.95 snapshot is not used.
    assert stopper.baselines == {"val_accuracy": 0.8}


def test_all_to_epoch_failed_refresh_keeps_cached_baselines() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.9)],
        history={("a", "val_accuracy"): [_point(0.9, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.all_to_epoch,
    )

    assert stopper.refresh(1) is True
    assert stopper.baselines == {"val_accuracy": 0.9}

    # A failed refresh keeps the cached view and baseline for every mode.
    client.raises = True
    assert stopper.refresh(2) is True
    assert stopper.baselines == {"val_accuracy": 0.9}


def test_all_to_epoch_warns_once_per_mismatched_param(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(
        [
            _Run(
                info=_RunInfo("a"),
                data=_RunData(
                    metrics={"val_accuracy": 0.9},
                    params={"examples_per_epoch": "200", "EPOCHS": "8"},
                ),
            )
        ],
        history={("a", "val_accuracy"): [_point(0.9, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.all_to_epoch,
        current_params={"examples_per_epoch": "100", "EPOCHS": "8"},
    )

    with caplog.at_level(logging.WARNING):
        assert stopper.refresh(1) is True
        assert stopper.refresh(2) is True

    warnings = [
        record.getMessage()
        for record in caplog.records
        if "step-aligned comparison" in record.getMessage()
    ]
    assert len(warnings) == 1
    message = warnings[0]
    assert "a" in message
    assert "examples_per_epoch" in message
    assert "200" in message and "100" in message
    assert "EPOCHS" not in message


# --- align_to_best modes ----------------------------------------------------


def test_align_to_best_selects_the_best_selector_run_and_prefixes() -> None:
    client = _FakeClient(
        [
            _run("a", val_loss=0.4),
            _run("b", val_loss=0.3),
            _run("c", val_loss=0.5),
        ],
        history={
            ("a", "val_loss"): [_point(0.4, 1), _point(0.2, 2)],
            ("b", "val_loss"): [_point(0.3, 1)],
            ("c", "val_loss"): [_point(0.5, 1)],
            ("a", "val_accuracy"): [
                _point(0.6, 1),
                _point(0.7, 2),
                _point(0.9, 3),
            ],
            ("b", "val_accuracy"): [_point(0.5, 1)],
            ("c", "val_accuracy"): [_point(0.4, 1)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy", direction="max"),
        client=client,
        mode=EarlyStopMode.align_to_best,
        selector_metric="val_loss",
        selector_direction="min",
    )

    assert stopper.refresh(2) is True
    # "a" wins the selector: 0.2 is the smallest val_loss over any epoch.
    assert stopper.selected_reference_runs["val_loss"] == "a"
    # Prefix baseline from "a" only: its step-2 point is excluded at epoch 1.
    assert stopper.baselines == {"val_accuracy": 0.7}
    assert stopper.refresh(1) is True
    assert stopper.baselines == {"val_accuracy": 0.6}


def test_align_to_best_at_epoch_uses_only_the_selected_run_at_the_step() -> None:
    client = _FakeClient(
        [_run("a", val_loss=0.3), _run("b", val_loss=0.2)],
        history={
            ("a", "val_loss"): [_point(0.3, 1)],
            ("b", "val_loss"): [_point(0.2, 1)],
            ("a", "val_accuracy"): [_point(0.6, 2), _point(0.8, 3)],
            ("b", "val_accuracy"): [_point(0.95, 2)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy", direction="max"),
        client=client,
        mode=EarlyStopMode.align_to_best_at_epoch,
        selector_metric="val_loss",
        selector_direction="min",
    )

    assert stopper.refresh(2) is True
    assert stopper.selected_reference_runs["val_loss"] == "b"
    # Only "b" counts, and only its step-2 point.
    assert stopper.baselines == {"val_accuracy": 0.95}
    # "b" has no point at step 3: inert for that epoch.
    assert stopper.refresh(3) is True
    assert stopper.baselines == {}


def test_align_to_best_selector_metric_need_not_be_watched() -> None:
    client = _FakeClient(
        [_run("a", val_loss=0.5), _run("b", val_loss=0.1)],
        history={
            ("a", "val_loss"): [_point(0.5, 1)],
            ("b", "val_loss"): [_point(0.1, 1)],
            ("a", "val_accuracy"): [_point(0.9, 1)],
            ("b", "val_accuracy"): [_point(0.4, 1)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy", direction="max"),
        client=client,
        mode=EarlyStopMode.align_to_best,
        selector_metric="val_loss",
        selector_direction="min",
    )

    assert stopper.refresh(1) is True
    assert stopper.selected_reference_runs["val_loss"] == "b"
    assert stopper.baselines == {"val_accuracy": 0.4}


def test_align_to_best_tie_breaks_on_run_id_ascending() -> None:
    client = _FakeClient(
        [_run("b", val_loss=0.2), _run("a", val_loss=0.2)],
        history={
            ("a", "val_loss"): [_point(0.2, 1)],
            ("b", "val_loss"): [_point(0.2, 1)],
            ("a", "val_accuracy"): [_point(0.6, 1)],
            ("b", "val_accuracy"): [_point(0.9, 1)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy", direction="max"),
        client=client,
        mode=EarlyStopMode.align_to_best,
        selector_metric="val_loss",
        selector_direction="min",
    )

    assert stopper.refresh(1) is True
    assert stopper.selected_reference_runs["val_loss"] == "a"
    assert stopper.baselines == {"val_accuracy": 0.6}


def test_align_to_best_takes_max_for_a_maximised_selector() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.5), _run("b", val_accuracy=0.7)],
        history={
            ("a", "val_accuracy"): [_point(0.5, 1)],
            ("b", "val_accuracy"): [_point(0.7, 1)],
            ("a", "val_loss"): [_point(0.3, 1)],
            ("b", "val_loss"): [_point(0.4, 1)],
        },
    )
    stopper = _stopper(
        _rule("val_loss", direction="min"),
        client=client,
        mode=EarlyStopMode.align_to_best,
        selector_metric="val_accuracy",
        selector_direction="max",
    )

    assert stopper.refresh(1) is True
    assert stopper.selected_reference_runs["val_accuracy"] == "b"
    assert stopper.baselines == {"val_loss": 0.4}


def test_align_to_best_without_selector_is_inert_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.9)],
        history={("a", "val_accuracy"): [_point(0.9, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.align_to_best,
    )

    with caplog.at_level(logging.WARNING):
        assert stopper.refresh(1) is True
    assert stopper.baselines == {}
    assert stopper.selected_reference_runs == {}
    assert any(
        "no selector metric" in record.getMessage()
        for record in caplog.records
    )


def test_align_to_best_absent_selector_metric_selects_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.9)],
        history={("a", "val_accuracy"): [_point(0.9, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.align_to_best,
        selector_metric="val_loss",
        selector_direction="min",
    )

    with caplog.at_level(logging.WARNING):
        assert stopper.refresh(1) is True
    assert stopper.baselines == {}
    assert stopper.selected_reference_runs["val_loss"] is None
    assert any(
        "absent from all" in record.getMessage() for record in caplog.records
    )


def test_align_to_best_selector_history_failure_skips_that_run() -> None:
    client = _FakeClient(
        [_run("a", val_loss=0.1), _run("b", val_loss=0.2)],
        history={
            ("b", "val_loss"): [_point(0.2, 1)],
            ("b", "val_accuracy"): [_point(0.8, 1)],
        },
        failing_history={("a", "val_loss")},
    )
    stopper = _stopper(
        _rule("val_accuracy", direction="max"),
        client=client,
        mode=EarlyStopMode.align_to_best,
        selector_metric="val_loss",
        selector_direction="min",
    )

    assert stopper.refresh(1) is True
    assert stopper.selected_reference_runs["val_loss"] == "b"
    assert stopper.baselines == {"val_accuracy": 0.8}


def test_align_to_best_prime_selects_without_baselines() -> None:
    client = _FakeClient(
        [_run("a", val_loss=0.2)],
        history={
            ("a", "val_loss"): [_point(0.2, 1)],
            ("a", "val_accuracy"): [_point(0.8, 1)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.align_to_best,
        selector_metric="val_loss",
        selector_direction="min",
    )

    assert stopper.prime() is True
    assert stopper.selected_reference_runs["val_loss"] == "a"
    assert stopper.baselines == {}


def test_align_to_best_failed_refresh_keeps_baselines() -> None:
    client = _FakeClient(
        [_run("a", val_loss=0.2)],
        history={
            ("a", "val_loss"): [_point(0.2, 1)],
            ("a", "val_accuracy"): [_point(0.8, 1)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.align_to_best,
        selector_metric="val_loss",
        selector_direction="min",
    )

    client.raises = True
    assert stopper.refresh(1) is False
    client.raises = False
    assert stopper.refresh(1) is True
    assert stopper.baselines == {"val_accuracy": 0.8}

    client.raises = True
    assert stopper.refresh(2) is True
    assert stopper.baselines == {"val_accuracy": 0.8}


def test_align_to_best_at_epoch_failed_refresh_keeps_baselines() -> None:
    client = _FakeClient(
        [_run("a", val_loss=0.2)],
        history={
            ("a", "val_loss"): [_point(0.2, 1)],
            ("a", "val_accuracy"): [_point(0.8, 1)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.align_to_best_at_epoch,
        selector_metric="val_loss",
        selector_direction="min",
    )

    assert stopper.refresh(1) is True
    assert stopper.baselines == {"val_accuracy": 0.8}
    client.raises = True
    assert stopper.refresh(2) is True
    assert stopper.baselines == {"val_accuracy": 0.8}


def test_align_to_best_logs_selection_changes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(
        [_run("a", val_loss=0.2), _run("b", val_loss=0.4)],
        history={
            ("a", "val_loss"): [_point(0.2, 1)],
            ("b", "val_loss"): [_point(0.4, 1)],
            ("a", "val_accuracy"): [_point(0.8, 1)],
            ("b", "val_accuracy"): [_point(0.8, 1)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.align_to_best,
        selector_metric="val_loss",
        selector_direction="min",
    )

    with caplog.at_level(logging.INFO):
        assert stopper.refresh(1) is True
        assert stopper.selected_reference_runs["val_loss"] == "a"
        client.history[("b", "val_loss")] = [_point(0.01, 1)]
        assert stopper.refresh(2) is True
        assert stopper.selected_reference_runs["val_loss"] == "b"

    changes = [
        record.getMessage()
        for record in caplog.records
        if "selected reference run changed" in record.getMessage()
    ]
    assert len(changes) == 2
    assert "a" in changes[0] and "b" in changes[1]
    assert "val_loss" in changes[1]


def test_align_to_best_warns_once_per_mismatched_param(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(
        [
            _Run(
                info=_RunInfo("a"),
                data=_RunData(
                    metrics={"val_loss": 0.2},
                    params={"examples_per_epoch": "200"},
                ),
            )
        ],
        history={
            ("a", "val_loss"): [_point(0.2, 1)],
            ("a", "val_accuracy"): [_point(0.9, 1)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        client=client,
        mode=EarlyStopMode.align_to_best,
        selector_metric="val_loss",
        selector_direction="min",
        current_params={"examples_per_epoch": "100"},
    )

    with caplog.at_level(logging.WARNING):
        assert stopper.refresh(1) is True
        assert stopper.refresh(2) is True

    warnings = [
        record.getMessage()
        for record in caplog.records
        if "step-aligned comparison" in record.getMessage()
    ]
    assert len(warnings) == 1


def test_all_runs_warning_fires_once_at_prime(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient([_run("a", val_accuracy=0.9)])
    stopper = _stopper(_rule("val_accuracy"), client=client)

    with caplog.at_level(logging.WARNING):
        assert stopper.prime() is True
        assert stopper.prime() is True

    warnings = [
        record.getMessage()
        for record in caplog.records
        if "compare against every other run" in record.getMessage()
    ]
    assert len(warnings) == 1


def test_all_runs_warning_fires_when_the_prime_refresh_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(raises=True)
    stopper = _stopper(_rule("val_accuracy"), client=client)

    with caplog.at_level(logging.WARNING):
        assert stopper.prime() is False

    warnings = [
        record.getMessage()
        for record in caplog.records
        if "compare against every other run" in record.getMessage()
    ]
    assert len(warnings) == 1


def test_all_runs_warning_suppressed_with_a_filter(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient([_run("a", val_accuracy=0.9)])
    stopper = _stopper(
        _rule("val_accuracy"), client=client, parent_ids=("p1",)
    )

    with caplog.at_level(logging.WARNING):
        assert stopper.prime() is True

    warnings = [
        record.getMessage()
        for record in caplog.records
        if "compare against every other run" in record.getMessage()
    ]
    assert warnings == []


def test_parse_metric_spec_defaults() -> None:
    rule = parse_metric_spec(
        "val_accuracy", threshold=0.05, patience=5, directions={}
    )
    assert rule == EarlyStopRule(
        metric="val_accuracy",
        threshold=0.05,
        patience=5,
        direction="max",
    )


def test_parse_metric_spec_trims_surrounding_whitespace() -> None:
    rule = parse_metric_spec(
        " val_accuracy : t = 0.1 , p = 2 ",
        threshold=0.05,
        patience=5,
        directions={},
    )
    assert rule == EarlyStopRule(
        metric="val_accuracy",
        threshold=0.1,
        patience=2,
        direction="max",
    )


def test_parse_metric_spec_explicit_threshold_and_patience() -> None:
    rule = parse_metric_spec(
        "val_loss:t=0.2,p=3", threshold=0.05, patience=5, directions={}
    )
    assert rule == EarlyStopRule(
        metric="val_loss",
        threshold=0.2,
        patience=3,
        direction="min",
    )


def test_parse_metric_spec_long_parameter_aliases() -> None:
    rule = parse_metric_spec(
        "val_loss:threshold=0.2,patience=3",
        threshold=0.05,
        patience=5,
        directions={},
    )
    assert rule == EarlyStopRule(
        metric="val_loss",
        threshold=0.2,
        patience=3,
        direction="min",
    )


def test_parse_metric_spec_parameter_order_is_independent() -> None:
    rule = parse_metric_spec(
        "val_loss:p=3,t=0.2", threshold=0.05, patience=5, directions={}
    )
    assert rule.threshold == 0.2
    assert rule.patience == 3


def test_parse_metric_spec_partial_parameters_keep_defaults() -> None:
    threshold_only = parse_metric_spec(
        "val_loss:t=0.2", threshold=0.05, patience=5, directions={}
    )
    assert threshold_only.threshold == 0.2
    assert threshold_only.patience == 5

    patience_only = parse_metric_spec(
        "val_loss:p=3", threshold=0.05, patience=5, directions={}
    )
    assert patience_only.threshold == 0.05
    assert patience_only.patience == 3


def test_parse_metric_spec_honours_direction_override() -> None:
    rule = parse_metric_spec(
        "custom_metric",
        threshold=0.05,
        patience=5,
        directions={"custom_metric": "min"},
    )
    assert rule.direction == "min"


def test_parse_metric_spec_rejects_invalid_direction() -> None:
    with pytest.raises(ValueError, match="expected 'min' or 'max'"):
        parse_metric_spec(
            "x",
            threshold=0.05,
            patience=5,
            directions={"x": "highest"},
        )


def test_parse_metric_spec_unknown_metric_raises() -> None:
    with pytest.raises(ValueError, match="Unknown early-stop metric"):
        parse_metric_spec(
            "mystery_metric", threshold=0.05, patience=5, directions={}
        )


def test_parse_metric_spec_bad_threshold_raises() -> None:
    with pytest.raises(ValueError, match="Invalid threshold"):
        parse_metric_spec(
            "val_accuracy:t=abc", threshold=0.05, patience=5, directions={}
        )


def test_parse_metric_spec_negative_threshold_raises() -> None:
    with pytest.raises(ValueError, match="must be >= 0"):
        parse_metric_spec(
            "val_accuracy:t=-0.1", threshold=0.05, patience=5, directions={}
        )


def test_parse_metric_spec_bad_patience_raises() -> None:
    with pytest.raises(ValueError, match="must be >= 1"):
        parse_metric_spec(
            "val_accuracy:p=0", threshold=0.05, patience=5, directions={}
        )


def test_parse_metric_spec_non_integer_patience_raises() -> None:
    with pytest.raises(ValueError, match="Invalid patience"):
        parse_metric_spec(
            "val_accuracy:p=abc", threshold=0.05, patience=5, directions={}
        )


def test_parse_metric_spec_rejects_duplicate_threshold() -> None:
    with pytest.raises(ValueError, match="Duplicate threshold"):
        parse_metric_spec(
            "val_accuracy:t=0.1,threshold=0.2",
            threshold=0.05,
            patience=5,
            directions={},
        )


def test_parse_metric_spec_rejects_duplicate_patience() -> None:
    with pytest.raises(ValueError, match="Duplicate patience"):
        parse_metric_spec(
            "val_accuracy:p=2,patience=3",
            threshold=0.05,
            patience=5,
            directions={},
        )


def test_parse_metric_spec_rejects_unknown_parameter() -> None:
    with pytest.raises(ValueError, match="Unknown parameter 'd'"):
        parse_metric_spec(
            "val_accuracy:d=2", threshold=0.05, patience=5, directions={}
        )


def test_parse_metric_spec_rejects_empty_value() -> None:
    with pytest.raises(ValueError, match="Invalid parameter"):
        parse_metric_spec(
            "val_accuracy:t=", threshold=0.05, patience=5, directions={}
        )


def test_parse_metric_spec_rejects_missing_equals() -> None:
    with pytest.raises(ValueError, match="Invalid parameter"):
        parse_metric_spec(
            "val_accuracy:t", threshold=0.05, patience=5, directions={}
        )


def test_parse_metric_spec_rejects_empty_name() -> None:
    with pytest.raises(ValueError, match="requires a name"):
        parse_metric_spec(
            ":t=0.1", threshold=0.05, patience=5, directions={}
        )


def test_parse_metric_spec_rejects_empty_parameters() -> None:
    with pytest.raises(ValueError, match="Invalid early-stop metric"):
        parse_metric_spec(
            "val_accuracy:", threshold=0.05, patience=5, directions={}
        )


def test_parse_metric_spec_rejects_positional_syntax() -> None:
    with pytest.raises(ValueError, match="Invalid parameter"):
        parse_metric_spec(
            "val_accuracy:0.1:2", threshold=0.05, patience=5, directions={}
        )


def test_parse_mode_token_accepts_the_three_all_modes() -> None:
    for name in ("all_any_epoch", "all_to_epoch", "all_at_epoch"):
        mode, selector = parse_mode_token(name)
        assert mode.value == name
        assert selector is None


def test_parse_mode_token_takes_a_selector_for_align_modes() -> None:
    for name in ("align_to_best", "align_to_best_at_epoch"):
        mode, selector = parse_mode_token(f"{name}:val_loss")
        assert mode.value == name
        assert selector == "val_loss"


def test_parse_mode_token_splits_on_the_first_colon_only() -> None:
    mode, selector = parse_mode_token("align_to_best:val_loss")
    assert mode is EarlyStopMode.align_to_best
    assert selector == "val_loss"


def test_parse_mode_token_rejects_an_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Invalid --early-stop-mode"):
        parse_mode_token("bogus")


def test_parse_mode_token_rejects_a_second_colon() -> None:
    with pytest.raises(ValueError, match="at most one"):
        parse_mode_token("align_to_best:val_loss:extra")


def test_parse_mode_token_rejects_an_empty_selector() -> None:
    with pytest.raises(ValueError, match="empty selector"):
        parse_mode_token("align_to_best:")


def test_parse_mode_token_requires_a_selector_for_align_modes() -> None:
    with pytest.raises(ValueError, match="requires a selector metric"):
        parse_mode_token("align_to_best")
    with pytest.raises(ValueError, match="requires a selector metric"):
        parse_mode_token("align_to_best_at_epoch")


def test_parse_mode_token_rejects_a_selector_for_all_modes() -> None:
    with pytest.raises(ValueError, match="does not take a selector metric"):
        parse_mode_token("all_to_epoch:val_loss")


def test_build_early_stop_config_resolves_selector_direction() -> None:
    config = build_early_stop_config(
        specs=["val_accuracy"],
        threshold=0.05,
        patience=5,
        parent_ids=[],
        run_names=[],
        directions={},
        default_mode=EarlyStopMode.align_to_best,
        default_selector_metric="val_loss",
    )
    assert config.default_selector_metric == "val_loss"
    assert config.default_selector_direction == "min"
    assert config.rules[0].mode is EarlyStopMode.align_to_best
    assert config.rules[0].selector_metric == "val_loss"
    assert config.rules[0].selector_direction == "min"

    overridden = build_early_stop_config(
        specs=["val_accuracy"],
        threshold=0.05,
        patience=5,
        parent_ids=[],
        run_names=[],
        directions={"custom_metric": "max"},
        default_mode=EarlyStopMode.align_to_best_at_epoch,
        default_selector_metric="custom_metric",
    )
    assert overridden.default_selector_direction == "max"
    assert overridden.rules[0].selector_direction == "max"


def test_build_early_stop_config_rejects_unknown_selector_metric() -> None:
    with pytest.raises(ValueError, match="Unknown early-stop selector metric"):
        build_early_stop_config(
            specs=["val_accuracy"],
            threshold=0.05,
            patience=5,
            parent_ids=[],
            run_names=[],
            directions={},
            default_mode=EarlyStopMode.align_to_best,
            default_selector_metric="not_a_real_metric",
        )


def test_build_early_stop_config_requires_a_selector_for_align_modes() -> None:
    with pytest.raises(ValueError, match="requires a selector metric"):
        build_early_stop_config(
            specs=["val_accuracy"],
            threshold=0.05,
            patience=5,
            parent_ids=[],
            run_names=[],
            directions={},
            default_mode=EarlyStopMode.align_to_best,
        )


def test_build_early_stop_config_rejects_selector_for_all_modes() -> None:
    with pytest.raises(ValueError, match="does not take a selector metric"):
        build_early_stop_config(
            specs=["val_accuracy"],
            threshold=0.05,
            patience=5,
            parent_ids=[],
            run_names=[],
            directions={},
            default_mode=EarlyStopMode.all_to_epoch,
            default_selector_metric="val_loss",
        )


def test_build_early_stop_config_requires_a_metric() -> None:
    with pytest.raises(ValueError, match="at least one"):
        build_early_stop_config(
            specs=[],
            threshold=0.05,
            patience=5,
            parent_ids=[],
            run_names=[],
            directions={},
        )


def test_build_early_stop_config_rejects_duplicate_metrics() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        build_early_stop_config(
            specs=["val_accuracy", "val_accuracy:t=0.2"],
            threshold=0.05,
            patience=5,
            parent_ids=[],
            run_names=[],
            directions={},
        )


def test_build_early_stop_config_carries_filters() -> None:
    config = build_early_stop_config(
        specs=["val_accuracy:t=0.1,p=2"],
        threshold=0.05,
        patience=5,
        parent_ids=["p1"],
        run_names=["r1"],
        directions={},
    )
    assert config.enabled is True
    assert config.parent_ids == ("p1",)
    assert config.run_names == ("r1",)
    assert config.rules == (
        EarlyStopRule(
            metric="val_accuracy",
            threshold=0.1,
            patience=2,
            direction="max",
        ),
    )


def test_build_early_stop_config_carries_mode_and_auto_parent() -> None:
    config = build_early_stop_config(
        specs=["val_accuracy"],
        threshold=0.05,
        patience=5,
        parent_ids=[],
        run_names=[],
        directions={},
        default_mode=EarlyStopMode.all_at_epoch,
    )
    assert config.default_mode is EarlyStopMode.all_at_epoch
    assert config.rules[0].mode is EarlyStopMode.all_at_epoch

    all_to_epoch = build_early_stop_config(
        specs=["val_accuracy"],
        threshold=0.05,
        patience=5,
        parent_ids=[],
        run_names=[],
        directions={},
        default_mode=EarlyStopMode.all_to_epoch,
    )
    assert all_to_epoch.default_mode is EarlyStopMode.all_to_epoch

    default = build_early_stop_config(
        specs=["val_accuracy"],
        threshold=0.05,
        patience=5,
        parent_ids=[],
        run_names=[],
        directions={},
    )
    assert default.default_mode is EarlyStopMode.all_any_epoch
    assert default.auto_parent is True
    assert default.default_selector_metric is None
    assert default.default_selector_direction is None
    assert default.rules[0].mode is EarlyStopMode.all_any_epoch
    assert default.rules[0].selector_metric is None


def test_build_early_stop_config_accepts_auto_parent_false() -> None:
    config = build_early_stop_config(
        specs=["val_accuracy"],
        threshold=0.05,
        patience=5,
        parent_ids=[],
        run_names=[],
        directions={},
        auto_parent=False,
    )
    assert config.auto_parent is False


def test_reference_scope_is_all_runs_without_filters() -> None:
    config = EarlyStopConfig(
        rules=(_rule("val_accuracy"),),
    )
    assert config.reference_scope == "all_runs"


def test_reference_scope_is_filtered_with_parent_ids() -> None:
    config = EarlyStopConfig(
        rules=(_rule("val_accuracy"),),
        parent_ids=("p1",),
    )
    assert config.reference_scope == "filtered"


def test_reference_scope_is_filtered_with_run_names() -> None:
    config = EarlyStopConfig(
        rules=(_rule("val_accuracy"),),
        run_names=("sweep",),
    )
    assert config.reference_scope == "filtered"


def test_log_early_stop_params_includes_mode_and_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from neurogen.training.pipeline import train as train_pipeline

    captured: dict[str, str] = {}
    monkeypatch.setattr(
        train_pipeline, "log_params_guarded", captured.update
    )

    train_pipeline._log_early_stop_params(
        EarlyStopConfig(
            rules=(
                EarlyStopRule(
                    metric="val_accuracy",
                    threshold=0.1,
                    patience=2,
                    direction="max",
                    mode=EarlyStopMode.align_to_best,
                    selector_metric="val_loss",
                    selector_direction="min",
                ),
                EarlyStopRule(
                    metric="val_loss",
                    threshold=0.05,
                    patience=3,
                    direction="min",
                ),
            ),
            parent_ids=("p1",),
            default_mode=EarlyStopMode.all_at_epoch,
            auto_parent=False,
        )
    )

    assert captured["early_stop.default_mode"] == "all_at_epoch"
    assert captured["early_stop.val_accuracy.mode"] == "align_to_best"
    assert captured["early_stop.val_loss.mode"] == "all_any_epoch"
    assert captured["early_stop.auto_parent"] == "False"
    assert captured["early_stop.reference_scope"] == "filtered"
    assert "early_stop.mode" not in captured
    assert "early_stop.selector_metric" not in captured
    assert "early_stop.val_accuracy.selector_metric" not in captured


def test_extract_top_directions_plain_assignment() -> None:
    source = b"_TOP_DIRECTIONS = {'val_accuracy': 'max'}\n"
    assert extract_top_directions(source) == {"val_accuracy": "max"}


def test_extract_top_directions_annotated_assignment() -> None:
    source = b"_TOP_DIRECTIONS: dict[str, str] = {'x': 'min'}\n"
    assert extract_top_directions(source) == {"x": "min"}


def test_extract_top_directions_missing_or_unparsable() -> None:
    assert extract_top_directions(None) == {}
    assert extract_top_directions(b"") == {}
    assert extract_top_directions(b"x = 1\n") == {}
    assert extract_top_directions(b"def (\n") == {}


# --- per-metric modes -------------------------------------------------------


def test_parse_metric_spec_accepts_mode_param() -> None:
    rule = parse_metric_spec(
        "val_MAE:p=2,t=0.03,m=align_to_best:val_loss",
        threshold=0.05,
        patience=5,
        directions={},
    )
    assert rule.metric == "val_MAE"
    assert rule.threshold == 0.03
    assert rule.patience == 2
    assert rule.mode is EarlyStopMode.align_to_best
    assert rule.selector_metric == "val_loss"
    assert rule.selector_direction == "min"


def test_parse_metric_spec_accepts_mode_alias() -> None:
    rule = parse_metric_spec(
        "val_MAE:mode=all_to_epoch",
        threshold=0.05,
        patience=5,
        directions={},
    )
    assert rule.mode is EarlyStopMode.all_to_epoch
    assert rule.selector_metric is None


def test_parse_metric_spec_mode_selector_keeps_its_colon() -> None:
    # The spec colon is consumed by the first partition only, so the nested
    # selector colon stays inside the mode value.
    rule = parse_metric_spec(
        "val_MAE:p=2,m=align_to_best:val_loss",
        threshold=0.05,
        patience=5,
        directions={},
    )
    assert rule.patience == 2
    assert rule.mode is EarlyStopMode.align_to_best
    assert rule.selector_metric == "val_loss"


def test_parse_metric_spec_rejects_duplicate_mode() -> None:
    with pytest.raises(ValueError, match="Duplicate mode"):
        parse_metric_spec(
            "val_MAE:m=all_to_epoch,mode=all_any_epoch",
            threshold=0.05,
            patience=5,
            directions={},
        )


def test_parse_metric_spec_requires_selector_for_align_mode() -> None:
    with pytest.raises(ValueError, match="requires a selector metric"):
        parse_metric_spec(
            "val_MAE:m=align_to_best",
            threshold=0.05,
            patience=5,
            directions={},
        )


def test_parse_metric_spec_rejects_selector_on_all_mode() -> None:
    with pytest.raises(ValueError, match="does not take a selector metric"):
        parse_metric_spec(
            "val_MAE:m=all_to_epoch:val_loss",
            threshold=0.05,
            patience=5,
            directions={},
        )



def test_parse_metric_spec_rejects_a_second_colon_in_the_mode() -> None:
    with pytest.raises(ValueError, match="at most one ':'"):
        parse_metric_spec(
            "val_MAE:m=align_to_best:val_loss:extra",
            threshold=0.05,
            patience=5,
            directions={},
        )


def test_parse_metric_spec_rejects_an_empty_selector() -> None:
    with pytest.raises(ValueError, match="empty selector metric"):
        parse_metric_spec(
            "val_MAE:m=align_to_best:",
            threshold=0.05,
            patience=5,
            directions={},
        )


def test_parse_metric_spec_inherits_default_mode_pair() -> None:
    rule = parse_metric_spec(
        "val_MAE",
        threshold=0.05,
        patience=5,
        directions={},
        default_mode=EarlyStopMode.align_to_best,
        default_selector_metric="val_loss",
    )
    assert rule.mode is EarlyStopMode.align_to_best
    assert rule.selector_metric == "val_loss"
    assert rule.selector_direction == "min"


def test_parse_metric_spec_own_mode_drops_the_default_selector() -> None:
    rule = parse_metric_spec(
        "val_MAE:m=all_to_epoch",
        threshold=0.05,
        patience=5,
        directions={},
        default_mode=EarlyStopMode.align_to_best,
        default_selector_metric="val_loss",
    )
    assert rule.mode is EarlyStopMode.all_to_epoch
    assert rule.selector_metric is None
    assert rule.selector_direction is None


def test_build_early_stop_config_applies_per_rule_modes() -> None:
    config = build_early_stop_config(
        specs=[
            "val_MAE:p=2,t=0.03,m=align_to_best:val_loss",
            "val_loss:p=5,t=0.05",
        ],
        threshold=0.05,
        patience=5,
        parent_ids=(),
        run_names=(),
        directions={},
        default_mode=EarlyStopMode.all_to_epoch,
    )
    assert config.default_mode is EarlyStopMode.all_to_epoch
    align_rule, inherited_rule = config.rules
    assert align_rule.mode is EarlyStopMode.align_to_best
    assert align_rule.selector_metric == "val_loss"
    assert align_rule.selector_direction == "min"
    assert inherited_rule.mode is EarlyStopMode.all_to_epoch
    assert inherited_rule.selector_metric is None


def test_build_early_stop_config_inherits_default_selector_pair() -> None:
    config = build_early_stop_config(
        specs=["val_MAE"],
        threshold=0.05,
        patience=5,
        parent_ids=(),
        run_names=(),
        directions={},
        default_mode=EarlyStopMode.align_to_best,
        default_selector_metric="val_loss",
    )
    assert config.default_selector_metric == "val_loss"
    assert config.default_selector_direction == "min"
    rule = config.rules[0]
    assert rule.mode is EarlyStopMode.align_to_best
    assert rule.selector_metric == "val_loss"
    assert rule.selector_direction == "min"


def test_build_early_stop_config_rejects_unknown_selector_in_spec() -> None:
    with pytest.raises(ValueError, match="Unknown early-stop selector metric"):
        build_early_stop_config(
            specs=["val_MAE:m=align_to_best:mystery"],
            threshold=0.05,
            patience=5,
            parent_ids=(),
            run_names=(),
            directions={},
        )


def test_mixed_modes_dispatch_per_rule() -> None:
    client = _FakeClient(
        [_run("a", val_loss=0.2), _run("b", val_loss=0.3)],
        history={
            ("a", "val_loss"): [_point(0.2, 1), _point(0.1, 2)],
            ("b", "val_loss"): [_point(0.3, 1)],
            ("a", "val_accuracy"): [_point(0.9, 1), _point(0.8, 2)],
            ("b", "val_accuracy"): [_point(0.5, 1)],
        },
    )
    stopper = _stopper(
        _rule(
            "val_accuracy",
            direction="max",
            mode=EarlyStopMode.align_to_best,
            selector_metric="val_loss",
            selector_direction="min",
        ),
        _rule("val_loss", direction="min", mode=EarlyStopMode.all_any_epoch),
        client=client,
    )
    assert stopper.refresh(1) is True
    # val_accuracy follows the selected run's prefix; val_loss scans every run.
    assert stopper.baselines == {"val_accuracy": 0.9, "val_loss": 0.1}
    assert stopper.selected_reference_runs == {"val_loss": "a"}


def test_two_align_rules_with_different_selectors_select_different_runs() -> None:
    client = _FakeClient(
        [_run("a", val_loss=0.2), _run("b", val_accuracy=0.95)],
        history={
            ("a", "val_loss"): [_point(0.2, 1)],
            ("b", "val_loss"): [_point(0.4, 1)],
            ("a", "val_accuracy"): [_point(0.5, 1)],
            ("b", "val_accuracy"): [_point(0.95, 1)],
            ("a", "val_MAE"): [_point(0.3, 1)],
            ("b", "val_rmse"): [_point(0.7, 1)],
        },
    )
    stopper = _stopper(
        _rule(
            "val_MAE",
            direction="min",
            mode=EarlyStopMode.align_to_best,
            selector_metric="val_loss",
            selector_direction="min",
        ),
        _rule(
            "val_rmse",
            direction="min",
            mode=EarlyStopMode.align_to_best,
            selector_metric="val_accuracy",
            selector_direction="max",
        ),
        client=client,
    )
    assert stopper.refresh(1) is True
    assert stopper.selected_reference_runs == {
        "val_loss": "a",
        "val_accuracy": "b",
    }
    assert stopper.baselines == {"val_MAE": 0.3, "val_rmse": 0.7}


def test_align_rules_sharing_a_selector_read_the_selection_once() -> None:
    client = _FakeClient(
        [_run("a", val_loss=0.2), _run("b", val_loss=0.4)],
        history={
            ("a", "val_loss"): [_point(0.2, 1)],
            ("b", "val_loss"): [_point(0.4, 1)],
            ("a", "val_MAE"): [_point(0.3, 1)],
            ("a", "val_rmse"): [_point(0.6, 1)],
        },
    )
    stopper = _stopper(
        _rule(
            "val_MAE",
            direction="min",
            mode=EarlyStopMode.align_to_best,
            selector_metric="val_loss",
            selector_direction="min",
        ),
        _rule(
            "val_rmse",
            direction="min",
            mode=EarlyStopMode.align_to_best_at_epoch,
            selector_metric="val_loss",
            selector_direction="min",
        ),
        client=client,
    )
    assert stopper.refresh(1) is True
    assert stopper.selected_reference_runs == {"val_loss": "a"}
    # Rules sharing a selector resolve it once; the current run's own
    # self-history read is not a selector read.
    selector_reads = [
        call
        for call in client.history_calls
        if call[1] == "val_loss" and call[0] != "self"
    ]
    assert selector_reads == [("a", "val_loss"), ("b", "val_loss")]


def test_divergent_selector_warning_fires_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(
        [_run("a", val_loss=0.2, val_accuracy=0.9)],
        history={
            ("a", "val_loss"): [_point(0.2, 1)],
            ("a", "val_accuracy"): [_point(0.9, 1)],
            ("a", "val_MAE"): [_point(0.3, 1)],
            ("a", "val_rmse"): [_point(0.6, 1)],
        },
    )
    stopper = _stopper(
        _rule(
            "val_MAE",
            direction="min",
            mode=EarlyStopMode.align_to_best,
            selector_metric="val_loss",
            selector_direction="min",
        ),
        _rule(
            "val_rmse",
            direction="min",
            mode=EarlyStopMode.align_to_best,
            selector_metric="val_accuracy",
            selector_direction="max",
        ),
        client=client,
    )
    with caplog.at_level(logging.WARNING):
        assert stopper.prime() is True
        assert stopper.prime() is True
    warnings = [
        record.getMessage()
        for record in caplog.records
        if "different selector metrics" in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "val_loss" in warnings[0]
    assert "val_accuracy" in warnings[0]


def test_shared_selector_does_not_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(
        [_run("a", val_loss=0.2)],
        history={
            ("a", "val_loss"): [_point(0.2, 1)],
            ("a", "val_MAE"): [_point(0.3, 1)],
            ("a", "val_rmse"): [_point(0.6, 1)],
        },
    )
    stopper = _stopper(
        _rule(
            "val_MAE",
            direction="min",
            mode=EarlyStopMode.align_to_best,
            selector_metric="val_loss",
            selector_direction="min",
        ),
        _rule(
            "val_rmse",
            direction="min",
            mode=EarlyStopMode.align_to_best_at_epoch,
            selector_metric="val_loss",
            selector_direction="min",
        ),
        client=client,
    )
    with caplog.at_level(logging.WARNING):
        assert stopper.prime() is True
    assert not [
        record.getMessage()
        for record in caplog.records
        if "different selector metrics" in record.getMessage()
    ]


def test_mixed_mode_failed_refresh_keeps_all_baselines(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.9, val_loss=0.4)],
        history={
            ("a", "val_accuracy"): [_point(0.9, 1)],
            ("a", "val_loss"): [_point(0.4, 1)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy", direction="max", mode=EarlyStopMode.all_any_epoch),
        _rule("val_loss", direction="min", mode=EarlyStopMode.all_to_epoch),
        client=client,
    )
    assert stopper.refresh(1) is True
    assert stopper.baselines == {"val_accuracy": 0.9, "val_loss": 0.4}
    client.raises = True
    assert stopper.refresh(2) is True
    # Every mode keeps its cached view and baseline while the search is down.
    assert stopper.baselines == {"val_accuracy": 0.9, "val_loss": 0.4}

    # The epoch-bounded rule still evaluates against the stale baseline.
    with caplog.at_level(logging.INFO):
        assert stopper.should_stop(
            {"val_accuracy": 0.9, "val_loss": 0.5}, 2
        ) is False
    line = next(
        record.getMessage()
        for record in caplog.records
        if "epoch 2 rule 'val_loss'" in record.getMessage()
    )
    assert "reference=0.4" in line


def test_per_rule_retroactive_patience_is_independent() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=1.0, val_loss=0.5)],
        history={
            ("a", "val_accuracy"): [_point(1.0, 1)],
            ("a", "val_loss"): [_point(0.5, 1)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy", direction="max", patience=3),
        _rule("val_loss", direction="min", patience=2),
        client=client,
    )
    assert stopper.refresh(1) is True
    assert stopper.should_stop(
        {"val_accuracy": 0.5, "val_loss": 0.5}, 1
    ) is False
    # val_loss's baseline tightens; its two failures reach patience, while
    # val_accuracy's counter stays at two and never reaches its own.
    client.history[("a", "val_loss")] = [_point(0.45, 1)]
    assert stopper.refresh(2) is True
    assert stopper.should_stop(
        {"val_accuracy": 0.5, "val_loss": 0.5}, 2
    ) is True
    assert stopper.stop_metric == "val_loss"
    assert stopper.stop_reason == "baseline_moved"


def test_stop_log_reports_the_stopped_rules_selector(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(
        [_run("a", val_loss=0.2)],
        history={
            ("a", "val_loss"): [_point(0.2, 1)],
            ("a", "val_accuracy"): [_point(0.9, 1)],
        },
    )
    stopper = _stopper(
        _rule(
            "val_accuracy",
            direction="max",
            patience=1,
            mode=EarlyStopMode.align_to_best,
            selector_metric="val_loss",
            selector_direction="min",
        ),
        client=client,
    )
    assert stopper.refresh(1) is True
    with caplog.at_level(logging.WARNING):
        assert stopper.should_stop({"val_accuracy": 0.5}, 1) is True
    messages = [
        record.getMessage()
        for record in caplog.records
        if "Early stopping at epoch" in record.getMessage()
    ]
    assert len(messages) == 1
    assert "selector 'val_loss'" in messages[0]


# --- logging hygiene --------------------------------------------------------


def test_missing_reference_warning_fires_once_until_a_success(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient([])
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2), client=client
    )

    with caplog.at_level(logging.WARNING):
        assert stopper.refresh(1) is True
        # Still nothing to compare to, but the warning is suppressed.
        assert stopper.refresh(2) is True
        # The metric turns up: the warning source resets.
        client.runs = [_run("a", val_accuracy=0.9)]
        assert stopper.refresh(3) is True
        assert stopper.baselines == {"val_accuracy": 0.9}
        # It goes missing again, so the warning returns.
        client.runs = []
        assert stopper.refresh(4) is True

    warnings = [
        record.getMessage()
        for record in caplog.records
        if "absent from all" in record.getMessage()
    ]
    assert len(warnings) == 2


def test_missing_reference_warnings_are_tracked_per_metric(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient([_run("a", val_accuracy=0.9)])
    stopper = _stopper(
        _rule("val_accuracy"),
        _rule("val_loss", direction="min"),
        client=client,
    )

    with caplog.at_level(logging.WARNING):
        assert stopper.refresh(1) is True
        assert stopper.refresh(2) is True

    absent = [
        record.getMessage()
        for record in caplog.records
        if "absent from all" in record.getMessage()
    ]
    # val_loss is missing both epochs but warns once; val_accuracy never warns.
    assert len(absent) == 1
    assert "val_loss" in absent[0]


def test_failed_search_query_warns_once_until_it_recovers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    base = 'attributes.run_id != "self"'
    client = _FakeClient(
        [_run("a", val_accuracy=0.9)],
        failing_filters={base},
    )
    stopper = _stopper(
        _rule("val_accuracy", patience=1), client=client
    )

    with caplog.at_level(logging.WARNING):
        assert stopper.refresh(1) is False
        assert stopper.refresh(2) is False
        client.failing_filters = set()
        assert stopper.refresh(3) is True
        client.failing_filters = {base}
        assert stopper.refresh(4) is True

    failures = [
        record.getMessage()
        for record in caplog.records
        if "search failed for" in record.getMessage()
    ]
    assert len(failures) == 2


def test_rule_evaluation_logs_comparison_details(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient([_run("a", val_accuracy=1.0)])
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2), client=client
    )
    assert stopper.refresh(1) is True

    with caplog.at_level(logging.INFO):
        assert stopper.should_stop({"val_accuracy": 0.5}, 1) is False
        assert stopper.should_stop({"val_accuracy": 0.95}, 2) is False

    lines = [
        record.getMessage()
        for record in caplog.records
        if "rule 'val_accuracy'" in record.getMessage()
    ]
    assert len(lines) == 2
    assert "value=0.5" in lines[0]
    assert "threshold=0.9" in lines[0]
    assert "reference=1" in lines[0]
    assert "FAIL" in lines[0]
    assert "consecutive failures 1/2" in lines[0]
    assert "value=0.95" in lines[1]
    assert "pass" in lines[1]
    assert "consecutive failures 0/2" in lines[1]


def test_rule_evaluation_threshold_value_uses_direction(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient([_run("a", val_loss=0.5)])
    stopper = _stopper(
        _rule("val_loss", threshold=0.2, patience=2, direction="min"),
        client=client,
    )
    assert stopper.refresh(1) is True

    with caplog.at_level(logging.INFO):
        assert stopper.should_stop({"val_loss": 0.7}, 1) is False

    line = next(
        record.getMessage()
        for record in caplog.records
        if "rule 'val_loss'" in record.getMessage()
    )
    # Minimised: the cutoff is baseline * (1 + threshold) = 0.6, so 0.7 fails.
    assert "threshold=0.6" in line
    assert "FAIL" in line


# --- mode-aware retroactive re-judging ------------------------------------

def test_align_to_best_improving_reference_does_not_retroactively_fail() -> None:
    """An epoch-bounded reference that improves at a later step is not a
    baseline move: earlier evaluations must keep the baseline they were
    judged against, or the trailing count collapses the whole run at once.

    Regression test for the ``trailing=10, live=1`` stop where the selected
    run never changed (``ref -> ref``) but the selected run's own best-ever
    metric was applied to every earlier epoch.
    """
    client = _FakeClient(
        [_run("ref", val_loss=0.1)],
        history={
            # The selector picks this run from its full val_loss history.
            ("ref", "val_loss"): [_point(0.1, 10)],
            # train_loss improves every epoch, so the align_to_best baseline
            # (best value at or before the current epoch) tightens each time.
            ("ref", "train_loss"): [
                _point(1.0, 1),
                _point(0.8, 2),
                _point(0.6, 3),
                _point(0.4, 4),
            ],
        },
    )
    stopper = _stopper(
        _rule(
            "train_loss",
            threshold=0.05,
            patience=3,
            direction="min",
            mode=EarlyStopMode.align_to_best,
            selector_metric="val_loss",
            selector_direction="min",
        ),
        client=client,
    )

    # Epochs 1-3 match the reference at the same step and pass comfortably.
    for epoch, value in enumerate((1.0, 0.8, 0.6), start=1):
        assert stopper.refresh(epoch) is True
        assert stopper.should_stop({"train_loss": value}, epoch) is False

    # Epoch 4 is 7.5% worse than the reference at step 4, so it is the first
    # genuine failure.  The trailing count must be 1 (only this epoch), not 4;
    # with patience 3 the run keeps going.
    assert stopper.refresh(4) is True
    assert stopper.baselines == {"train_loss": 0.4}
    assert stopper.should_stop({"train_loss": 0.43}, 4) is False
    assert stopper.stopped is False
    assert stopper.stop_reason is None


def test_align_to_best_logs_a_single_trailing_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The buggy behaviour logged ``consecutive failures 4/3`` at epoch 4."""
    client = _FakeClient(
        [_run("ref", val_loss=0.1)],
        history={
            ("ref", "val_loss"): [_point(0.1, 10)],
            ("ref", "train_loss"): [
                _point(1.0, 1),
                _point(0.8, 2),
                _point(0.6, 3),
                _point(0.4, 4),
            ],
        },
    )
    stopper = _stopper(
        _rule(
            "train_loss",
            threshold=0.05,
            patience=3,
            direction="min",
            mode=EarlyStopMode.align_to_best,
            selector_metric="val_loss",
            selector_direction="min",
        ),
        client=client,
    )
    for epoch, value in enumerate((1.0, 0.8, 0.6), start=1):
        stopper.refresh(epoch)
        stopper.should_stop({"train_loss": value}, epoch)
    stopper.refresh(4)

    with caplog.at_level(logging.INFO):
        assert stopper.should_stop({"train_loss": 0.43}, 4) is False

    line = next(
        record.getMessage()
        for record in caplog.records
        if "epoch 4 rule 'train_loss'" in record.getMessage()
    )
    assert "consecutive failures 1/3" in line


# ``(mode, expected baseline per epoch, expected stop epoch, expected reason)``.
# The references deliberately disagree across epochs so each mode samples a
# distinct baseline sequence (run r1 is the align-mode selection).
_EARLY_STOP_MODE_MATRIX = [
    (EarlyStopMode.all_any_epoch, [0.2, 0.2, 0.2, 0.2], 3, "threshold"),
    (EarlyStopMode.all_to_epoch, [0.95, 0.5, 0.5, 0.2], 4, "threshold"),
    (EarlyStopMode.all_at_epoch, [0.95, 0.5, 0.6, 0.2], None, None),
    (EarlyStopMode.align_to_best, [1.0, 0.8, 0.6, 0.4], None, None),
    (EarlyStopMode.align_to_best_at_epoch, [1.0, 0.8, 0.6, 0.4], None, None),
]


@pytest.mark.parametrize(
    "mode, expected_baselines, expected_stop_epoch, expected_reason",
    _EARLY_STOP_MODE_MATRIX,
    ids=[case[0].value for case in _EARLY_STOP_MODE_MATRIX],
)
def test_early_stop_mode_matrix(
    mode: EarlyStopMode,
    expected_baselines: list[float],
    expected_stop_epoch: int | None,
    expected_reason: str | None,
) -> None:
    """One mocked script exercised through every early-stop mode.

    Asserts the sampled baseline per epoch and the resulting stop decision,
    so the mode dispatch and the mode-aware trailing recompute are pinned for
    all five modes.
    """
    client = _FakeClient(
        [_run("r1", score=1.0, sel=0.1), _run("r2", score=0.95, sel=0.3)],
        history={
            ("r1", "score"): [
                _point(1.0, 1),
                _point(0.8, 2),
                _point(0.6, 3),
                _point(0.4, 4),
            ],
            ("r2", "score"): [
                _point(0.95, 1),
                _point(0.5, 2),
                _point(0.9, 3),
                _point(0.2, 4),
            ],
            ("r1", "sel"): [_point(0.1, 1)],
            ("r2", "sel"): [_point(0.3, 1)],
        },
    )
    rule = _rule(
        "score",
        threshold=0.05,
        patience=3,
        direction="min",
        mode=mode,
        selector_metric="sel" if "align" in mode.value else None,
        selector_direction="min" if "align" in mode.value else None,
    )
    stopper = _stopper(rule, client=client)

    seen: list[float | None] = []
    stop_epoch: int | None = None
    for epoch, value in enumerate((0.98, 0.55, 0.62, 0.45), start=1):
        assert stopper.refresh(epoch) is True
        seen.append(stopper.baselines.get("score"))
        if stopper.should_stop({"score": value}, epoch):
            stop_epoch = epoch
            break

    assert seen == expected_baselines[: len(seen)]
    assert stop_epoch == expected_stop_epoch
    if expected_stop_epoch is None:
        assert stopper.stopped is False
        assert stopper.stop_reason is None
    else:
        assert stopper.stopped is True
        assert stopper.stop_metric == "score"
        assert stopper.stop_reason == expected_reason

    if "align" in mode.value:
        assert stopper.selected_reference_runs == {"sel": "r1"}


# --- reference view: one snapshot, one sampler per mode --------------------


_VIEW_MODE_BASELINES = [
    (EarlyStopMode.all_any_epoch, 0.3),
    (EarlyStopMode.all_to_epoch, 0.3),
    (EarlyStopMode.all_at_epoch, 0.4),
    (EarlyStopMode.align_to_best, 0.3),
    (EarlyStopMode.align_to_best_at_epoch, 0.8),
]


@pytest.mark.parametrize(
    "mode, expected",
    _VIEW_MODE_BASELINES,
    ids=[case[0].value for case in _VIEW_MODE_BASELINES],
)
def test_reference_view_samples_baseline_per_mode(
    mode: EarlyStopMode, expected: float
) -> None:
    """Every mode samples its baseline from the one cached reference view."""
    client = _FakeClient(
        [_run("a", score=0.0, sel=0.0), _run("b", score=0.0, sel=0.0)],
        history={
            ("a", "score"): [_point(0.3, 1), _point(0.8, 2)],
            ("b", "score"): [_point(0.6, 1), _point(0.4, 2)],
            ("a", "sel"): [_point(0.1, 1)],
            ("b", "sel"): [_point(0.3, 1)],
        },
    )
    stopper = _stopper(
        _rule(
            "score",
            direction="min",
            mode=mode,
            selector_metric="sel" if "align" in mode.value else None,
            selector_direction="min" if "align" in mode.value else None,
        ),
        client=client,
    )

    assert stopper.refresh(2) is True
    assert stopper.baselines == {"score": expected}


def test_reference_view_caches_one_history_read_per_run_and_metric() -> None:
    """Two rules over two runs read each (run_id, metric) history exactly once."""
    client = _FakeClient(
        [
            _run("a", val_accuracy=0.9, val_loss=0.2),
            _run("b", val_accuracy=0.8, val_loss=0.3),
        ],
        history={
            ("a", "val_accuracy"): [_point(0.9, 1)],
            ("b", "val_accuracy"): [_point(0.8, 1)],
            ("a", "val_loss"): [_point(0.2, 1)],
            ("b", "val_loss"): [_point(0.3, 1)],
        },
    )
    stopper = _stopper(
        _rule("val_accuracy"),
        _rule("val_loss", direction="min", mode=EarlyStopMode.all_to_epoch),
        client=client,
    )

    assert stopper.refresh(1) is True
    calls = client.history_calls
    assert len(calls) == len(set(calls))
    assert set(calls) == {
        ("a", "val_accuracy"),
        ("b", "val_accuracy"),
        ("a", "val_loss"),
        ("b", "val_loss"),
        ("self", "val_accuracy"),
        ("self", "val_loss"),
    }
    assert stopper.baselines == {"val_accuracy": 0.9, "val_loss": 0.2}


def test_reference_view_snapshot_fallback_uses_run_metrics() -> None:
    """all_any_epoch falls back to a run's data.metrics when its history is empty."""
    client = _FakeClient(
        [_run("a", val_accuracy=0.6), _run("b", val_accuracy=0.8)],
        history={
            ("a", "val_accuracy"): [],
            ("b", "val_accuracy"): [_point(0.7, 1)],
        },
    )
    stopper = _stopper(_rule("val_accuracy"), client=client)

    assert stopper.refresh(1) is True
    # a contributes its 0.6 snapshot; b contributes its 0.7 history point.
    assert stopper.baselines == {"val_accuracy": 0.7}
    assert sorted(client.history_calls) == [
        ("a", "val_accuracy"),
        ("b", "val_accuracy"),
        ("self", "val_accuracy"),
    ]


def test_align_mode_missing_metric_warns_over_one_selected_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Align modes sample one run, so the missing-metric count stays ``1``."""
    client = _FakeClient(
        [_run("a", sel=0.1), _run("b", sel=0.3)],
        history={
            ("a", "sel"): [_point(0.1, 1)],
            ("b", "sel"): [_point(0.3, 1)],
            # The selected run has no val_mae point at or before epoch 1.
        },
    )
    stopper = _stopper(
        _rule(
            "val_mae",
            direction="min",
            mode=EarlyStopMode.align_to_best,
            selector_metric="sel",
            selector_direction="min",
        ),
        client=client,
    )

    with caplog.at_level(logging.WARNING):
        assert stopper.refresh(1) is True

    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "val_mae" in message and "over 1 reference run(s)" in message
        for message in messages
    )


def test_epoch_bounded_mode_rejudges_a_revised_past_reference_point(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A concurrent run revising a past MLflow point re-judges that epoch.

    Under frozen per-observation baselines this never happens: epoch 1 would
    keep its original 1.0 baseline and pass, so only the final epoch would
    fail and the run would not stop.
    """
    client = _FakeClient(
        [_run("ref", score=1.0)],
        history={("ref", "score"): [_point(1.0, 1), _point(0.9, 2)]},
    )
    stopper = _stopper(
        _rule(
            "score",
            threshold=0.05,
            patience=2,
            direction="min",
            mode=EarlyStopMode.all_to_epoch,
        ),
        client=client,
    )
    assert stopper.refresh(1) is True
    assert stopper.should_stop({"score": 1.0}, 1) is False
    assert stopper.refresh(2) is True
    assert stopper.should_stop({"score": 0.9}, 2) is False

    # The reference run revises its step-1 point downwards on the server.
    client.history[("ref", "score")] = [_point(0.5, 1), _point(0.9, 2)]
    assert stopper.refresh(3) is True
    with caplog.at_level(logging.INFO):
        assert stopper.should_stop({"score": 0.9}, 3) is True

    assert stopper.stop_epoch == 3
    assert stopper.stop_reason == "baseline_moved"
    line = next(
        record.getMessage()
        for record in caplog.records
        if "epoch 3 rule 'score'" in record.getMessage()
    )
    # Epochs 1 and 2 are re-judged against the revised 0.5 point.
    assert "consecutive failures 3/2" in line


def test_missing_resampled_baseline_does_not_count_as_a_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An epoch whose reference point vanished is not retroactively a failure.

    Epochs 1 and 2 failed against the 1.0 reference, but once its history is
    gone those observations lose their backing.  They must not count towards
    patience, so the run does not stop at epoch 3.
    """
    client = _FakeClient(
        [_run("ref", score=1.0)],
        history={
            ("ref", "score"): [
                _point(1.0, 1),
                _point(1.0, 2),
                _point(1.0, 3),
            ]
        },
    )
    stopper = _stopper(
        _rule(
            "score",
            threshold=0.05,
            patience=3,
            direction="min",
            mode=EarlyStopMode.all_to_epoch,
        ),
        client=client,
    )
    assert stopper.refresh(1) is True
    assert stopper.should_stop({"score": 2.0}, 1) is False
    assert stopper.refresh(2) is True
    assert stopper.should_stop({"score": 2.0}, 2) is False

    # Only the step-3 point survives; epochs 1 and 2 now have no baseline.
    client.history[("ref", "score")] = [_point(1.0, 3)]
    assert stopper.refresh(3) is True
    with caplog.at_level(logging.INFO):
        assert stopper.should_stop({"score": 2.0}, 3) is False

    assert stopper.stopped is False
    line = next(
        record.getMessage()
        for record in caplog.records
        if "epoch 3 rule 'score'" in record.getMessage()
    )
    assert "consecutive failures 1/3" in line


def test_baseline_change_is_logged_without_a_stop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A concurrent reference update traces the change even when no stop fires.

    The point of the trace is to make async reference updates visible when
    they alter early stopping, not only when they happen to end the run.
    """
    client = _FakeClient(
        [_run("ref", score=1.0)],
        history={("ref", "score"): [_point(1.0, 1)]},
    )
    stopper = _stopper(
        _rule(
            "score",
            threshold=0.05,
            patience=5,
            direction="min",
            mode=EarlyStopMode.all_to_epoch,
        ),
        client=client,
    )
    assert stopper.refresh(1) is True
    assert stopper.should_stop({"score": 1.0}, 1) is False

    # The reference run revises its step-1 point downward on the server.
    client.history[("ref", "score")] = [_point(0.5, 1)]
    with caplog.at_level(logging.INFO):
        assert stopper.refresh(2) is True
        assert stopper.should_stop({"score": 0.5}, 2) is False

    assert stopper.stopped is False
    changes = [
        record.getMessage()
        for record in caplog.records
        if "Early-stop baseline changed" in record.getMessage()
    ]
    assert len(changes) == 1
    assert "'score'" in changes[0]
    assert "1.0 -> 0.5" in changes[0]
    assert "revised observed epochs [1]" in changes[0]

    # A following refresh with the reference held constant reports nothing
    # again: each change is traced once.
    with caplog.at_level(logging.INFO):
        assert stopper.refresh(3) is True
        assert stopper.should_stop({"score": 0.5}, 3) is False
    assert len(
        [
            record.getMessage()
            for record in caplog.records
            if "Early-stop baseline changed" in record.getMessage()
        ]
    ) == 1


def test_revised_past_epoch_logs_even_when_current_baseline_is_unchanged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A revised past point traces while the current-epoch baseline holds."""
    client = _FakeClient(
        [_run("ref", score=1.0)],
        history={
            ("ref", "score"): [_point(1.0, 1), _point(1.0, 2)]
        },
    )
    stopper = _stopper(
        _rule(
            "score",
            threshold=0.05,
            patience=5,
            direction="min",
            mode=EarlyStopMode.all_at_epoch,
        ),
        client=client,
    )
    assert stopper.refresh(1) is True
    assert stopper.should_stop({"score": 1.0}, 1) is False

    # Only the step-1 point is revised; the step-2 baseline is unchanged.
    client.history[("ref", "score")] = [_point(0.5, 1), _point(1.0, 2)]
    with caplog.at_level(logging.INFO):
        assert stopper.refresh(2) is True
        assert stopper.should_stop({"score": 1.0}, 2) is False

    changes = [
        record.getMessage()
        for record in caplog.records
        if "Early-stop baseline changed" in record.getMessage()
    ]
    assert len(changes) == 1
    assert "current unchanged at 1.0" in changes[0]
    assert "revised observed epochs [1]" in changes[0]


def test_unchanged_baseline_emits_no_change_trace(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unchanged reference emits no baseline-change trace."""
    client = _FakeClient(
        [_run("ref", score=1.0)],
        history={("ref", "score"): [_point(1.0, 1), _point(1.0, 2)]},
    )
    stopper = _stopper(
        _rule(
            "score",
            threshold=0.05,
            patience=5,
            direction="min",
            mode=EarlyStopMode.all_to_epoch,
        ),
        client=client,
    )
    with caplog.at_level(logging.INFO):
        assert stopper.refresh(1) is True
        assert stopper.should_stop({"score": 1.0}, 1) is False
        assert stopper.refresh(2) is True
        assert stopper.should_stop({"score": 1.0}, 2) is False

    assert not [
        record.getMessage()
        for record in caplog.records
        if "Early-stop baseline changed" in record.getMessage()
    ]


def test_all_at_epoch_epoch_advance_emits_no_change_trace(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Advancing epochs against a static reference is not a baseline change.

    ``all_at_epoch`` samples a different step each epoch, so the sampled
    value moves, but MLflow supplied no new reference data.  The trace must
    stay silent: it reports server updates, not the advancing epoch.
    """
    client = _FakeClient(
        [_run("ref", score=0.9)],
        history={("ref", "score"): [_point(0.9, 1), _point(0.8, 2)]},
    )
    stopper = _stopper(
        _rule(
            "score",
            threshold=0.05,
            patience=5,
            direction="min",
            mode=EarlyStopMode.all_at_epoch,
        ),
        client=client,
    )
    with caplog.at_level(logging.INFO):
        assert stopper.refresh(1) is True
        assert stopper.should_stop({"score": 0.9}, 1) is False
        assert stopper.refresh(2) is True
        assert stopper.should_stop({"score": 0.8}, 2) is False

    # The sampled baseline did move (0.9 -> 0.8); that alone is not a change.
    assert stopper.baselines == {"score": 0.8}
    assert not [
        record.getMessage()
        for record in caplog.records
        if "Early-stop baseline changed" in record.getMessage()
    ]


def test_new_reference_point_emits_change_trace(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A point the server logged between refreshes traces the change."""
    client = _FakeClient(
        [_run("ref", score=1.0)],
        history={("ref", "score"): [_point(1.0, 1)]},
    )
    stopper = _stopper(
        _rule(
            "score",
            threshold=0.05,
            patience=5,
            direction="min",
            mode=EarlyStopMode.all_to_epoch,
        ),
        client=client,
    )
    assert stopper.refresh(1) is True
    assert stopper.should_stop({"score": 1.0}, 1) is False

    # The reference logs a new step; nothing already seen was revised.
    client.history[("ref", "score")] = [_point(1.0, 1), _point(0.9, 2)]
    with caplog.at_level(logging.INFO):
        assert stopper.refresh(2) is True
        assert stopper.should_stop({"score": 0.9}, 2) is False

    changes = [
        record.getMessage()
        for record in caplog.records
        if "Early-stop baseline changed" in record.getMessage()
    ]
    assert len(changes) == 1
    assert "score history changed" in changes[0]


def test_revised_reference_value_emits_change_trace(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A changed value at an already-seen step traces the change."""
    client = _FakeClient(
        [_run("ref", score=1.0)],
        history={("ref", "score"): [_point(1.0, 1), _point(1.0, 2)]},
    )
    stopper = _stopper(
        _rule(
            "score",
            threshold=0.05,
            patience=5,
            direction="min",
            mode=EarlyStopMode.all_at_epoch,
        ),
        client=client,
    )
    assert stopper.refresh(1) is True
    assert stopper.should_stop({"score": 1.0}, 1) is False

    # The step-2 value is revised on the server; no new step appears.
    client.history[("ref", "score")] = [_point(1.0, 1), _point(0.9, 2)]
    with caplog.at_level(logging.INFO):
        assert stopper.refresh(2) is True
        assert stopper.should_stop({"score": 0.9}, 2) is False

    changes = [
        record.getMessage()
        for record in caplog.records
        if "Early-stop baseline changed" in record.getMessage()
    ]
    assert len(changes) == 1
    assert "score history changed" in changes[0]


def test_selected_run_change_emits_change_trace(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A new reference run taking over the selector traces the change."""
    client = _FakeClient(
        [_run("a", sel=0.2)],
        history={
            ("a", "sel"): [_point(0.2, 1)],
            ("a", "score"): [_point(1.0, 1), _point(0.9, 2)],
        },
    )
    stopper = _stopper(
        _rule(
            "score",
            threshold=0.05,
            patience=5,
            direction="min",
            mode=EarlyStopMode.align_to_best,
            selector_metric="sel",
            selector_direction="min",
        ),
        client=client,
    )
    assert stopper.refresh(1) is True
    assert stopper.should_stop({"score": 1.0}, 1) is False
    assert stopper.selected_reference_runs == {"sel": "a"}

    # A better selector run appears and takes over the selection.
    client.runs = [_run("a", sel=0.2), _run("b", sel=0.05)]
    client.history[("b", "sel")] = [_point(0.05, 1)]
    client.history[("b", "score")] = [_point(1.0, 1), _point(0.9, 2)]
    with caplog.at_level(logging.INFO):
        assert stopper.refresh(2) is True
        assert stopper.should_stop({"score": 1.0}, 2) is False

    assert stopper.selected_reference_runs == {"sel": "b"}
    changes = [
        record.getMessage()
        for record in caplog.records
        if "Early-stop baseline changed" in record.getMessage()
    ]
    assert len(changes) == 1
    assert "selected run a -> b" in changes[0]


def test_self_history_merge_rejudges_epochs_from_a_resumed_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A run resumed past epochs it already logged still counts them.

    The process only sees ``should_stop`` calls from ``start_epoch`` on, so
    without merging the current run's own history the pre-resume epochs would
    be invisible and the trailing streak would under-count.
    """
    client = _FakeClient(
        [_run("ref", score=1.0)],
        history={
            ("ref", "score"): [
                _point(1.0, 1),
                _point(1.0, 2),
                _point(1.0, 3),
                _point(1.0, 4),
            ],
            # This run logged epochs 1-3 before the current process started.
            ("self", "score"): [
                _point(2.0, 1),
                _point(2.0, 2),
                _point(2.0, 3),
            ],
        },
    )
    stopper = _stopper(
        _rule("score", direction="min", patience=2), client=client
    )

    # No refresh/should_stop for epochs 1-3: resume skips straight to epoch 4.
    assert stopper.refresh(4) is True
    with caplog.at_level(logging.INFO):
        assert stopper.should_stop({"score": 2.0}, 4) is True

    assert stopper.stop_epoch == 4
    line = next(
        record.getMessage()
        for record in caplog.records
        if "epoch 4 rule 'score'" in record.getMessage()
    )
    # Epochs 1-3 came from the merge; epoch 4 from should_stop.
    assert "consecutive failures 4/2" in line


def test_self_merge_does_not_double_count_the_current_epoch() -> None:
    """The epoch the engine logged before refresh is not merged and appended."""
    client = _FakeClient(
        [_run("ref", score=1.0)],
        history={
            ("ref", "score"): [_point(1.0, 1)],
            # The engine logs step == epoch before calling refresh(epoch).
            ("self", "score"): [_point(2.0, 1)],
        },
    )
    stopper = _stopper(
        _rule("score", direction="min", patience=2), client=client
    )

    assert stopper.refresh(1) is True
    # Exactly one failing epoch so far; a double count would stop here.
    assert stopper.should_stop({"score": 2.0}, 1) is False
    assert stopper.stopped is False


def test_resumed_run_without_self_history_does_not_stop() -> None:
    """Control for the merge: without the logged epochs the streak is short."""
    client = _FakeClient(
        [_run("ref", score=1.0)],
        history={
            ("ref", "score"): [
                _point(1.0, 1),
                _point(1.0, 2),
                _point(1.0, 3),
                _point(1.0, 4),
            ],
            # No ("self", "score") history: nothing to merge.
        },
    )
    stopper = _stopper(
        _rule("score", direction="min", patience=2), client=client
    )

    assert stopper.refresh(4) is True
    assert stopper.should_stop({"score": 2.0}, 4) is False
    assert stopper.stopped is False


def test_current_run_is_never_a_reference_for_itself() -> None:
    """A search result containing the current run id is filtered out."""
    client = _FakeClient(
        [_run("self", score=0.1), _run("a", score=1.0)],
        history={
            ("self", "score"): [_point(0.1, 1)],
            ("a", "score"): [_point(1.0, 1)],
        },
    )
    stopper = _stopper(
        _rule("score", direction="min", patience=2), client=client
    )

    assert stopper.refresh(1) is True
    assert stopper.reference_run_ids == ("a",)
    # Only the other run contributes: the self point 0.1 would win otherwise.
    assert stopper.baselines == {"score": 1.0}


def test_self_history_read_failure_warns_once_without_retrying(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The one-time self read warns once and is not retried each epoch."""
    client = _FakeClient(
        [_run("ref", score=1.0)],
        history={("ref", "score"): [_point(1.0, 1)]},
        failing_history={("self", "score")},
    )
    stopper = _stopper(
        _rule("score", direction="min", patience=2), client=client
    )

    with caplog.at_level(logging.WARNING):
        assert stopper.refresh(1) is True
        assert stopper.refresh(2) is True
        # The read would recover, but the seed is fetched only once.
        client.failing_history = set()
        assert stopper.refresh(3) is True

    warnings = [
        record.getMessage()
        for record in caplog.records
        if "self metric history read failed" in record.getMessage()
    ]
    assert len(warnings) == 1


def test_self_history_is_read_once_across_refreshes() -> None:
    """The current run's history is seeded once, not re-fetched per epoch."""
    client = _FakeClient(
        [_run("ref", score=1.0)],
        history={
            ("ref", "score"): [
                _point(1.0, 1),
                _point(1.0, 2),
                _point(1.0, 3),
            ],
            ("self", "score"): [_point(2.0, 1)],
        },
    )
    stopper = _stopper(
        _rule("score", direction="min", patience=5), client=client
    )

    assert stopper.refresh(1) is True
    assert [
        call for call in client.history_calls if call == ("self", "score")
    ] == [("self", "score")]

    assert stopper.refresh(2) is True
    assert stopper.refresh(3) is True
    assert [
        call for call in client.history_calls if call == ("self", "score")
    ] == [("self", "score")]


def test_self_history_merge_alone_emits_no_baseline_change_trace(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Merging this run's own history is not a reference change, so no trace."""
    client = _FakeClient(
        [_run("ref", score=1.0)],
        history={
            ("ref", "score"): [_point(1.0, 1), _point(1.0, 2)],
            # The run logged epoch 1 before this process started.
            ("self", "score"): [_point(2.0, 1)],
        },
    )
    stopper = _stopper(
        _rule(
            "score",
            direction="min",
            patience=5,
            mode=EarlyStopMode.all_to_epoch,
        ),
        client=client,
    )
    # Launch prime seeds the pre-process history (epoch=None fetches all).
    assert stopper.prime() is True

    with caplog.at_level(logging.INFO):
        # Epoch 1 was seeded at prime; the reference is unchanged.
        assert stopper.refresh(2) is True
        assert stopper.should_stop({"score": 2.0}, 2) is False

    # The merge is real: epoch 1 and epoch 2 both count as failures.
    line = next(
        record.getMessage()
        for record in caplog.records
        if "epoch 2 rule 'score'" in record.getMessage()
    )
    assert "consecutive failures 2/5" in line

    assert not [
        record.getMessage()
        for record in caplog.records
        if "Early-stop baseline changed" in record.getMessage()
    ]


# --- align-mode re-judging, threshold equality and non-finite points -------


def test_align_to_best_rejudges_a_revised_past_point() -> None:
    """A revised past point in the selected run re-judges the run's history."""
    client = _FakeClient(
        [_run("ref", sel=0.1)],
        history={
            ("ref", "sel"): [_point(0.1, 1)],
            ("ref", "score"): [_point(5.0, 1)],
        },
    )
    stopper = _stopper(
        _rule(
            "score",
            threshold=0.05,
            patience=3,
            direction="min",
            mode=EarlyStopMode.align_to_best,
            selector_metric="sel",
            selector_direction="min",
        ),
        client=client,
    )

    assert stopper.refresh(1) is True
    assert stopper.should_stop({"score": 5.0}, 1) is False
    assert stopper.refresh(2) is True
    assert stopper.should_stop({"score": 5.0}, 2) is False

    # The selected run revises its step-1 point sharply downward on the
    # server; epochs 1 and 2 are now below its baseline.
    client.history[("ref", "score")] = [_point(2.0, 1)]
    assert stopper.refresh(3) is True
    assert stopper.should_stop({"score": 5.0}, 3) is True

    assert stopper.stop_epoch == 3
    assert stopper.stop_reason == "baseline_moved"


def test_align_to_best_selection_change_rejudges_earlier_epochs() -> None:
    """A newly selected run re-judges epochs judged against the old one."""
    client = _FakeClient(
        [_run("a", sel=0.2)],
        history={
            ("a", "sel"): [_point(0.2, 1)],
            ("a", "score"): [_point(1.0, 1), _point(1.0, 2)],
        },
    )
    stopper = _stopper(
        _rule(
            "score",
            threshold=0.05,
            patience=2,
            direction="min",
            mode=EarlyStopMode.align_to_best,
            selector_metric="sel",
            selector_direction="min",
        ),
        client=client,
    )

    assert stopper.refresh(1) is True
    assert stopper.should_stop({"score": 1.0}, 1) is False

    # A better selector run appears, so it takes over the selection and its
    # tighter score history re-judges epoch 1 against 0.5 instead of 1.0.
    client.runs = [_run("a", sel=0.2), _run("b", sel=0.05)]
    client.history[("b", "sel")] = [_point(0.05, 1)]
    client.history[("b", "score")] = [_point(0.5, 1), _point(0.5, 2)]
    assert stopper.refresh(2) is True
    assert stopper.should_stop({"score": 0.6}, 2) is True

    assert stopper.selected_reference_runs == {"sel": "b"}
    assert stopper.stop_epoch == 2
    assert stopper.stop_reason == "baseline_moved"


def test_threshold_equality_passes_in_both_directions() -> None:
    """The threshold comparison is strict, so a value exactly at the cutoff
    passes for a maximised and a minimised metric."""
    client = _FakeClient([_run("a", val_accuracy=1.0, val_loss=1.0)])
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, direction="max"),
        _rule("val_loss", threshold=0.1, direction="min"),
        client=client,
    )

    assert stopper.refresh(1) is True
    assert stopper.baselines == {"val_accuracy": 1.0, "val_loss": 1.0}
    # max cutoff 1.0 * (1 - 0.1) = 0.9; min cutoff 1.0 * (1 + 0.1) = 1.1.
    assert stopper.should_stop(
        {"val_accuracy": 0.9, "val_loss": 1.1}, 1
    ) is False


_NON_FINITE_MODE_EXPECTATIONS = [
    (EarlyStopMode.all_any_epoch, 1.0, 1.0),
    (EarlyStopMode.all_to_epoch, None, 1.0),
    (EarlyStopMode.all_at_epoch, None, 1.0),
    (EarlyStopMode.align_to_best, None, 1.0),
    (EarlyStopMode.align_to_best_at_epoch, None, 1.0),
]


@pytest.mark.parametrize(
    "mode, expected_epoch_1, expected_epoch_2",
    _NON_FINITE_MODE_EXPECTATIONS,
    ids=[case[0].value for case in _NON_FINITE_MODE_EXPECTATIONS],
)
def test_non_finite_reference_point_is_ignored_in_every_mode(
    mode: EarlyStopMode,
    expected_epoch_1: float | None,
    expected_epoch_2: float | None,
) -> None:
    """An infinite reference point never forms a baseline in any mode.

    The step-1 point is ``+inf`` and must be skipped, so for the epoch-bounded
    modes epoch 1 has no baseline; a finite point at a later step still backs
    epoch 2. ``all_any_epoch`` scans every step, so the finite later point is
    its baseline already at epoch 1.
    """
    align = mode in (
        EarlyStopMode.align_to_best,
        EarlyStopMode.align_to_best_at_epoch,
    )
    history = {
        ("ref", "score"): [_point(float("inf"), 1), _point(1.0, 2)],
    }
    if align:
        history[("ref", "sel")] = [_point(0.1, 1)]
    client = _FakeClient([_run("ref")], history=history)
    stopper = _stopper(
        _rule(
            "score",
            threshold=0.05,
            patience=3,
            direction="min",
            mode=mode,
            selector_metric="sel" if align else None,
            selector_direction="min" if align else None,
        ),
        client=client,
    )

    assert stopper.refresh(1) is True
    assert stopper.baselines.get("score") == expected_epoch_1
    assert stopper.refresh(2) is True
    assert stopper.baselines.get("score") == expected_epoch_2
