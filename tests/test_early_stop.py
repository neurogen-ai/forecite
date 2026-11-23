"""Unit tests for the engine-owned early-stopping callback."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from training.callbacks.early_stop import (
    EarlyStopConfig,
    EarlyStopRule,
    EarlyStopper,
    build_early_stop_config,
    extract_top_directions,
    parse_metric_spec,
)


@dataclass
class _RunData:
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class _RunInfo:
    run_id: str


@dataclass
class _Run:
    info: _RunInfo
    data: _RunData


class _FakeClient:
    def __init__(
        self,
        runs: list[_Run] | None = None,
        *,
        raises: bool = False,
        per_filter: dict[str, list[_Run]] | None = None,
        failing_filters: set[str] | None = None,
    ):
        self.runs = list(runs or [])
        self.raises = raises
        self.per_filter = per_filter
        self.failing_filters = failing_filters or set()
        self.calls: list[dict[str, object]] = []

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


def _run(run_id: str, **metrics: float) -> _Run:
    return _Run(info=_RunInfo(run_id), data=_RunData(metrics=dict(metrics)))


def _rule(
    metric: str,
    *,
    threshold: float = 0.05,
    patience: int = 2,
    direction: str = "max",
) -> EarlyStopRule:
    return EarlyStopRule(
        metric=metric,
        threshold=threshold,
        patience=patience,
        direction=direction,
    )


def _stopper(
    *rules: EarlyStopRule,
    client: _FakeClient,
    parent_ids: tuple[str, ...] = (),
    run_names: tuple[str, ...] = (),
) -> EarlyStopper:
    return EarlyStopper(
        config=EarlyStopConfig(
            rules=tuple(rules),
            parent_ids=parent_ids,
            run_names=run_names,
        ),
        client=client,
        experiment_id="exp-1",
        current_run_id="self",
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


def test_parse_metric_spec_explicit_threshold_and_patience() -> None:
    rule = parse_metric_spec(
        "val_loss:0.2:3", threshold=0.05, patience=5, directions={}
    )
    assert rule == EarlyStopRule(
        metric="val_loss",
        threshold=0.2,
        patience=3,
        direction="min",
    )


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
            "val_accuracy:abc", threshold=0.05, patience=5, directions={}
        )


def test_parse_metric_spec_bad_patience_raises() -> None:
    with pytest.raises(ValueError, match="must be >= 1"):
        parse_metric_spec(
            "val_accuracy:0.1:0", threshold=0.05, patience=5, directions={}
        )


def test_parse_metric_spec_too_many_parts_raises() -> None:
    with pytest.raises(ValueError, match="Invalid early-stop metric"):
        parse_metric_spec(
            "val_accuracy:0.1:2:extra",
            threshold=0.05,
            patience=5,
            directions={},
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
            specs=["val_accuracy", "val_accuracy:0.2"],
            threshold=0.05,
            patience=5,
            parent_ids=[],
            run_names=[],
            directions={},
        )


def test_build_early_stop_config_carries_filters() -> None:
    config = build_early_stop_config(
        specs=["val_accuracy:0.1:2"],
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
