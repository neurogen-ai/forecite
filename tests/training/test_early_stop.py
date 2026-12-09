"""Behaviour suite for engine-owned early stopping against reference runs."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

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
    """The search/history slice of ``MlflowClient`` used by the stopper."""

    def __init__(
        self,
        runs: list[_Run] | None = None,
        *,
        raises: bool = False,
        per_filter: dict[str, list[_Run]] | None = None,
        failing_filters: set[str] | None = None,
        history: dict[tuple[str, str], list[_MetricPoint]] | None = None,
        failing_history: set[tuple[str, str]] | None = None,
    ) -> None:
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
        if filter_string in self.failing_filters or self.raises:
            raise RuntimeError("mlflow down")
        if self.per_filter is not None:
            return list(self.per_filter.get(filter_string, []))
        return list(self.runs)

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
    current_params: dict[str, str] | None = None,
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
        current_params=current_params,
    )


def _warnings(caplog: pytest.LogCaptureFixture, fragment: str) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if fragment in record.getMessage()
    ]


# --- spec and mode-token grammars ------------------------------------------


@pytest.mark.parametrize(
    ("spec", "kwargs", "expected"),
    [
        pytest.param(
            "val_accuracy",
            {},
            EarlyStopRule(
                metric="val_accuracy",
                threshold=0.05,
                patience=5,
                direction="max",
            ),
            id="defaults",
        ),
        pytest.param(
            " val_accuracy : t = 0.1 , p = 2 ",
            {},
            EarlyStopRule(
                metric="val_accuracy",
                threshold=0.1,
                patience=2,
                direction="max",
            ),
            id="whitespace",
        ),
        pytest.param(
            "val_loss:t=0.2,p=3",
            {},
            EarlyStopRule(
                metric="val_loss",
                threshold=0.2,
                patience=3,
                direction="min",
            ),
            id="short-keys",
        ),
        pytest.param(
            "val_loss:threshold=0.2,patience=3",
            {},
            EarlyStopRule(
                metric="val_loss",
                threshold=0.2,
                patience=3,
                direction="min",
            ),
            id="long-aliases",
        ),
        pytest.param(
            "val_loss:p=3,t=0.2",
            {},
            EarlyStopRule(
                metric="val_loss",
                threshold=0.2,
                patience=3,
                direction="min",
            ),
            id="order-independent",
        ),
        pytest.param(
            "val_loss:t=0.2",
            {},
            EarlyStopRule(
                metric="val_loss",
                threshold=0.2,
                patience=5,
                direction="min",
            ),
            id="threshold-only",
        ),
        pytest.param(
            "val_loss:p=3",
            {},
            EarlyStopRule(
                metric="val_loss",
                threshold=0.05,
                patience=3,
                direction="min",
            ),
            id="patience-only",
        ),
        pytest.param(
            "custom_metric",
            {"directions": {"custom_metric": "min"}},
            EarlyStopRule(
                metric="custom_metric",
                threshold=0.05,
                patience=5,
                direction="min",
            ),
            id="direction-override",
        ),
        pytest.param(
            "val_MAE:p=2,t=0.03,m=align_to_best:val_loss",
            {},
            EarlyStopRule(
                metric="val_MAE",
                threshold=0.03,
                patience=2,
                direction="min",
                mode=EarlyStopMode.align_to_best,
                selector_metric="val_loss",
                selector_direction="min",
            ),
            id="mode-param",
        ),
        pytest.param(
            "val_MAE:mode=all_to_epoch",
            {},
            EarlyStopRule(
                metric="val_MAE",
                threshold=0.05,
                patience=5,
                direction="min",
                mode=EarlyStopMode.all_to_epoch,
            ),
            id="mode-alias",
        ),
        pytest.param(
            "val_MAE:m=align_to_best:val_loss",
            {},
            EarlyStopRule(
                metric="val_MAE",
                threshold=0.05,
                patience=5,
                direction="min",
                mode=EarlyStopMode.align_to_best,
                selector_metric="val_loss",
                selector_direction="min",
            ),
            id="mode-selector-keeps-its-colon",
        ),
        pytest.param(
            "val_MAE",
            {
                "default_mode": EarlyStopMode.align_to_best,
                "default_selector_metric": "val_loss",
            },
            EarlyStopRule(
                metric="val_MAE",
                threshold=0.05,
                patience=5,
                direction="min",
                mode=EarlyStopMode.align_to_best,
                selector_metric="val_loss",
                selector_direction="min",
            ),
            id="inherits-default-mode-pair",
        ),
        pytest.param(
            "val_MAE:m=all_to_epoch",
            {
                "default_mode": EarlyStopMode.align_to_best,
                "default_selector_metric": "val_loss",
            },
            EarlyStopRule(
                metric="val_MAE",
                threshold=0.05,
                patience=5,
                direction="min",
                mode=EarlyStopMode.all_to_epoch,
            ),
            id="own-mode-drops-default-selector",
        ),
    ],
)
def test_metric_spec_parses(
    spec: str, kwargs: dict[str, object], expected: EarlyStopRule
) -> None:
    options: dict[str, object] = {"directions": {}}
    options.update(kwargs)
    assert (
        parse_metric_spec(spec, threshold=0.05, patience=5, **options)
        == expected
    )


@pytest.mark.parametrize(
    ("spec", "directions", "match"),
    [
        pytest.param(
            "x", {"x": "highest"}, "expected 'min' or 'max'", id="bad-direction"
        ),
        pytest.param(
            "mystery_metric", {}, "Unknown early-stop metric", id="unknown-metric"
        ),
        pytest.param(
            "val_accuracy:t=abc", {}, "Invalid threshold", id="bad-threshold"
        ),
        pytest.param(
            "val_accuracy:t=-0.1", {}, "must be >= 0", id="negative-threshold"
        ),
        pytest.param(
            "val_accuracy:p=0", {}, "must be >= 1", id="bad-patience"
        ),
        pytest.param(
            "val_accuracy:p=abc", {}, "Invalid patience", id="non-integer-patience"
        ),
        pytest.param(
            "val_accuracy:t=0.1,threshold=0.2",
            {},
            "Duplicate threshold",
            id="duplicate-threshold",
        ),
        pytest.param(
            "val_accuracy:p=2,patience=3",
            {},
            "Duplicate patience",
            id="duplicate-patience",
        ),
        pytest.param(
            "val_MAE:m=all_to_epoch,mode=all_any_epoch",
            {},
            "Duplicate mode",
            id="duplicate-mode",
        ),
        pytest.param(
            "val_accuracy:d=2", {}, "Unknown parameter 'd'", id="unknown-parameter"
        ),
        pytest.param(
            "val_accuracy:t=", {}, "Invalid parameter", id="empty-value"
        ),
        pytest.param(
            "val_accuracy:t", {}, "Invalid parameter", id="missing-equals"
        ),
        pytest.param(
            "val_accuracy:0.1:2", {}, "Invalid parameter", id="positional-syntax"
        ),
        pytest.param(":t=0.1", {}, "requires a name", id="empty-name"),
        pytest.param(
            "val_accuracy:", {}, "Invalid early-stop metric", id="empty-parameters"
        ),
        pytest.param(
            "val_MAE:m=align_to_best",
            {},
            "requires a selector metric",
            id="align-mode-without-selector",
        ),
        pytest.param(
            "val_MAE:m=all_to_epoch:val_loss",
            {},
            "does not take a selector metric",
            id="selector-on-all-mode",
        ),
        pytest.param(
            "val_MAE:m=align_to_best:val_loss:extra",
            {},
            "at most one ':'",
            id="second-colon-in-mode",
        ),
        pytest.param(
            "val_MAE:m=align_to_best:",
            {},
            "empty selector metric",
            id="empty-selector",
        ),
    ],
)
def test_metric_spec_rejects(
    spec: str, directions: dict[str, str], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        parse_metric_spec(
            spec, threshold=0.05, patience=5, directions=directions
        )


@pytest.mark.parametrize(
    ("token", "mode", "selector"),
    [
        pytest.param("all_any_epoch", EarlyStopMode.all_any_epoch, None, id="all-any"),
        pytest.param("all_to_epoch", EarlyStopMode.all_to_epoch, None, id="all-to"),
        pytest.param("all_at_epoch", EarlyStopMode.all_at_epoch, None, id="all-at"),
        pytest.param(
            "align_to_best:val_loss",
            EarlyStopMode.align_to_best,
            "val_loss",
            id="align-to-best",
        ),
        pytest.param(
            "align_to_best_at_epoch:val_loss",
            EarlyStopMode.align_to_best_at_epoch,
            "val_loss",
            id="align-to-best-at-epoch",
        ),
    ],
)
def test_mode_token_parses(
    token: str, mode: EarlyStopMode, selector: str | None
) -> None:
    assert parse_mode_token(token) == (mode, selector)


@pytest.mark.parametrize(
    ("token", "match"),
    [
        pytest.param("bogus", "Invalid --early-stop-mode", id="unknown-mode"),
        pytest.param(
            "align_to_best:val_loss:extra", "at most one", id="second-colon"
        ),
        pytest.param(
            "align_to_best:", "empty selector", id="empty-selector"
        ),
        pytest.param(
            "align_to_best", "requires a selector metric", id="align-needs-selector"
        ),
        pytest.param(
            "align_to_best_at_epoch",
            "requires a selector metric",
            id="align-at-epoch-needs-selector",
        ),
        pytest.param(
            "all_to_epoch:val_loss",
            "does not take a selector metric",
            id="all-mode-rejects-selector",
        ),
    ],
)
def test_mode_token_rejects(token: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_mode_token(token)


# --- config assembly --------------------------------------------------------


def test_build_config_rules_filters_modes_and_scope() -> None:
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
            metric="val_accuracy", threshold=0.1, patience=2, direction="max"
        ),
    )
    assert config.reference_scope == "filtered"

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
    assert default.reference_scope == "all_runs"

    all_at_epoch = build_early_stop_config(
        specs=["val_accuracy"],
        threshold=0.05,
        patience=5,
        parent_ids=[],
        run_names=[],
        directions={},
        default_mode=EarlyStopMode.all_at_epoch,
    )
    assert all_at_epoch.default_mode is EarlyStopMode.all_at_epoch
    assert all_at_epoch.rules[0].mode is EarlyStopMode.all_at_epoch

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

    no_auto_parent = build_early_stop_config(
        specs=["val_accuracy"],
        threshold=0.05,
        patience=5,
        parent_ids=[],
        run_names=[],
        directions={},
        auto_parent=False,
    )
    assert no_auto_parent.auto_parent is False

    by_run_name = EarlyStopConfig(
        rules=(_rule("val_accuracy"),), run_names=("sweep",)
    )
    assert by_run_name.reference_scope == "filtered"


def test_build_config_applies_modes_and_selector_directions() -> None:
    per_rule = build_early_stop_config(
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
    assert per_rule.default_mode is EarlyStopMode.all_to_epoch
    align_rule, inherited_rule = per_rule.rules
    assert align_rule.mode is EarlyStopMode.align_to_best
    assert align_rule.selector_metric == "val_loss"
    assert align_rule.selector_direction == "min"
    assert inherited_rule.mode is EarlyStopMode.all_to_epoch
    assert inherited_rule.selector_metric is None

    resolved = build_early_stop_config(
        specs=["val_accuracy"],
        threshold=0.05,
        patience=5,
        parent_ids=[],
        run_names=[],
        directions={},
        default_mode=EarlyStopMode.align_to_best,
        default_selector_metric="val_loss",
    )
    assert resolved.default_selector_metric == "val_loss"
    assert resolved.default_selector_direction == "min"
    assert resolved.rules[0].mode is EarlyStopMode.align_to_best
    assert resolved.rules[0].selector_metric == "val_loss"
    assert resolved.rules[0].selector_direction == "min"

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


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        pytest.param(
            {
                "specs": ["val_accuracy"],
                "default_mode": EarlyStopMode.align_to_best,
                "default_selector_metric": "not_a_real_metric",
            },
            "Unknown early-stop selector metric",
            id="unknown-default-selector",
        ),
        pytest.param(
            {
                "specs": ["val_accuracy"],
                "default_mode": EarlyStopMode.align_to_best,
            },
            "requires a selector metric",
            id="align-mode-needs-selector",
        ),
        pytest.param(
            {
                "specs": ["val_accuracy"],
                "default_mode": EarlyStopMode.all_to_epoch,
                "default_selector_metric": "val_loss",
            },
            "does not take a selector metric",
            id="all-mode-rejects-selector",
        ),
        pytest.param({"specs": []}, "at least one", id="no-specs"),
        pytest.param(
            {"specs": ["val_accuracy", "val_accuracy:t=0.2"]},
            "Duplicate",
            id="duplicate-metrics",
        ),
        pytest.param(
            {"specs": ["val_MAE:m=align_to_best:mystery"]},
            "Unknown early-stop selector metric",
            id="unknown-selector-in-spec",
        ),
    ],
)
def test_build_config_rejects(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        build_early_stop_config(
            threshold=0.05,
            patience=5,
            parent_ids=(),
            run_names=(),
            directions={},
            **kwargs,
        )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            b"_TOP_DIRECTIONS = {'val_accuracy': 'max'}\n",
            {"val_accuracy": "max"},
            id="plain-assignment",
        ),
        pytest.param(
            b"_TOP_DIRECTIONS: dict[str, str] = {'x': 'min'}\n",
            {"x": "min"},
            id="annotated-assignment",
        ),
        pytest.param(None, {}, id="no-source"),
        pytest.param(b"", {}, id="empty-source"),
        pytest.param(b"x = 1\n", {}, id="other-assignment"),
        pytest.param(b"def (\n", {}, id="unparsable"),
    ],
)
def test_extract_top_directions(
    source: bytes | None, expected: dict[str, str]
) -> None:
    assert extract_top_directions(source) == expected


def test_log_early_stop_params_includes_mode_and_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pipeline records the per-rule mode and the reference scope."""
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


# --- reference search ------------------------------------------------------


def test_reference_filters_are_one_query_per_predicate() -> None:
    stopper = _stopper(
        _rule("val_accuracy"),
        client=_FakeClient(),
        parent_ids=("p1", "p2"),
        run_names=("r1",),
    )
    filters = stopper.reference_filters()
    assert filters == [
        'attributes.run_id != "self" AND '
        'tags.mlflow.parentRunId = "p1"',
        'attributes.run_id != "self" AND '
        'tags.mlflow.parentRunId = "p2"',
        'attributes.run_id != "self" AND '
        'attributes.run_name = "r1"',
    ]
    # MLflow's run-search grammar is AND-only, so no OR and no grouping.
    for filter_string in filters:
        assert " OR " not in filter_string
        assert "(" not in filter_string
        assert ")" not in filter_string

    unfiltered = _stopper(_rule("val_accuracy"), client=_FakeClient())
    assert unfiltered.reference_filters() == ['attributes.run_id != "self"']

    # The generated grammar is one MLflow accepts.
    search_utils = pytest.importorskip("mlflow.utils.search_utils")
    for filter_string in filters:
        search_utils.SearchUtils.parse_search_filter(filter_string)


def test_search_merges_predicates_and_dedupes_runs() -> None:
    base = 'attributes.run_id != "self"'
    merged = _FakeClient(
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
        _rule("val_accuracy"), client=merged, parent_ids=("p1", "p2")
    )
    assert stopper.refresh(1) is True
    assert stopper.reference_run_ids == ("a", "b")
    assert stopper.baselines == {"val_accuracy": 0.9}

    shared = _run("a", val_accuracy=0.8)
    dedupe_client = _FakeClient(
        per_filter={
            f'{base} AND tags.mlflow.parentRunId = "p1"': [shared],
            f'{base} AND attributes.run_name = "r1"': [shared],
        }
    )
    dedupe = _stopper(
        _rule("val_accuracy"),
        client=dedupe_client,
        parent_ids=("p1",),
        run_names=("r1",),
    )
    assert dedupe.refresh(1) is True
    assert dedupe.reference_run_ids == ("a",)


def test_search_failures_are_isolated_per_predicate() -> None:
    base = 'attributes.run_id != "self"'
    failed = f'{base} AND tags.mlflow.parentRunId = "p1"'
    succeeded = f'{base} AND tags.mlflow.parentRunId = "p2"'
    partial = _FakeClient(
        per_filter={succeeded: [_run("b", val_accuracy=0.9)]},
        failing_filters={failed},
    )
    stopper = _stopper(
        _rule("val_accuracy"), client=partial, parent_ids=("p1", "p2")
    )
    assert stopper.refresh(1) is True
    assert stopper.reference_run_ids == ("b",)
    assert stopper.baselines == {"val_accuracy": 0.9}

    total = _FakeClient(failing_filters={failed, succeeded})
    no_cache = _stopper(
        _rule("val_accuracy", patience=1), client=total, parent_ids=("p1", "p2")
    )
    assert no_cache.refresh(1) is False
    # Without a cache the stopper cannot judge and never stops the run.
    assert no_cache.should_stop({"val_accuracy": 0.0}, 1) is False
    assert no_cache.stopped is False


# --- baseline sampling per mode --------------------------------------------


@dataclass(frozen=True)
class _BaselineCase:
    mode: EarlyStopMode
    epoch: int
    expected: dict[str, float]
    runs: tuple[_Run, ...]
    history: dict[tuple[str, str], list[_MetricPoint]] = field(
        default_factory=dict
    )
    failing_history: frozenset[tuple[str, str]] = frozenset()
    metric: str = "score"
    direction: str = "min"
    selector: str | None = None
    selector_direction: str | None = None
    expected_selected: dict[str, str | None] | None = None
    next_epoch: int | None = None
    next_expected: dict[str, float] | None = None


_VIEW_RUNS = (_run("a", score=0.0, sel=0.0), _run("b", score=0.0, sel=0.0))
_VIEW_HISTORY = {
    ("a", "score"): [_point(0.3, 1), _point(0.8, 2)],
    ("b", "score"): [_point(0.6, 1), _point(0.4, 2)],
    ("a", "sel"): [_point(0.1, 1)],
    ("b", "sel"): [_point(0.3, 1)],
}


def _view_case(
    mode: EarlyStopMode, expected: float, selected: bool
) -> object:
    return pytest.param(
        _BaselineCase(
            mode=mode,
            epoch=2,
            expected={"score": expected},
            runs=_VIEW_RUNS,
            history=_VIEW_HISTORY,
            selector="sel" if selected else None,
            selector_direction="min" if selected else None,
            expected_selected={"sel": "a"} if selected else None,
        ),
        id=f"view-{mode.value}",
    )


_BASELINE_CASES = [
    _view_case(EarlyStopMode.all_any_epoch, 0.3, False),
    _view_case(EarlyStopMode.all_to_epoch, 0.3, False),
    _view_case(EarlyStopMode.all_at_epoch, 0.4, False),
    _view_case(EarlyStopMode.align_to_best, 0.3, True),
    _view_case(EarlyStopMode.align_to_best_at_epoch, 0.8, True),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_any_epoch,
            epoch=2,
            expected={"val_accuracy": 0.95},
            runs=(_run("a", val_accuracy=0.6),),
            history={
                ("a", "val_accuracy"): [
                    _point(0.7, 1),
                    _point(0.95, 2),
                    _point(0.8, 3),
                ]
            },
            metric="val_accuracy",
            direction="max",
        ),
        id="all-any-scans-future-steps",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_any_epoch,
            epoch=2,
            expected={"val_MAE": 0.2},
            runs=(_run("a", val_MAE=0.6),),
            history={
                ("a", "val_MAE"): [
                    _point(0.5, 1),
                    _point(0.2, 2),
                    _point(0.4, 3),
                ]
            },
            metric="val_MAE",
        ),
        id="all-any-min-direction",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_any_epoch,
            epoch=1,
            expected={"val_accuracy": 0.7},
            runs=(_run("a", val_accuracy=0.6), _run("b", val_accuracy=0.8)),
            history={
                ("a", "val_accuracy"): [],
                ("b", "val_accuracy"): [_point(0.7, 1)],
            },
            metric="val_accuracy",
            direction="max",
        ),
        id="all-any-snapshot-fallback",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_any_epoch,
            epoch=1,
            expected={"val_accuracy": 0.8},
            runs=(_run("a", val_accuracy=0.95), _run("b", val_accuracy=0.8)),
            history={("b", "val_accuracy"): [_point(0.8, 1)]},
            failing_history=frozenset({("a", "val_accuracy")}),
            metric="val_accuracy",
            direction="max",
        ),
        id="all-any-history-failure-skips-run",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_any_epoch,
            epoch=1,
            expected={"val_accuracy": 0.7},
            runs=(_run("a", val_accuracy=0.6),),
            history={
                ("a", "val_accuracy"): [
                    _point(float("nan"), 1),
                    _point(float("inf"), 2),
                    _point(0.7, 3),
                ]
            },
            metric="val_accuracy",
            direction="max",
        ),
        id="all-any-ignores-non-finite-points",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_to_epoch,
            epoch=2,
            expected={"val_accuracy": 0.9},
            runs=(_run("a", val_accuracy=0.6),),
            history={
                ("a", "val_accuracy"): [_point(0.4, 1), _point(0.9, 2)]
            },
            metric="val_accuracy",
            direction="max",
        ),
        id="all-to-includes-current-epoch",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_to_epoch,
            epoch=2,
            expected={"val_MAE": 0.2},
            runs=(_run("a", val_MAE=0.6),),
            history={
                ("a", "val_MAE"): [
                    _point(0.5, 1),
                    _point(0.2, 2),
                    _point(0.1, 3),
                ]
            },
            metric="val_MAE",
        ),
        id="all-to-min-direction",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_to_epoch,
            epoch=2,
            expected={"val_accuracy": 0.9},
            runs=(_run("a", val_accuracy=0.5), _run("b", val_accuracy=0.5)),
            history={
                ("a", "val_accuracy"): [_point(0.7, 1), _point(0.8, 2)],
                ("b", "val_accuracy"): [_point(0.9, 1)],
            },
            metric="val_accuracy",
            direction="max",
        ),
        id="all-to-best-across-runs",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_to_epoch,
            epoch=2,
            expected={},
            runs=(_run("a", val_accuracy=0.9),),
            history={("a", "val_accuracy"): [_point(0.8, 3)]},
            metric="val_accuracy",
            direction="max",
        ),
        id="all-to-has-no-snapshot-fallback",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_to_epoch,
            epoch=1,
            expected={"val_accuracy": 0.8},
            runs=(_run("a", val_accuracy=0.95), _run("b", val_accuracy=0.8)),
            history={("b", "val_accuracy"): [_point(0.8, 1)]},
            failing_history=frozenset({("a", "val_accuracy")}),
            metric="val_accuracy",
            direction="max",
        ),
        id="all-to-history-failure-skips-run",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_at_epoch,
            epoch=2,
            expected={"val_accuracy": 0.95},
            runs=(_run("a", val_accuracy=0.1), _run("b", val_accuracy=0.2)),
            history={
                ("a", "val_accuracy"): [
                    _point(0.7, 1),
                    _point(0.95, 2),
                    _point(0.2, 3),
                ],
                ("b", "val_accuracy"): [_point(0.8, 2)],
            },
            metric="val_accuracy",
            direction="max",
        ),
        id="all-at-best-at-step",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_at_epoch,
            epoch=2,
            expected={"val_MAE": 0.3},
            runs=(_run("a", val_MAE=0.9), _run("b", val_MAE=0.8)),
            history={
                ("a", "val_MAE"): [_point(0.4, 2), _point(0.9, 3)],
                ("b", "val_MAE"): [_point(0.3, 2)],
            },
            metric="val_MAE",
        ),
        id="all-at-min-direction",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_at_epoch,
            epoch=2,
            expected={"val_accuracy": 0.8},
            runs=(_run("a", val_accuracy=0.9), _run("b", val_accuracy=0.9)),
            history={
                ("a", "val_accuracy"): [_point(0.7, 1)],
                ("b", "val_accuracy"): [_point(0.8, 2)],
            },
            metric="val_accuracy",
            direction="max",
        ),
        id="all-at-ignores-runs-without-a-point",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_at_epoch,
            epoch=1,
            expected={"val_accuracy": 0.8},
            runs=(_run("a", val_accuracy=0.9), _run("b", val_accuracy=0.9)),
            history={("b", "val_accuracy"): [_point(0.8, 1)]},
            failing_history=frozenset({("a", "val_accuracy")}),
            metric="val_accuracy",
            direction="max",
        ),
        id="all-at-history-failure-skips-run",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.align_to_best,
            epoch=1,
            expected={"val_accuracy": 0.4},
            runs=(_run("a", val_loss=0.5), _run("b", val_loss=0.1)),
            history={
                ("a", "val_loss"): [_point(0.5, 1)],
                ("b", "val_loss"): [_point(0.1, 1)],
                ("a", "val_accuracy"): [_point(0.9, 1)],
                ("b", "val_accuracy"): [_point(0.4, 1)],
            },
            metric="val_accuracy",
            direction="max",
            selector="val_loss",
            selector_direction="min",
            expected_selected={"val_loss": "b"},
        ),
        id="align-selector-metric-need-not-be-watched",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.align_to_best,
            epoch=1,
            expected={"val_accuracy": 0.6},
            runs=(_run("b", val_loss=0.2), _run("a", val_loss=0.2)),
            history={
                ("a", "val_loss"): [_point(0.2, 1)],
                ("b", "val_loss"): [_point(0.2, 1)],
                ("a", "val_accuracy"): [_point(0.6, 1)],
                ("b", "val_accuracy"): [_point(0.9, 1)],
            },
            metric="val_accuracy",
            direction="max",
            selector="val_loss",
            selector_direction="min",
            expected_selected={"val_loss": "a"},
        ),
        id="align-tie-breaks-on-run-id",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.align_to_best,
            epoch=1,
            expected={"val_loss": 0.4},
            runs=(_run("a", val_accuracy=0.5), _run("b", val_accuracy=0.7)),
            history={
                ("a", "val_accuracy"): [_point(0.5, 1)],
                ("b", "val_accuracy"): [_point(0.7, 1)],
                ("a", "val_loss"): [_point(0.3, 1)],
                ("b", "val_loss"): [_point(0.4, 1)],
            },
            metric="val_loss",
            selector="val_accuracy",
            selector_direction="max",
            expected_selected={"val_accuracy": "b"},
        ),
        id="align-maximised-selector",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.align_to_best,
            epoch=1,
            expected={"val_accuracy": 0.8},
            runs=(_run("a", val_loss=0.1), _run("b", val_loss=0.2)),
            history={
                ("b", "val_loss"): [_point(0.2, 1)],
                ("b", "val_accuracy"): [_point(0.8, 1)],
            },
            failing_history=frozenset({("a", "val_loss")}),
            metric="val_accuracy",
            direction="max",
            selector="val_loss",
            selector_direction="min",
            expected_selected={"val_loss": "b"},
        ),
        id="align-selector-history-failure-skips-run",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.align_to_best,
            epoch=1,
            expected={},
            runs=(_run("a", val_accuracy=0.9),),
            history={("a", "val_accuracy"): [_point(0.9, 1)]},
            metric="val_accuracy",
            direction="max",
            selector="val_loss",
            selector_direction="min",
            expected_selected={"val_loss": None},
        ),
        id="align-absent-selector-selects-nothing",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.align_to_best,
            epoch=2,
            expected={"val_accuracy": 0.7},
            runs=(
                _run("a", val_loss=0.4),
                _run("b", val_loss=0.3),
                _run("c", val_loss=0.5),
            ),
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
            metric="val_accuracy",
            direction="max",
            selector="val_loss",
            selector_direction="min",
            expected_selected={"val_loss": "a"},
            next_epoch=1,
            next_expected={"val_accuracy": 0.6},
        ),
        id="align-prefix-excludes-later-steps",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.align_to_best_at_epoch,
            epoch=2,
            expected={"val_accuracy": 0.95},
            runs=(_run("a", val_loss=0.3), _run("b", val_loss=0.2)),
            history={
                ("a", "val_loss"): [_point(0.3, 1)],
                ("b", "val_loss"): [_point(0.2, 1)],
                ("a", "val_accuracy"): [_point(0.6, 2), _point(0.8, 3)],
                ("b", "val_accuracy"): [_point(0.95, 2)],
            },
            metric="val_accuracy",
            direction="max",
            selector="val_loss",
            selector_direction="min",
            expected_selected={"val_loss": "b"},
            next_epoch=3,
            next_expected={},
        ),
        id="align-at-only-selected-run-at-step",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_any_epoch,
            epoch=1,
            expected={"score": 1.0},
            runs=(_run("ref"),),
            history={("ref", "score"): [_point(float("inf"), 1), _point(1.0, 2)]},
            next_epoch=2,
            next_expected={"score": 1.0},
        ),
        id="non-finite-all-any",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_to_epoch,
            epoch=1,
            expected={},
            runs=(_run("ref"),),
            history={("ref", "score"): [_point(float("inf"), 1), _point(1.0, 2)]},
            next_epoch=2,
            next_expected={"score": 1.0},
        ),
        id="non-finite-all-to",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.all_at_epoch,
            epoch=1,
            expected={},
            runs=(_run("ref"),),
            history={("ref", "score"): [_point(float("inf"), 1), _point(1.0, 2)]},
            next_epoch=2,
            next_expected={"score": 1.0},
        ),
        id="non-finite-all-at",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.align_to_best,
            epoch=1,
            expected={},
            runs=(_run("ref"),),
            history={
                ("ref", "score"): [_point(float("inf"), 1), _point(1.0, 2)],
                ("ref", "sel"): [_point(0.1, 1)],
            },
            selector="sel",
            selector_direction="min",
            expected_selected={"sel": "ref"},
            next_epoch=2,
            next_expected={"score": 1.0},
        ),
        id="non-finite-align",
    ),
    pytest.param(
        _BaselineCase(
            mode=EarlyStopMode.align_to_best_at_epoch,
            epoch=1,
            expected={},
            runs=(_run("ref"),),
            history={
                ("ref", "score"): [_point(float("inf"), 1), _point(1.0, 2)],
                ("ref", "sel"): [_point(0.1, 1)],
            },
            selector="sel",
            selector_direction="min",
            expected_selected={"sel": "ref"},
            next_epoch=2,
            next_expected={"score": 1.0},
        ),
        id="non-finite-align-at-epoch",
    ),
]


@pytest.mark.parametrize("case", _BASELINE_CASES)
def test_baseline_by_mode(case: _BaselineCase) -> None:
    client = _FakeClient(
        list(case.runs),
        history=dict(case.history),
        failing_history=set(case.failing_history),
    )
    stopper = _stopper(
        _rule(
            case.metric,
            threshold=0.05,
            patience=3,
            direction=case.direction,
            mode=case.mode,
            selector_metric=case.selector,
            selector_direction=case.selector_direction,
        ),
        client=client,
    )
    assert stopper.refresh(case.epoch) is True
    assert stopper.baselines == case.expected
    if case.expected_selected is not None:
        assert stopper.selected_reference_runs == case.expected_selected
    if case.next_epoch is not None:
        assert stopper.refresh(case.next_epoch) is True
        assert stopper.baselines == case.next_expected


@pytest.mark.parametrize(
    ("mode", "selector", "expected_selected", "expected_baselines"),
    [
        pytest.param(
            EarlyStopMode.all_any_epoch,
            None,
            None,
            {"val_accuracy": 0.9},
            id="all-any",
        ),
        pytest.param(
            EarlyStopMode.all_to_epoch, None, None, {}, id="all-to"
        ),
        pytest.param(EarlyStopMode.all_at_epoch, None, None, {}, id="all-at"),
        pytest.param(
            EarlyStopMode.align_to_best,
            "val_loss",
            {"val_loss": "a"},
            {},
            id="align",
        ),
        pytest.param(
            EarlyStopMode.align_to_best_at_epoch,
            "val_loss",
            {"val_loss": "a"},
            {},
            id="align-at-epoch",
        ),
    ],
)
def test_prime_baselines_depend_on_mode(
    mode: EarlyStopMode,
    selector: str | None,
    expected_selected: dict | None,
    expected_baselines: dict[str, float],
) -> None:
    """Launch prime has no epoch, so only ``all_any_epoch`` forms baselines."""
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
            mode=mode,
            selector_metric=selector,
            selector_direction="min" if selector else None,
        ),
        client=client,
    )
    assert stopper.prime() is True
    assert stopper.baselines == expected_baselines
    if expected_selected is not None:
        assert stopper.selected_reference_runs == expected_selected


def test_align_to_best_without_selector_is_inert_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.9)],
        history={("a", "val_accuracy"): [_point(0.9, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy", mode=EarlyStopMode.align_to_best), client=client
    )
    with caplog.at_level(logging.WARNING):
        assert stopper.refresh(1) is True
    assert stopper.baselines == {}
    assert stopper.selected_reference_runs == {}
    assert _warnings(caplog, "no selector metric")


def test_all_at_epoch_without_reference_point_is_inert_and_counts_from_zero() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=0.9)],
        history={("a", "val_accuracy"): [_point(0.9, 1)]},
    )
    stopper = _stopper(
        _rule(
            "val_accuracy",
            threshold=0.1,
            patience=2,
            mode=EarlyStopMode.all_at_epoch,
        ),
        client=client,
    )
    assert stopper.refresh(2) is True
    assert stopper.baselines == {}
    # No baseline -> no counter change and no stop, even at patience 2.
    assert stopper.should_stop({"val_accuracy": 0.0}, 2) is False
    assert stopper.should_stop({"val_accuracy": 0.0}, 2) is False
    assert stopper.stopped is False

    # A later step with a reference point counts from zero.
    client.history[("a", "val_accuracy")] = [_point(0.9, 3)]
    assert stopper.refresh(3) is True
    assert stopper.should_stop({"val_accuracy": 0.0}, 3) is False
    assert stopper.should_stop({"val_accuracy": 0.0}, 3) is True


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param(EarlyStopMode.all_any_epoch, id="all-any"),
        pytest.param(EarlyStopMode.all_to_epoch, id="all-to"),
        pytest.param(EarlyStopMode.all_at_epoch, id="all-at"),
        pytest.param(EarlyStopMode.align_to_best, id="align"),
        pytest.param(EarlyStopMode.align_to_best_at_epoch, id="align-at-epoch"),
    ],
)
def test_failed_refresh_keeps_cached_baselines(mode: EarlyStopMode) -> None:
    align = mode in (
        EarlyStopMode.align_to_best,
        EarlyStopMode.align_to_best_at_epoch,
    )
    client = _FakeClient(
        [_run("a", score=0.9, sel=0.1)],
        history={
            ("a", "score"): [_point(0.9, 1)],
            ("a", "sel"): [_point(0.1, 1)],
        },
    )
    stopper = _stopper(
        _rule(
            "score",
            mode=mode,
            selector_metric="sel" if align else None,
            selector_direction="min" if align else None,
        ),
        client=client,
    )
    # No successful search yet: a failed refresh reports "no cache".
    client.raises = True
    assert stopper.refresh(1) is False

    client.raises = False
    assert stopper.refresh(1) is True
    assert stopper.baselines == {"score": 0.9}

    # A later failure keeps the cached view and baseline for every mode.
    client.raises = True
    assert stopper.refresh(2) is True
    assert stopper.baselines == {"score": 0.9}


def test_reference_view_reads_each_history_once() -> None:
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
        _rule("val_loss", patience=3, direction="min", mode=EarlyStopMode.all_to_epoch),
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

    # The current run is never a reference for itself, even if the search
    # filter lets it through.
    selfy = _FakeClient(
        [_run("self", score=0.1), _run("a", score=1.0)],
        history={
            ("self", "score"): [_point(0.1, 1)],
            ("a", "score"): [_point(1.0, 1)],
        },
    )
    selfy_stopper = _stopper(
        _rule("score", direction="min", patience=2), client=selfy
    )
    assert selfy_stopper.refresh(1) is True
    assert selfy_stopper.reference_run_ids == ("a",)
    # Only the other run contributes: the self point 0.1 would win otherwise.
    assert selfy_stopper.baselines == {"score": 1.0}


# --- stop decisions ---------------------------------------------------------


def test_stop_fires_after_patience_failures(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=1.0)],
        history={("a", "val_accuracy"): [_point(1.0, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2), client=client
    )
    assert stopper.refresh(1) is True
    assert stopper.baselines == {"val_accuracy": 1.0}
    assert stopper.reference_run_ids == ("a",)
    assert stopper.last_good_epoch == 1

    with caplog.at_level(logging.INFO):
        assert stopper.should_stop({"val_accuracy": 0.5}, 1) is False
        assert stopper.should_stop({"val_accuracy": 0.5}, 2) is True

    assert stopper.stopped is True
    assert stopper.stop_metric == "val_accuracy"
    assert stopper.stop_epoch == 2
    assert stopper.stop_reason == "threshold"
    lines = _warnings(caplog, "rule 'val_accuracy'")
    assert "value=0.5" in lines[0]
    assert "threshold=0.9" in lines[0]
    assert "reference=1" in lines[0]
    assert "FAIL" in lines[0]
    assert "consecutive failures 1/2" in lines[0]

    # A metric absent from an epoch neither increments nor resets its counter.
    absent = _FakeClient([_run("a", val_accuracy=1.0)])
    absent_stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2), client=absent
    )
    assert absent_stopper.refresh(1) is True
    assert absent_stopper.should_stop({"val_loss": 100.0}, 1) is False
    assert absent_stopper.should_stop({"val_accuracy": 0.5}, 2) is False
    assert absent_stopper.should_stop({"val_accuracy": 0.5}, 3) is True

    # A metric absent from every reference run has no baseline and never stops.
    missing = _FakeClient([_run("a", val_loss=0.1)])
    missing_stopper = _stopper(_rule("val_accuracy"), client=missing)
    assert missing_stopper.refresh(1) is True
    assert missing_stopper.baselines == {}
    assert missing_stopper.should_stop({"val_accuracy": 0.0}, 1) is False


def test_passing_evaluation_resets_patience(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient([_run("a", val_accuracy=1.0)])
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2), client=client
    )
    assert stopper.refresh(1) is True

    assert stopper.should_stop({"val_accuracy": 0.5}, 1) is False
    with caplog.at_level(logging.INFO):
        assert stopper.should_stop({"val_accuracy": 0.95}, 2) is False
    passing = _warnings(caplog, "epoch 2 rule 'val_accuracy'")
    assert "value=0.95" in passing[0]
    assert "pass" in passing[0]
    assert "consecutive failures 0/2" in passing[0]

    assert stopper.should_stop({"val_accuracy": 0.5}, 3) is False
    assert stopper.should_stop({"val_accuracy": 0.5}, 4) is True
    assert stopper.stop_epoch == 4

    # An epoch with no evaluation between a pass does not break the streak.
    gap = _FakeClient([_run("a", val_accuracy=1.0)])
    gap_stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2), client=gap
    )
    assert gap_stopper.refresh(1) is True
    assert gap_stopper.should_stop({"val_accuracy": 0.5}, 1) is False
    assert gap_stopper.should_stop({}, 2) is False
    assert gap_stopper.should_stop({"val_accuracy": 0.95}, 3) is False
    assert gap_stopper.should_stop({"val_accuracy": 0.5}, 4) is False
    assert gap_stopper.should_stop({"val_accuracy": 0.5}, 5) is True
    assert gap_stopper.stop_epoch == 5


def test_threshold_equality_passes_in_both_directions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient([_run("a", val_accuracy=1.0, val_loss=1.0)])
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, direction="max"),
        _rule("val_loss", threshold=0.1, patience=3, direction="min"),
        client=client,
    )
    assert stopper.refresh(1) is True
    # max cutoff 1.0 * (1 - 0.1) = 0.9; min cutoff 1.0 * (1 + 0.1) = 1.1.
    assert stopper.should_stop(
        {"val_accuracy": 0.9, "val_loss": 1.1}, 1
    ) is False

    # The evaluation line reports the direction's absolute cutoff.
    min_client = _FakeClient([_run("a", val_loss=0.5)])
    min_stopper = _stopper(
        _rule("val_loss", threshold=0.2, direction="min"), client=min_client
    )
    assert min_stopper.refresh(1) is True
    with caplog.at_level(logging.INFO):
        assert min_stopper.should_stop({"val_loss": 0.7}, 1) is False
    line = _warnings(caplog, "rule 'val_loss'")[-1]
    # Minimised: the cutoff is baseline * (1 + threshold) = 0.6, so 0.7 fails.
    assert "threshold=0.6" in line
    assert "FAIL" in line


_MODE_MATRIX = [
    (EarlyStopMode.all_any_epoch, [0.2, 0.2, 0.2, 0.2], 3, "threshold"),
    (EarlyStopMode.all_to_epoch, [0.95, 0.5, 0.5, 0.2], 4, "threshold"),
    (EarlyStopMode.all_at_epoch, [0.95, 0.5, 0.6, 0.2], None, None),
    (EarlyStopMode.align_to_best, [1.0, 0.8, 0.6, 0.4], None, None),
    (EarlyStopMode.align_to_best_at_epoch, [1.0, 0.8, 0.6, 0.4], None, None),
]


@pytest.mark.parametrize(
    ("mode", "expected_baselines", "expected_stop_epoch", "expected_reason"),
    _MODE_MATRIX,
    ids=[case[0].value for case in _MODE_MATRIX],
)
def test_mode_matrix_stop_decisions(
    mode: EarlyStopMode,
    expected_baselines: list[float],
    expected_stop_epoch: int | None,
    expected_reason: str | None,
) -> None:
    """One mocked script exercised through every mode.

    Asserts the sampled baseline per epoch and the resulting stop decision, so
    mode dispatch and the mode-aware trailing recompute are pinned for all
    five modes.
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
    align = "align" in mode.value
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

    if align:
        assert stopper.selected_reference_runs == {"sel": "r1"}


# --- baseline revisions re-judge the observed history ----------------------


def test_retroactive_stop_when_baseline_tightens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A reference that revises a past point re-judges the past evaluation.

    Under frozen per-observation baselines the trailing count would start at
    the current value only; the tightened baseline makes epochs 2 and 3 fail
    retroactively, so the run stops at once.
    """
    client = _FakeClient(
        [_run("a", val_accuracy=1.0)],
        history={("a", "val_accuracy"): [_point(1.0, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=3), client=client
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
    assert stopper.baselines == {"val_accuracy": 1.2}

    with caplog.at_level(logging.WARNING):
        assert stopper.should_stop({"val_accuracy": 0.95}, 4) is True

    assert stopper.stop_reason == "baseline_moved"
    assert stopper.stop_epoch == 4
    assert stopper.last_passing_epoch == 1
    assert any(
        "baseline_moved" in message and "previous 1.0" in message
        for message in _warnings(caplog, "Early stopping at epoch")
    )


def test_loosening_baseline_recomputes_the_counter_down() -> None:
    client = _FakeClient(
        [_run("a", val_accuracy=1.0)],
        history={("a", "val_accuracy"): [_point(1.2, 1)]},
    )
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=3), client=client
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


@pytest.mark.parametrize(
    ("mode", "selects", "log_fragment"),
    [
        pytest.param(
            EarlyStopMode.all_to_epoch,
            False,
            "consecutive failures 3/2",
            id="all-to-epoch",
        ),
        pytest.param(
            EarlyStopMode.align_to_best, True, None, id="align-to-best"
        ),
    ],
)
def test_revised_past_reference_point_rejudges_earlier_epochs(
    mode: EarlyStopMode,
    selects: bool,
    log_fragment: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A concurrent run revising a past MLflow point re-judges that epoch."""
    client = _FakeClient(
        [_run("ref", score=1.0, sel=0.1)],
        history={
            ("ref", "score"): [_point(1.0, 1), _point(0.9, 2)],
            ("ref", "sel"): [_point(0.1, 1)],
        },
    )
    stopper = _stopper(
        _rule(
            "score",
            threshold=0.05,
            patience=2,
            direction="min",
            mode=mode,
            selector_metric="sel" if selects else None,
            selector_direction="min" if selects else None,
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
    if log_fragment is not None:
        line = _warnings(caplog, "epoch 3 rule 'score'")[0]
        assert log_fragment in line


def test_missing_resampled_baseline_does_not_count_as_a_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An epoch whose reference point vanished is never retroactively a failure."""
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
    line = _warnings(caplog, "epoch 3 rule 'score'")[0]
    assert "consecutive failures 1/3" in line


def test_align_to_best_improving_reference_does_not_retroactively_fail(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An epoch-bounded reference that improves later is not a baseline move.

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

    for epoch, value in enumerate((1.0, 0.8, 0.6), start=1):
        assert stopper.refresh(epoch) is True
        assert stopper.should_stop({"train_loss": value}, epoch) is False

    # Epoch 4 is the first genuine failure; the trailing count must be 1.
    assert stopper.refresh(4) is True
    assert stopper.baselines == {"train_loss": 0.4}
    with caplog.at_level(logging.INFO):
        assert stopper.should_stop({"train_loss": 0.43}, 4) is False

    assert stopper.stopped is False
    assert stopper.stop_reason is None
    line = _warnings(caplog, "epoch 4 rule 'train_loss'")[0]
    assert "consecutive failures 1/3" in line


def test_align_to_best_selection_change_rejudges_earlier_epochs(
    caplog: pytest.LogCaptureFixture,
) -> None:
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

    # A better selector run appears, takes over the selection and re-judges
    # epoch 1 against its tighter 0.5 history.
    client.runs = [_run("a", sel=0.2), _run("b", sel=0.05)]
    client.history[("b", "sel")] = [_point(0.05, 1)]
    client.history[("b", "score")] = [_point(0.5, 1), _point(0.5, 2)]
    with caplog.at_level(logging.INFO):
        assert stopper.refresh(2) is True
        assert stopper.should_stop({"score": 0.6}, 2) is True

    assert stopper.selected_reference_runs == {"sel": "b"}
    assert stopper.stop_epoch == 2
    assert stopper.stop_reason == "baseline_moved"
    changes = _warnings(caplog, "selected reference run changed")
    assert len(changes) == 2
    assert "a" in changes[0]
    assert "b" in changes[1]
    assert "sel" in changes[1]
    stops = _warnings(caplog, "Early stopping at epoch")
    assert len(stops) == 1
    assert "selector 'sel'" in stops[0]


def test_baseline_move_on_one_metric_does_not_affect_another() -> None:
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
    assert stopper.baselines == {"val_accuracy": 1.0, "val_loss": 1.0}

    assert stopper.should_stop(
        {"val_accuracy": 0.5, "val_loss": 1.0}, 1
    ) is False

    # val_loss tightens sharply, but only val_accuracy reaches patience and
    # its own baseline did not move, so the reason stays a plain threshold.
    client.history[("a", "val_loss")] = [_point(0.5, 1)]
    assert stopper.refresh(2) is True
    assert stopper.baselines == {"val_accuracy": 1.0, "val_loss": 0.5}

    assert stopper.should_stop(
        {"val_accuracy": 0.5, "val_loss": 2.0}, 2
    ) is True
    assert stopper.stop_metric == "val_accuracy"
    assert stopper.stop_reason == "threshold"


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

    # val_loss's baseline tightens; its two failures reach patience while
    # val_accuracy's counter stays at two and never reaches its own.
    client.history[("a", "val_loss")] = [_point(0.45, 1)]
    assert stopper.refresh(2) is True
    assert stopper.should_stop(
        {"val_accuracy": 0.5, "val_loss": 0.5}, 2
    ) is True
    assert stopper.stop_metric == "val_loss"
    assert stopper.stop_reason == "baseline_moved"


# --- per-metric modes and shared selections --------------------------------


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

    # Two align rules with different selectors select different runs.
    two = _FakeClient(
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
    two_stoppers = _stopper(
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
        client=two,
    )
    assert two_stoppers.refresh(1) is True
    assert two_stoppers.selected_reference_runs == {
        "val_loss": "a",
        "val_accuracy": "b",
    }
    assert two_stoppers.baselines == {"val_MAE": 0.3, "val_rmse": 0.7}

    # Rules that share a selector read the selection once.
    shared = _FakeClient(
        [_run("a", val_loss=0.2), _run("b", val_loss=0.4)],
        history={
            ("a", "val_loss"): [_point(0.2, 1)],
            ("b", "val_loss"): [_point(0.4, 1)],
            ("a", "val_MAE"): [_point(0.3, 1)],
            ("a", "val_rmse"): [_point(0.6, 1)],
        },
    )
    shared_stopper = _stopper(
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
        client=shared,
    )
    assert shared_stopper.refresh(1) is True
    assert shared_stopper.selected_reference_runs == {"val_loss": "a"}
    selector_reads = [
        call
        for call in shared.history_calls
        if call[1] == "val_loss" and call[0] != "self"
    ]
    assert selector_reads == [("a", "val_loss"), ("b", "val_loss")]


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
        _rule(
            "val_accuracy",
            direction="max",
            patience=3,
            mode=EarlyStopMode.all_any_epoch,
        ),
        _rule(
            "val_loss",
            direction="min",
            patience=3,
            mode=EarlyStopMode.all_to_epoch,
        ),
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
    line = _warnings(caplog, "epoch 2 rule 'val_loss'")[0]
    assert "reference=0.4" in line


# --- reference-change tracing ----------------------------------------------


@dataclass(frozen=True)
class _TraceCase:
    mode: EarlyStopMode
    initial_runs: tuple[_Run, ...]
    initial_history: dict[tuple[str, str], list[_MetricPoint]]
    start_epoch: int
    start_value: float
    next_value: float
    later_history: dict[tuple[str, str], list[_MetricPoint]]
    expected_traces: int
    fragments: tuple[str, ...] = ()
    later_runs: tuple[_Run, ...] | None = None
    metric: str = "score"
    direction: str = "min"
    patience: int = 5
    selector: str | None = None
    selector_direction: str | None = None


_TRACE_CASES = [
    pytest.param(
        _TraceCase(
            mode=EarlyStopMode.all_to_epoch,
            initial_runs=(_run("ref", score=1.0),),
            initial_history={("ref", "score"): [_point(1.0, 1)]},
            start_epoch=1,
            start_value=1.0,
            next_value=0.5,
            later_history={("ref", "score"): [_point(0.5, 1)]},
            expected_traces=1,
            fragments=("1.0 -> 0.5", "revised observed epochs [1]"),
        ),
        id="revised-current-baseline",
    ),
    pytest.param(
        _TraceCase(
            mode=EarlyStopMode.all_at_epoch,
            initial_runs=(_run("ref", score=1.0),),
            initial_history={("ref", "score"): [_point(1.0, 1), _point(1.0, 2)]},
            start_epoch=1,
            start_value=1.0,
            next_value=1.0,
            later_history={("ref", "score"): [_point(0.5, 1), _point(1.0, 2)]},
            expected_traces=1,
            fragments=("current unchanged at 1.0", "revised observed epochs [1]"),
        ),
        id="revised-past-epoch-current-unchanged",
    ),
    pytest.param(
        _TraceCase(
            mode=EarlyStopMode.all_to_epoch,
            initial_runs=(_run("ref", score=1.0),),
            initial_history={("ref", "score"): [_point(1.0, 1), _point(1.0, 2)]},
            start_epoch=1,
            start_value=1.0,
            next_value=1.0,
            later_history={("ref", "score"): [_point(1.0, 1), _point(1.0, 2)]},
            expected_traces=0,
        ),
        id="unchanged-reference",
    ),
    pytest.param(
        _TraceCase(
            mode=EarlyStopMode.all_at_epoch,
            initial_runs=(_run("ref", score=0.9),),
            initial_history={("ref", "score"): [_point(0.9, 1), _point(0.8, 2)]},
            start_epoch=1,
            start_value=0.9,
            next_value=0.8,
            later_history={("ref", "score"): [_point(0.9, 1), _point(0.8, 2)]},
            expected_traces=0,
        ),
        id="epoch-advance-is-not-a-change",
    ),
    pytest.param(
        _TraceCase(
            mode=EarlyStopMode.all_to_epoch,
            initial_runs=(_run("ref", score=1.0),),
            initial_history={("ref", "score"): [_point(1.0, 1)]},
            start_epoch=1,
            start_value=1.0,
            next_value=0.9,
            later_history={
                ("ref", "score"): [_point(1.0, 1), _point(0.9, 2)]
            },
            expected_traces=1,
            fragments=("score history changed",),
        ),
        id="new-reference-point",
    ),
    pytest.param(
        _TraceCase(
            mode=EarlyStopMode.all_at_epoch,
            initial_runs=(_run("ref", score=1.0),),
            initial_history={("ref", "score"): [_point(1.0, 1), _point(1.0, 2)]},
            start_epoch=1,
            start_value=1.0,
            next_value=0.9,
            later_history={("ref", "score"): [_point(1.0, 1), _point(0.9, 2)]},
            expected_traces=1,
            fragments=("score history changed",),
        ),
        id="revised-reference-value",
    ),
    pytest.param(
        _TraceCase(
            mode=EarlyStopMode.align_to_best,
            initial_runs=(_run("a", sel=0.2),),
            initial_history={
                ("a", "sel"): [_point(0.2, 1)],
                ("a", "score"): [_point(1.0, 1), _point(0.9, 2)],
            },
            start_epoch=1,
            start_value=1.0,
            next_value=1.0,
            later_runs=(_run("a", sel=0.2), _run("b", sel=0.05)),
            later_history={
                ("b", "sel"): [_point(0.05, 1)],
                ("b", "score"): [_point(1.0, 1), _point(0.9, 2)],
            },
            expected_traces=1,
            fragments=("selected run a -> b",),
            selector="sel",
            selector_direction="min",
        ),
        id="selected-run-changed",
    ),
]


@pytest.mark.parametrize("case", _TRACE_CASES)
def test_reference_change_is_traced(
    case: _TraceCase, caplog: pytest.LogCaptureFixture
) -> None:
    """A reference-data change is traced whether or not it stops the run."""
    client = _FakeClient(
        list(case.initial_runs), history=dict(case.initial_history)
    )
    stopper = _stopper(
        _rule(
            case.metric,
            threshold=0.05,
            patience=case.patience,
            direction=case.direction,
            mode=case.mode,
            selector_metric=case.selector,
            selector_direction=case.selector_direction,
        ),
        client=client,
    )
    assert stopper.refresh(case.start_epoch) is True
    assert stopper.should_stop(
        {case.metric: case.start_value}, case.start_epoch
    ) is False

    if case.later_runs is not None:
        client.runs = list(case.later_runs)
    client.history.update(case.later_history)
    with caplog.at_level(logging.INFO):
        assert stopper.refresh(case.start_epoch + 1) is True
        assert stopper.should_stop(
            {case.metric: case.next_value}, case.start_epoch + 1
        ) is False

    changes = _warnings(caplog, "Early-stop baseline changed")
    assert len(changes) == case.expected_traces
    for fragment in case.fragments:
        assert fragment in changes[0]


# --- launch and missing-reference warnings ---------------------------------


@pytest.mark.parametrize(
    ("parent_ids", "raises", "expected"),
    [
        pytest.param((), False, 1, id="fires-once-at-prime"),
        pytest.param((), True, 1, id="fires-even-when-prime-fails"),
        pytest.param(("p1",), False, 0, id="quiet-with-a-filter"),
    ],
)
def test_all_runs_warning(
    parent_ids: tuple[str, ...],
    raises: bool,
    expected: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Comparing against every run in the experiment warns once at launch."""
    client = _FakeClient([_run("a", val_accuracy=0.9)], raises=raises)
    stopper = _stopper(
        _rule("val_accuracy"), client=client, parent_ids=parent_ids
    )
    with caplog.at_level(logging.WARNING):
        stopper.prime()
        if not raises and not parent_ids:
            stopper.prime()
    assert len(_warnings(caplog, "compare against every other run")) == expected


def test_missing_metric_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The warning fires once per source and returns after a later absence.
    client = _FakeClient([])
    stopper = _stopper(
        _rule("val_accuracy", threshold=0.1, patience=2), client=client
    )
    with caplog.at_level(logging.WARNING):
        assert stopper.refresh(1) is True
        assert stopper.refresh(2) is True
        client.runs = [_run("a", val_accuracy=0.9)]
        assert stopper.refresh(3) is True
        assert stopper.baselines == {"val_accuracy": 0.9}
        client.runs = []
        assert stopper.refresh(4) is True
    assert len(_warnings(caplog, "absent from all")) == 2

    # Missing references are tracked per metric.
    caplog.clear()
    per_metric = _FakeClient([_run("a", val_accuracy=0.9)])
    per_metric_stopper = _stopper(
        _rule("val_accuracy"),
        _rule("val_loss", patience=3, direction="min"),
        client=per_metric,
    )
    with caplog.at_level(logging.WARNING):
        assert per_metric_stopper.refresh(1) is True
        assert per_metric_stopper.refresh(2) is True
    absent = _warnings(caplog, "absent from all")
    assert len(absent) == 1
    assert "val_loss" in absent[0]

    # Align modes sample one run, so the missing-metric count stays ``1``.
    caplog.clear()
    align = _FakeClient(
        [_run("a", sel=0.1), _run("b", sel=0.3)],
        history={
            ("a", "sel"): [_point(0.1, 1)],
            ("b", "sel"): [_point(0.3, 1)],
            # The selected run has no val_mae point at or before epoch 1.
        },
    )
    align_stopper = _stopper(
        _rule(
            "val_mae",
            direction="min",
            mode=EarlyStopMode.align_to_best,
            selector_metric="sel",
            selector_direction="min",
        ),
        client=align,
    )
    with caplog.at_level(logging.WARNING):
        assert align_stopper.refresh(1) is True
    assert any(
        "val_mae" in message and "over 1 reference run(s)" in message
        for message in _warnings(caplog, "no reference point")
    )

    # An absent selector metric warns that nothing is selected.
    caplog.clear()
    absent_selector = _FakeClient(
        [_run("a", val_accuracy=0.9)],
        history={("a", "val_accuracy"): [_point(0.9, 1)]},
    )
    absent_stopper = _stopper(
        _rule(
            "val_accuracy",
            mode=EarlyStopMode.align_to_best,
            selector_metric="val_loss",
            selector_direction="min",
        ),
        client=absent_selector,
    )
    with caplog.at_level(logging.WARNING):
        assert absent_stopper.refresh(1) is True
    assert "val_loss" in _warnings(caplog, "absent from all")[0]


def test_failed_search_query_warns_once_until_it_recovers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    base = 'attributes.run_id != "self"'
    client = _FakeClient(
        [_run("a", val_accuracy=0.9)], failing_filters={base}
    )
    stopper = _stopper(_rule("val_accuracy", patience=1), client=client)
    with caplog.at_level(logging.WARNING):
        assert stopper.refresh(1) is False
        assert stopper.refresh(2) is False
        client.failing_filters = set()
        assert stopper.refresh(3) is True
        client.failing_filters = {base}
        assert stopper.refresh(4) is True
    assert len(_warnings(caplog, "search failed for")) == 2


@pytest.mark.parametrize(
    ("raises_extra_run", "expected"),
    [
        pytest.param(True, 1, id="divergent-selectors-warn-once"),
        pytest.param(False, 0, id="shared-selector-is-quiet"),
    ],
)
def test_divergent_selector_warning(
    raises_extra_run: bool, expected: int, caplog: pytest.LogCaptureFixture
) -> None:
    """Rules with different selectors select different runs and warn once."""
    second_selector = "val_accuracy" if raises_extra_run else "val_loss"
    second_direction = "max" if raises_extra_run else "min"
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
            selector_metric=second_selector,
            selector_direction=second_direction,
        ),
        client=client,
    )
    with caplog.at_level(logging.WARNING):
        assert stopper.prime() is True
        assert stopper.prime() is True
    warnings = _warnings(caplog, "different selector metrics")
    assert len(warnings) == expected
    if expected:
        assert "val_loss" in warnings[0]
        assert "val_accuracy" in warnings[0]


@pytest.mark.parametrize(
    ("mode", "selector"),
    [
        pytest.param(EarlyStopMode.all_at_epoch, None, id="all-at-epoch"),
        pytest.param(EarlyStopMode.all_to_epoch, None, id="all-to-epoch"),
        pytest.param(EarlyStopMode.align_to_best, "val_loss", id="align-to-best"),
    ],
)
def test_step_aligned_param_mismatch_warns_once(
    mode: EarlyStopMode,
    selector: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _FakeClient(
        [
            _Run(
                info=_RunInfo("a"),
                data=_RunData(
                    metrics={"val_accuracy": 0.9, "val_loss": 0.2},
                    params={"examples_per_epoch": "200", "EPOCHS": "8"},
                ),
            )
        ],
        history={
            ("a", "val_accuracy"): [_point(0.9, 1)],
            ("a", "val_loss"): [_point(0.2, 1)],
        },
    )
    stopper = _stopper(
        _rule(
            "val_accuracy",
            mode=mode,
            selector_metric=selector,
            selector_direction="min" if selector else None,
        ),
        client=client,
        current_params={"examples_per_epoch": "100", "EPOCHS": "8"},
    )
    with caplog.at_level(logging.WARNING):
        assert stopper.refresh(1) is True
        assert stopper.refresh(2) is True

    warnings = _warnings(caplog, "step-aligned comparison")
    assert len(warnings) == 1
    message = warnings[0]
    assert "a" in message
    assert "examples_per_epoch" in message
    assert "200" in message and "100" in message
    # The matching EPOCHS value is not a mismatch.
    assert "EPOCHS" not in message


# --- this run's own history ------------------------------------------------


def test_self_history_merge_rejudges_resumed_epochs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A run resumed past epochs it already logged still counts them."""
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
    assert stopper.refresh(4) is True
    with caplog.at_level(logging.INFO):
        assert stopper.should_stop({"score": 2.0}, 4) is True
    assert stopper.stop_epoch == 4
    line = _warnings(caplog, "epoch 4 rule 'score'")[0]
    # Epochs 1-3 came from the merge; epoch 4 from should_stop.
    assert "consecutive failures 4/2" in line

    # Control: without the logged epochs the streak is too short to stop.
    caplog.clear()
    control = _FakeClient(
        [_run("ref", score=1.0)],
        history={
            ("ref", "score"): [
                _point(1.0, 1),
                _point(1.0, 2),
                _point(1.0, 3),
                _point(1.0, 4),
            ],
        },
    )
    control_stopper = _stopper(
        _rule("score", direction="min", patience=2), client=control
    )
    assert control_stopper.refresh(4) is True
    assert control_stopper.should_stop({"score": 2.0}, 4) is False
    assert control_stopper.stopped is False

    # The epoch the engine logged before refresh is not merged and appended.
    doubled = _FakeClient(
        [_run("ref", score=1.0)],
        history={
            ("ref", "score"): [_point(1.0, 1)],
            # The engine logs step == epoch before calling refresh(epoch).
            ("self", "score"): [_point(2.0, 1)],
        },
    )
    doubled_stopper = _stopper(
        _rule("score", direction="min", patience=2), client=doubled
    )
    assert doubled_stopper.refresh(1) is True
    assert doubled_stopper.should_stop({"score": 2.0}, 1) is False
    assert doubled_stopper.stopped is False

    # Merging this run's own history is not a reference change, so no trace.
    caplog.clear()
    primed = _FakeClient(
        [_run("ref", score=1.0)],
        history={
            ("ref", "score"): [_point(1.0, 1), _point(1.0, 2)],
            ("self", "score"): [_point(2.0, 1)],
        },
    )
    primed_stopper = _stopper(
        _rule(
            "score",
            direction="min",
            patience=5,
            mode=EarlyStopMode.all_to_epoch,
        ),
        client=primed,
    )
    # Launch prime seeds the pre-process history (epoch=None fetches all).
    assert primed_stopper.prime() is True
    with caplog.at_level(logging.INFO):
        assert primed_stopper.refresh(2) is True
        assert primed_stopper.should_stop({"score": 2.0}, 2) is False
    line = _warnings(caplog, "epoch 2 rule 'score'")[0]
    assert "consecutive failures 2/5" in line
    assert not _warnings(caplog, "Early-stop baseline changed")


def test_self_history_seed_is_read_once_and_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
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
    assert stopper.refresh(2) is True
    assert stopper.refresh(3) is True
    # The current run's history is seeded once, not re-fetched per epoch.
    assert [
        call for call in client.history_calls if call == ("self", "score")
    ] == [("self", "score")]

    # A failed seed read warns once and is not retried each epoch.
    caplog.clear()
    failing = _FakeClient(
        [_run("ref", score=1.0)],
        history={("ref", "score"): [_point(1.0, 1)]},
        failing_history={("self", "score")},
    )
    failing_stopper = _stopper(
        _rule("score", direction="min", patience=2), client=failing
    )
    with caplog.at_level(logging.WARNING):
        assert failing_stopper.refresh(1) is True
        assert failing_stopper.refresh(2) is True
        # The read would recover, but the seed is fetched only once.
        failing.failing_history = set()
        assert failing_stopper.refresh(3) is True
    assert len(_warnings(caplog, "self metric history read failed")) == 1
