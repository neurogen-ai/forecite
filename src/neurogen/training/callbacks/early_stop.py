"""Engine-owned early stopping against reference-run metrics.

The stopper watches metrics named on the CLI.  For each metric it builds a
baseline from other MLflow runs in the same experiment, filtered by parent id
and/or run name in one OR chain; with no filters every other run counts.  A
metric fails an epoch when its reported value drifts further than its relative
threshold from the best reference value in the metric's direction.  After
``patience`` consecutive failed *evaluations* of any watched metric the engine
ends the run early.  Patience is recomputed each epoch from the observed
history: every evaluation is re-judged against the baseline the current
reference data samples for its own epoch, so a reference run that revises a
past MLflow point re-judges that past evaluation.  For ``all_any_epoch`` the
sampled baseline is the global best across every step, so a tighter one can
stop the run at once; for the epoch-bounded modes the baseline for epoch E
only ever draws on reference points at or before E, so a reference that merely
improves at a later step does not retroactively fail earlier epochs.  A
baseline that loosens recomputes to a smaller trailing count the same way, and
a previously observed epoch whose reference point has gone missing is never
counted as a failure.

Reference values are a moving target: sibling sweep runs may still be
training.  Baselines are cached at launch and refreshed once per epoch, and
every change is traced at INFO: a new or removed reference run, or new or
revised points in a watched metric's (or its selector's) history, is logged
independently of whether it stops the run, so an asynchronous reference
update that alters early stopping stays visible.  The trace keys off the raw,
unfiltered reference snapshots, so a mode that merely samples a different
value for the advancing epoch -- notably ``all_at_epoch`` -- is not reported
as a change.  A failed refresh keeps the last good reference view and all
cached baselines and never stops training by itself.  When no cache was ever
retrieved the engine treats the reference data as unavailable and ends the
run.  The run's own logged metric history is read once, at the first
successful refresh, and merged into the observed history so a resumed run
re-judges the epochs it logged before the process started; after that only
the in-memory per-epoch values are appended.

Each watched metric carries its own mode: the ``m=`` parameter of its
``--early-stop`` spec sets it per metric, and a metric whose spec omits ``m=``
inherits the global ``--early-stop-mode`` mode and its selector together.  The
mode selects which reference points form the baseline.  In ``all_any_epoch``
mode (the default) the baseline is the best value across *every* logged step
of every reference run, read from ``get_metric_history``;
a run with no metric history falls back to its latest ``data.metrics``
snapshot.  In ``all_to_epoch`` mode the baseline is the best value among
reference points *at or before* the current epoch E: points with
``step <= E`` count, points with ``step > E`` are excluded even when they are
better, and a run with no qualifying point contributes nothing (there is no
snapshot fallback, because the snapshot may reflect a step after E).  In
``all_at_epoch`` mode the baseline for epoch E is the best value among the
reference runs *at the same step E*.

The two ``align_to_best`` modes narrow the comparison to a single reference
run chosen by a selector metric.  The selector arrives as ``mode:<metric>``
on ``--early-stop-mode`` or as ``m=mode:<metric>`` in a spec; the selected run
is the one whose best value of that metric over any epoch is best in the
metric's direction.  ``align_to_best`` then samples that run's points at or
before E (``step <= E``), and ``align_to_best_at_epoch`` samples only its
points at E.  Selection is history-only with no snapshot fallback and a
deterministic run-id tie-break, and it is re-evaluated every epoch, so the
selected run can move as sibling runs keep training.  Rules that share a
selector share the selection; rules with different selectors select different
runs and warn once at launch.

In every epoch-bounded mode (``all_to_epoch``, ``all_at_epoch``,
``align_to_best``, ``align_to_best_at_epoch``) a reference run with no
qualifying point contributes nothing to that epoch, and when no reference has
a qualifying point the rule is inert for the epoch (no counter change, no
stop): a successful search never ends a run merely because no reference
reached E.  A failed history read skips that run for that metric only.  These
modes warn when a reference run's comparability params
(``examples_per_epoch``, ``EPOCHS``, ``_EPOCHS``, ``epochs``) differ from the
current run's, because epoch-aligned comparison assumes matching values.

When the config carries neither parent ids nor run names the stopper compares
against every other run in the experiment and warns once at launch: that scope
is a fallback, not a recommendation.

Thresholds are relative for every metric: a maximised metric fails when
``value < best * (1 - threshold)``, a minimised metric when
``value > best * (1 + threshold)``.  Tiny-valued metrics need a larger
threshold to be meaningful.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from enum import StrEnum
from logging import getLogger
from typing import Callable, Protocol

from neurogen.training.tracking.best_metrics import resolve_direction
from neurogen.utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)

DEFAULT_THRESHOLD = 0.05
DEFAULT_PATIENCE = 5
DEFAULT_MAX_REFERENCE_RUNS = 200

# Params that make epoch E the same training point across runs; a mismatch
# makes step-aligned comparison meaningless.
_COMPARABILITY_PARAM_KEYS = ("examples_per_epoch", "EPOCHS", "_EPOCHS", "epochs")

# ``--early-stop`` spec grammar:
# ``name[:t=THRESHOLD[,p=PATIENCE][,m=MODE[:SELECTOR]]]``.
_SPEC_FORM = "name[:t=THRESHOLD[,p=PATIENCE][,m=MODE[:SELECTOR]]]"
_THRESHOLD_KEYS = frozenset({"t", "threshold"})
_PATIENCE_KEYS = frozenset({"p", "patience"})
_MODE_KEYS = frozenset({"m", "mode"})


class EarlyStopMode(StrEnum):
    """How reference baselines are sampled each epoch.

    ``all_any_epoch`` scans every logged step of every reference run;
    ``all_to_epoch`` scans steps at or before the current epoch;
    ``all_at_epoch`` scans only the current epoch's step.  ``align_to_best``
    selects one reference run by a selector metric and scans its steps at or
    before the current epoch; ``align_to_best_at_epoch`` scans only that
    run's steps at the current epoch.
    """

    all_any_epoch = "all_any_epoch"
    all_to_epoch = "all_to_epoch"
    all_at_epoch = "all_at_epoch"
    align_to_best = "align_to_best"
    align_to_best_at_epoch = "align_to_best_at_epoch"


# The two modes that narrow the baseline to the single reference run chosen
# by the selector metric, and every mode whose baseline cannot be reused for a
# later epoch.
_ALIGN_MODES = frozenset(
    {EarlyStopMode.align_to_best, EarlyStopMode.align_to_best_at_epoch}
)
_EPOCH_BOUNDED_MODES = frozenset(
    {
        EarlyStopMode.all_to_epoch,
        EarlyStopMode.all_at_epoch,
        EarlyStopMode.align_to_best,
        EarlyStopMode.align_to_best_at_epoch,
    }
)


def parse_mode_token(token: str) -> tuple[EarlyStopMode, str | None]:
    """Parse ``mode[:selector]`` from ``--early-stop-mode``.

    Only the first colon splits the token, so a selector metric stays a plain
    name.  The two ``align_to_best`` modes require a selector; the three
    ``all_*`` modes reject one.
    """
    mode_name, separator, selector = token.partition(":")
    mode_name = mode_name.strip()
    selector = selector.strip()
    if not mode_name:
        raise ValueError(
            f"Invalid --early-stop-mode {token!r}: expected mode[:selector]"
        )
    try:
        mode = EarlyStopMode(mode_name)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --early-stop-mode {token!r}; expected one of "
            f"{[m.value for m in EarlyStopMode]}"
        ) from exc
    if separator and not selector:
        raise ValueError(
            f"Invalid --early-stop-mode {token!r}: empty selector metric"
        )
    if ":" in selector:
        raise ValueError(
            f"Invalid --early-stop-mode {token!r}: expected at most one ':'"
        )
    if mode in _ALIGN_MODES and not selector:
        raise ValueError(
            f"--early-stop-mode {mode.value!r} requires a selector metric: "
            f"{mode.value}:<metric>"
        )
    if selector and mode not in _ALIGN_MODES:
        raise ValueError(
            f"--early-stop-mode {mode.value!r} does not take a selector metric"
        )
    return mode, (selector or None)


@dataclass(frozen=True, kw_only=True)
class EarlyStopRule:
    """One watched metric and its stopping policy.

    ``mode`` and its selector are the metric's effective values, resolved when
    the config was built: a spec's own ``m=`` wins, otherwise the config's
    ``default_mode`` and ``default_selector_*`` apply.
    """

    metric: str
    threshold: float
    patience: int
    direction: str  # "min" or "max"
    mode: EarlyStopMode = EarlyStopMode.all_any_epoch
    selector_metric: str | None = None
    selector_direction: str | None = None


@dataclass(frozen=True, kw_only=True)
class EarlyStopConfig:
    """Declarative early-stop configuration carried on ``TrainJob``."""

    rules: tuple[EarlyStopRule, ...] = ()
    parent_ids: tuple[str, ...] = ()
    run_names: tuple[str, ...] = ()
    max_reference_runs: int = DEFAULT_MAX_REFERENCE_RUNS
    default_mode: EarlyStopMode = EarlyStopMode.all_any_epoch
    default_selector_metric: str | None = None
    default_selector_direction: str | None = None
    auto_parent: bool = True

    @property
    def enabled(self) -> bool:
        return bool(self.rules)

    @property
    def reference_scope(self) -> str:
        """``filtered`` when a reference predicate exists, else ``all_runs``."""
        return "filtered" if self.parent_ids or self.run_names else "all_runs"


class _SearchClient(Protocol):
    """The slice of ``MlflowClient`` the stopper needs."""

    def search_runs(
        self,
        *,
        experiment_ids: list[str],
        filter_string: str = "",
        max_results: int = DEFAULT_MAX_REFERENCE_RUNS,
    ) -> list: ...

    def get_metric_history(self, run_id: str, key: str) -> list: ...


def _quote(value: str) -> str:
    """Escape a string literal for an MLflow filter expression."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _finite_float(value: object) -> float | None:
    """Coerce ``value`` to a finite float, or ``None`` when it is not one."""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


@dataclass(frozen=True, kw_only=True)
class _SelectedRun:
    """The reference run a selector metric picks, with its best point."""

    run_id: str
    value: float
    step: int


def _best_point(history: list, direction: str) -> tuple[float, int] | None:
    """Best finite value in ``history`` and the earliest step attaining it."""
    best_value: float | None = None
    best_step: int | None = None
    for point in history:
        value = _finite_float(point.value)
        if value is None:
            continue
        better = (
            best_value is None
            or (value > best_value if direction == "max" else value < best_value)
            or (value == best_value and point.step < best_step)
        )
        if better:
            best_value = value
            best_step = point.step
    if best_value is None or best_step is None:
        return None
    return best_value, best_step


def _finite_point(point: object) -> float | None:
    """Value of a history point when finite, else ``None``."""
    return _finite_float(getattr(point, "value", None))


def _value_key(value: object) -> str:
    """A comparison-stable key for a history point's raw value.

    ``repr(float(...))`` makes equal NaN/inf values compare equal and keeps
    the key hashable and sortable; a non-numeric value falls back to its own
    ``repr``.
    """
    try:
        return repr(float(value))
    except (TypeError, ValueError):
        return repr(value)


def _point_at_epoch(point: object, epoch: int) -> float | None:
    """Value of a history point at exactly ``epoch``, or ``None``.

    Mirrors the ``all_at_epoch`` sampler: a non-finite (NaN) value carries no
    comparison, but an infinite one is kept.
    """
    if getattr(point, "step", None) != epoch:
        return None
    value = float(getattr(point, "value"))
    return value if value == value else None


def _point_to_epoch(point: object, epoch: int) -> float | None:
    """Finite value of a history point at or before ``epoch``, or ``None``."""
    if getattr(point, "step", None) > epoch:
        return None
    return _finite_float(getattr(point, "value", None))


def _best_value(
    runs: list,
    *,
    history_for: Callable[[str, str], list | None],
    metric: str,
    direction: str,
    include_point: Callable[[object], float | None],
    allow_snapshot: bool,
) -> float | None:
    """Best finite ``metric`` value across ``runs``; ``None`` when none qualify.

    ``include_point(point)`` returns the value a history point contributes, or
    ``None`` to skip it.  ``history_for(run_id, metric)`` returns a cached
    history list or ``None`` when the read failed.  When a run has no
    qualifying point and ``allow_snapshot`` is set, its latest
    ``data.metrics`` value is used instead.  Pure: no logging or warnings.
    """
    values: list[float] = []
    for run in runs:
        history = history_for(run.info.run_id, metric)
        if history is None:
            continue
        points = [
            value
            for point in history
            if (value := include_point(point)) is not None
        ]
        if not points and allow_snapshot:
            snapshot = _finite_float(
                getattr(run.data, "metrics", {}).get(metric)
            )
            if snapshot is not None:
                points = [snapshot]
        values.extend(points)
    if not values:
        return None
    return max(values) if direction == "max" else min(values)


class _ReferenceView:
    """One refresh's snapshot of reference runs, histories and selections.

    The stopper builds a view from a successful run search and samples every
    rule's baseline from it, so all modes read the same cached
    ``get_metric_history`` results instead of refetching per rule.  The lookup
    methods are pure: they never log and never touch warning bookkeeping.
    """

    def __init__(
        self,
        *,
        runs: list,
        client: _SearchClient,
        current_run_id: str,
        metrics: tuple[str, ...],
    ) -> None:
        # The current run is never a reference for itself, even if a caller's
        # search filter let it through.
        self._client = client
        self.runs = [
            run for run in runs if run.info.run_id != current_run_id
        ]
        self._histories: dict[tuple[str, str], list | None] = {}
        self._failures: dict[tuple[str, str], Exception] = {}
        self._selections: dict[str, _SelectedRun | None] = {}
        for run in self.runs:
            for metric in metrics:
                self._fetch(run.info.run_id, metric)

    def _fetch(self, run_id: str, metric: str) -> None:
        key = (run_id, metric)
        if key in self._histories:
            return
        try:
            self._histories[key] = list(
                self._client.get_metric_history(run_id, metric)
            )
        except Exception as exc:  # noqa: BLE001 - a read must never kill a run
            self._histories[key] = None
            self._failures[key] = exc

    def history(self, run_id: str, metric: str) -> list | None:
        """Cached history for ``(run_id, metric)``; ``None`` on a failed read."""
        return self._histories.get((run_id, metric))

    @property
    def run_ids(self) -> frozenset[str]:
        """The reference run ids in this snapshot."""
        return frozenset(run.info.run_id for run in self.runs)

    def raw_metric_fingerprint(self, metric: str) -> dict[str, object]:
        """Unfiltered ``{run_id: points | None}`` for ``metric``.

        Captures every logged point's ``(step, value)`` before any mode or
        selector filtering, plus ``None`` for a run whose history read
        failed, so two snapshots can be compared to tell whether MLflow
        supplied new or revised reference data.  Values are keyed by
        ``repr(float(...))`` so equal NaN/inf points compare equal, and each
        run's points are sorted so a reordered history is not a change.
        """
        result: dict[str, object] = {}
        for run in self.runs:
            run_id = run.info.run_id
            history = self.history(run_id, metric)
            if history is None:
                result[run_id] = None
                continue
            result[run_id] = tuple(
                sorted(
                    (point.step, _value_key(point.value))
                    for point in history
                )
            )
        return result

    @property
    def failures(self) -> dict[tuple[str, str], Exception]:
        """Failed ``get_metric_history`` reads, keyed by ``(run_id, metric)``."""
        return dict(self._failures)

    def selected(self, rule: EarlyStopRule) -> _SelectedRun | None:
        """The run ``rule``'s selector picks, cached across rules.

        Ties break on run id ascending so the choice is deterministic, and a
        run whose selector history read fails is skipped with no snapshot
        fallback.
        """
        selector = rule.selector_metric
        if selector is None or rule.selector_direction is None:
            return None
        if selector not in self._selections:
            self._selections[selector] = self._select(
                selector, rule.selector_direction
            )
        return self._selections[selector]

    def _select(self, metric: str, direction: str) -> _SelectedRun | None:
        selected: _SelectedRun | None = None
        for run in sorted(
            self.runs, key=lambda candidate: candidate.info.run_id
        ):
            point = _best_point(
                self.history(run.info.run_id, metric) or [], direction
            )
            if point is None:
                continue
            value, step = point
            if selected is None or (
                value > selected.value
                if direction == "max"
                else value < selected.value
            ):
                selected = _SelectedRun(
                    run_id=run.info.run_id, value=value, step=step
                )
        return selected

    def baseline(
        self, rule: EarlyStopRule, epoch: int | None
    ) -> float | None:
        """Best reference value for ``rule`` at ``epoch``, by mode.

        ``all_any_epoch`` scans every logged step with a snapshot fallback;
        the epoch-bounded modes filter by ``step <= epoch`` or ``step ==
        epoch`` and never fall back.  The ``align_to_best`` modes narrow to
        the run ``rule``'s selector picks first.
        """
        if rule.mode is EarlyStopMode.all_any_epoch:
            return _best_value(
                self.runs,
                history_for=self.history,
                metric=rule.metric,
                direction=rule.direction,
                include_point=_finite_point,
                allow_snapshot=True,
            )
        if epoch is None:
            return None
        if rule.mode is EarlyStopMode.all_at_epoch:
            return _best_value(
                self.runs,
                history_for=self.history,
                metric=rule.metric,
                direction=rule.direction,
                include_point=lambda point: _point_at_epoch(point, epoch),
                allow_snapshot=False,
            )
        if rule.mode is EarlyStopMode.all_to_epoch:
            return _best_value(
                self.runs,
                history_for=self.history,
                metric=rule.metric,
                direction=rule.direction,
                include_point=lambda point: _point_to_epoch(point, epoch),
                allow_snapshot=False,
            )
        selected = self.selected(rule)
        if selected is None:
            return None
        selected_runs = [
            run for run in self.runs if run.info.run_id == selected.run_id
        ]
        include_point = (
            (lambda point: _point_at_epoch(point, epoch))
            if rule.mode is EarlyStopMode.align_to_best_at_epoch
            else (lambda point: _point_to_epoch(point, epoch))
        )
        return _best_value(
            selected_runs,
            history_for=self.history,
            metric=rule.metric,
            direction=rule.direction,
            include_point=include_point,
            allow_snapshot=False,
        )


class EarlyStopper:
    """Per-epoch reference-metric watcher owned by the training engine."""

    def __init__(
        self,
        *,
        config: EarlyStopConfig,
        client: _SearchClient,
        experiment_id: str,
        current_run_id: str,
        current_params: dict[str, str] | None = None,
    ) -> None:
        self.config = config
        self._client = client
        self._experiment_id = experiment_id
        self._current_run_id = current_run_id
        # The current run's params, used only for the epoch-aligned
        # comparability warning against reference runs.
        self._current_params = dict(current_params or {})
        # Effective mode per watched metric, resolved when the config was built.
        self._modes: dict[str, EarlyStopMode] = {
            rule.metric: rule.mode for rule in config.rules
        }
        self._warned_param_mismatches: set[tuple[str, str]] = set()
        self._warned_all_runs = False
        self._warned_divergent_selectors = False
        # Missing-reference warnings fire once per source and then fall quiet;
        # the source is discarded as soon as it yields a comparison again, so a
        # later absence after a success warns afresh.  Keys are ``metric:<name>``,
        # ``selector:<name>``, ``search:<filter>`` and ``self:<metric>``.
        self._warned_no_reference: set[str] = set()
        self._baselines: dict[str, float] = {}
        self._prior_baselines: dict[str, float] = {}
        self._has_snapshot = False
        # The current run's own logged history is seeded once, at the first
        # successful refresh, so a resumed run re-judges pre-process epochs.
        # After that the authoritative store is the in-memory appends from
        # should_stop; the history is never re-fetched per epoch.
        self._self_history_merged = False
        # The current refresh's reference snapshot; replaced only on a
        # successful search.  Every mode samples its baseline from it.
        self._view: _ReferenceView | None = None
        # The previous successful snapshot, kept so a refresh can tell whether
        # MLflow supplied new or revised reference data (see
        # ``_reference_changed``).  A failed refresh leaves both unchanged.
        self._prior_view: _ReferenceView | None = None
        # Every metric the view must cache a history for: each watched metric
        # plus each align rule's selector metric.
        self._reference_metrics: tuple[str, ...] = tuple(
            dict.fromkeys(
                [rule.metric for rule in config.rules]
                + [
                    rule.selector_metric
                    for rule in config.rules
                    if rule.mode in _ALIGN_MODES
                    and rule.selector_metric is not None
                ]
            )
        )
        self._reference_run_ids: tuple[str, ...] = ()
        # Selected reference run per selector metric, so rules that share a
        # selector read the same selection.
        self._selected_reference_runs: dict[str, str | None] = {}
        self._prior_selected_reference_runs: dict[str, str | None] = {}
        # Epochs whose stored baseline was revised by the most recent refresh,
        # per watched metric.  A non-empty entry drives the ``baseline_moved``
        # stop reason; the revision itself is traced whether or not it stops
        # the run.
        self._revised_epochs: dict[str, tuple[int, ...]] = {
            rule.metric: () for rule in config.rules
        }
        # ``(epoch, value, baseline)`` per watched metric, appended only when
        # the metric is present and a baseline exists.  The third field is the
        # baseline sampled at the moment of observation; it is retained for
        # baseline-change detection (Phase 3), not used for judging.  The
        # trailing failure count is recomputed from this history each epoch by
        # re-sampling every observed epoch from the current reference view, so
        # a reference that revises a past point re-judges that epoch while a
        # reference that merely improves at a later step does not.
        self._observed: dict[str, list[tuple[int, float, float]]] = {
            rule.metric: [] for rule in config.rules
        }
        self.stopped = False
        self.stop_metric: str | None = None
        self.stop_epoch: int | None = None
        self.stop_reason: str | None = None
        self.last_passing_epoch: int | None = None
        self.last_good_epoch: int | None = None

    @property
    def baselines(self) -> dict[str, float]:
        return dict(self._baselines)

    @property
    def reference_run_ids(self) -> tuple[str, ...]:
        return self._reference_run_ids

    @property
    def selected_reference_runs(self) -> dict[str, str | None]:
        """The selected reference run per selector metric."""
        return dict(self._selected_reference_runs)

    def reference_filters(self) -> list[str]:
        """One legal MLflow filter per reference predicate.

        MLflow's run-search grammar is AND-only: there is no ``OR`` and no
        parenthesisation.  The inclusive union of parent ids and run names is
        therefore expressed as one query per predicate and the results are
        merged by run id.
        """
        base = f"attributes.run_id != {_quote(self._current_run_id)}"
        filters = [
            f"{base} AND tags.mlflow.parentRunId = {_quote(parent_id)}"
            for parent_id in self.config.parent_ids
        ]
        filters += [
            f"{base} AND attributes.run_name = {_quote(run_name)}"
            for run_name in self.config.run_names
        ]
        if not filters:
            filters = [base]
        return filters

    def prime(self) -> bool:
        """Best-effort baseline warm-up at launch; never fatal by itself."""
        if self.config.reference_scope == "all_runs" and not self._warned_all_runs:
            self._warned_all_runs = True
            logger.warning(
                "Early stopping has no parent id or run name filters; it "
                "will compare against every other run in the experiment. "
                "This can cause false stops."
            )
        self._warn_divergent_selectors()
        return self._refresh(epoch=None)

    def _warn_divergent_selectors(self) -> None:
        """Warn once when align rules select from different selector metrics."""
        if self._warned_divergent_selectors:
            return
        selectors = sorted(
            {
                rule.selector_metric
                for rule in self.config.rules
                if rule.mode in _ALIGN_MODES and rule.selector_metric
            }
        )
        if len(selectors) <= 1:
            return
        self._warned_divergent_selectors = True
        logger.warning(
            "Early stopping has align modes with different selector metrics "
            "(%s); they will select different reference runs.",
            ", ".join(selectors),
        )

    def refresh(self, epoch: int) -> bool:
        """Refresh baselines for ``epoch``.

        Returns ``True`` when a cache (fresh or previous) is available and
        ``False`` when the search failed and no cache was ever retrieved.
        """
        return self._refresh(epoch=epoch)

    def _warn_no_reference(
        self, key: str, message: str, *args: object
    ) -> None:
        """Warn once that ``key`` has no comparison data, then stay quiet.

        ``_clear_no_reference`` forgets the key when a later lookup succeeds,
        so the warning reappears if the data goes missing again.
        """
        if key in self._warned_no_reference:
            return
        self._warned_no_reference.add(key)
        logger.warning(message, *args)

    def _clear_no_reference(self, key: str) -> None:
        """Forget a missing-reference warning after ``key`` succeeds."""
        self._warned_no_reference.discard(key)

    def _search(self) -> list | None:
        merged: dict[str, object] = {}
        succeeded = False
        for filter_string in self.reference_filters():
            try:
                runs = self._client.search_runs(
                    experiment_ids=[self._experiment_id],
                    filter_string=filter_string,
                    max_results=self.config.max_reference_runs,
                )
            except Exception as exc:  # noqa: BLE001 - a read must never kill a run
                self._warn_no_reference(
                    f"search:{filter_string}",
                    "Early-stop reference search failed for %r: %s",
                    filter_string,
                    exc,
                )
                continue
            self._clear_no_reference(f"search:{filter_string}")
            succeeded = True
            for run in runs:
                merged.setdefault(run.info.run_id, run)
        if not succeeded:
            return None
        return list(merged.values())

    def _warn_param_mismatches(self, runs: list) -> None:
        """Warn once per (run, key) when comparability params differ.

        Step-aligned comparison assumes the reference and current runs cover
        the same examples per epoch; a mismatch means step E is not the same
        training point in both runs.
        """
        for run in runs:
            params = getattr(run.data, "params", {}) or {}
            for key in _COMPARABILITY_PARAM_KEYS:
                if key not in params or key not in self._current_params:
                    continue
                reference_value = str(params[key])
                current_value = str(self._current_params[key])
                if reference_value == current_value:
                    continue
                marker = (run.info.run_id, key)
                if marker in self._warned_param_mismatches:
                    continue
                self._warned_param_mismatches.add(marker)
                logger.warning(
                    "Early-stop reference run %r has %s=%r but this run has "
                    "%r; step-aligned comparison assumes matching values",
                    run.info.run_id,
                    key,
                    reference_value,
                    current_value,
                )

    def _track_selection(
        self, selector: str, selected: _SelectedRun | None, epoch: int | None
    ) -> None:
        """Record the run selected by ``selector`` and log a change at INFO."""
        previous = self._selected_reference_runs.get(selector)
        self._selected_reference_runs[selector] = (
            selected.run_id if selected else None
        )
        if selected is None or previous == selected.run_id:
            return
        logger.info(
            "Early-stop selected reference run changed at epoch %s: %s -> "
            "%s (selector %r best=%s at step %s)",
            epoch,
            previous,
            selected.run_id,
            selector,
            selected.value,
            selected.step,
        )

    def _resolve_selection(
        self, rule: EarlyStopRule, epoch: int | None
    ) -> _SelectedRun | None:
        """Record and log ``rule``'s selected reference run for this refresh."""
        selector = rule.selector_metric
        if selector is None or rule.selector_direction is None:
            logger.warning(
                "Early-stop align mode has no selector metric; no reference "
                "run is selected"
            )
            return None
        view = self._view
        if view is None:
            return None
        selected = view.selected(rule)
        self._track_selection(selector, selected, epoch)
        if selected is None:
            self._warn_no_reference(
                f"selector:{selector}",
                "Early-stop selector metric %r is absent from all %d "
                "reference run(s); no reference run is selected",
                selector,
                len(view.runs),
            )
        else:
            self._clear_no_reference(f"selector:{selector}")
        return selected

    def _warn_missing_metric(
        self, rule: EarlyStopRule, epoch: int | None, count: int
    ) -> None:
        """Warn once that ``rule``'s metric has no reference point this epoch."""
        key = f"metric:{rule.metric}"
        if rule.mode is EarlyStopMode.all_any_epoch:
            self._warn_no_reference(
                key,
                "Early-stop metric %r is absent from all %d reference "
                "run(s) at every step (epoch %s)",
                rule.metric,
                count,
                epoch,
            )
        elif rule.mode in (
            EarlyStopMode.all_at_epoch,
            EarlyStopMode.align_to_best_at_epoch,
        ):
            self._warn_no_reference(
                key,
                "Early-stop metric %r has no reference point at step %s "
                "over %d reference run(s)",
                rule.metric,
                epoch,
                count,
            )
        else:
            self._warn_no_reference(
                key,
                "Early-stop metric %r has no reference point at or "
                "before step %s over %d reference run(s)",
                rule.metric,
                epoch,
                count,
            )

    def _log_history_failures(self) -> None:
        """Log each failed reference history read once for this refresh."""
        view = self._view
        if view is None:
            return
        selectors = {
            rule.selector_metric
            for rule in self.config.rules
            if rule.mode in _ALIGN_MODES
        }
        for (run_id, metric), exc in view.failures.items():
            if metric in selectors:
                logger.warning(
                    "Early-stop selector metric history read failed for run "
                    "%r metric %r: %s",
                    run_id,
                    metric,
                    exc,
                )
            else:
                logger.warning(
                    "Early-stop metric history read failed for run %r "
                    "metric %r: %s",
                    run_id,
                    metric,
                    exc,
                )

    def _merge_self_history(self, epoch: int | None) -> None:
        """Merge this run's own logged history into the observed history.

        Observed history would otherwise start at the first ``should_stop``
        call, so a resumed or ``start_epoch`` run would forget the epochs it
        logged before this process started.  Reading the current run's own
        metric history from MLflow lets re-judging cover those epochs.  The
        epoch currently being evaluated (``step >= epoch``) is excluded: the
        engine logs it before refreshing, so it would otherwise be merged and
        then appended again by ``should_stop``, double-counting it.  With
        ``epoch`` of ``None`` (launch prime) every logged step is past and is
        merged.  An epoch already observed in this process always wins, so a
        lagging or stale read never overwrites a value already recorded; an
        epoch whose freshly sampled reference baseline is ``None`` has no
        backing and is skipped.  A read failure is logged once and skipped,
        never fatal.
        """
        view = self._view
        if view is None:
            return
        for rule in self.config.rules:
            metric = rule.metric
            observed_epochs = {
                epoch for epoch, _value, _stored in self._observed[metric]
            }
            key = f"self:{metric}"
            try:
                history = self._client.get_metric_history(
                    self._current_run_id, metric
                )
            except Exception as exc:  # noqa: BLE001 - a read must never kill a run
                self._warn_no_reference(
                    key,
                    "Early-stop self metric history read failed for metric "
                    "%r: %s",
                    metric,
                    exc,
                )
                continue
            self._clear_no_reference(key)
            for point in history:
                step = point.step
                if epoch is not None and step >= epoch:
                    continue
                if step in observed_epochs:
                    continue
                value = _finite_float(point.value)
                if value is None:
                    continue
                baseline = view.baseline(rule, step)
                if baseline is None:
                    continue
                self._observed[metric].append((step, value, baseline))
                observed_epochs.add(step)
            # Keep the history chronological so the newest-first scan in
            # ``_consecutive_failures`` sees a trailing streak correctly.
            self._observed[metric].sort(key=lambda entry: entry[0])

    def _compute_baselines(
        self, runs: list, epoch: int | None
    ) -> dict[str, float]:
        """Baseline per rule, sampled from the current reference view."""
        view = self._view
        if view is None:
            return {}
        baselines: dict[str, float] = {}
        for rule in self.config.rules:
            if rule.mode in _ALIGN_MODES and (
                self._resolve_selection(rule, epoch) is None
            ):
                # No selected run: the selector warning already fired and the
                # rule is inert, so no metric-absent warning is emitted.
                continue
            value = view.baseline(rule, epoch)
            if value is None:
                if (
                    rule.mode is EarlyStopMode.all_any_epoch
                    or epoch is not None
                ):
                    # Align modes sample a single selected run, so their
                    # message reports one reference run, not the whole set.
                    count = 1 if rule.mode in _ALIGN_MODES else len(runs)
                    self._warn_missing_metric(rule, epoch, count)
                continue
            self._clear_no_reference(f"metric:{rule.metric}")
            baselines[rule.metric] = value
        return baselines

    def _rules_summary(self) -> str:
        """Compact ``metric:mode[:selector->run]`` summary for the info line."""
        parts: list[str] = []
        for rule in self.config.rules:
            if rule.mode in _ALIGN_MODES:
                selected = self._selected_reference_runs.get(
                    rule.selector_metric
                )
                parts.append(
                    f"{rule.metric}:{rule.mode.value}:"
                    f"{rule.selector_metric}->{selected}"
                )
            else:
                parts.append(f"{rule.metric}:{rule.mode.value}")
        return ", ".join(parts)

    def _refresh(self, *, epoch: int | None) -> bool:
        self._prior_selected_reference_runs = dict(
            self._selected_reference_runs
        )
        runs = self._search()
        if runs is None:
            if not self._has_snapshot:
                self._warn_no_reference(
                    "search:all",
                    "Early-stop reference search failed and no cache exists "
                    "(epoch %s)",
                    epoch,
                )
                return False
            # Keep the previous view and every cached baseline, epoch-bounded
            # rules included, so all modes can still re-judge their history
            # against the last known reference data while the search is down.
            self._warn_no_reference(
                "search:all",
                "Early-stop reference refresh failed at epoch %s; keeping "
                "cached view and baselines",
                epoch,
            )
            return True
        self._clear_no_reference("search:all")

        # A successful search replaces the reference view; a failed one keeps
        # the previous view (and its cached baselines) so a read never kills
        # the run.  Keep the outgoing view so change detection can compare the
        # raw reference histories.
        self._prior_view = self._view
        self._view = _ReferenceView(
            runs=runs,
            client=self._client,
            current_run_id=self._current_run_id,
            metrics=self._reference_metrics,
        )
        self._log_history_failures()
        if not self._self_history_merged:
            self._merge_self_history(epoch)
            self._self_history_merged = True
        baselines = self._compute_baselines(runs, epoch)
        self._detect_baseline_changes(epoch, baselines)
        self._prior_baselines = dict(self._baselines)
        self._baselines = baselines
        self._has_snapshot = True
        self._reference_run_ids = tuple(
            run.info.run_id for run in self._view.runs
        )
        self.last_good_epoch = epoch
        logger.info(
            "Early-stop baselines at epoch %s over %d reference run(s) "
            "(%s): %s",
            epoch,
            len(self._view.runs),
            self._rules_summary(),
            baselines,
        )
        if any(mode in _EPOCH_BOUNDED_MODES for mode in self._modes.values()):
            self._warn_param_mismatches(runs)
        return True

    @staticmethod
    def _threshold_value(baseline: float, rule: EarlyStopRule) -> float:
        """Absolute value the metric must beat to pass, from ``baseline``.

        The rule's ``threshold`` is relative: a maximised metric must stay at
        or above ``baseline * (1 - threshold)``, a minimised metric at or
        below ``baseline * (1 + threshold)``.
        """
        if rule.direction == "max":
            return baseline * (1.0 - rule.threshold)
        return baseline * (1.0 + rule.threshold)

    @staticmethod
    def _fails(value: float, baseline: float, rule: EarlyStopRule) -> bool:
        """True when ``value`` drifts past ``rule``'s relative threshold."""
        if value != value:  # NaN counts as a failure
            return True
        threshold = EarlyStopper._threshold_value(baseline, rule)
        if rule.direction == "max":
            return value < threshold
        return value > threshold

    def _consecutive_failures(
        self,
        rule: EarlyStopRule,
        baseline_for: Callable[[int], float | None],
    ) -> tuple[int, int | None]:
        """Trailing consecutive failures and the last passing epoch.

        Scans the rule's observed history newest-first and judges each
        observation against the baseline ``baseline_for`` samples for that
        observation's own epoch from the current reference view.  Sampling
        per epoch is what lets a reference run that revises a past MLflow
        point re-judge the corresponding past evaluation, while a reference
        that merely improves at a later step cannot retroactively fail
        earlier epochs.

        A re-sampled baseline of ``None`` means that epoch has no qualifying
        reference point any more.  Such an observation is treated as passing:
        the scan stops, the epoch becomes the last passing epoch, and it never
        counts as a failure, because a search must never end a run merely
        because a reference point went missing.  Absent evaluations were
        never appended, so they neither break nor advance a streak.
        """
        count = 0
        for epoch, value, _stored in reversed(self._observed[rule.metric]):
            baseline = baseline_for(epoch)
            if baseline is None or not self._fails(value, baseline, rule):
                return count, epoch
            count += 1
        return count, None

    @staticmethod
    def _baselines_equal(
        previous: float | None, current: float | None
    ) -> bool:
        """True when two sampled baselines are the same reference value."""
        if previous is None or current is None:
            return previous is current
        return math.isclose(previous, current, rel_tol=1e-12, abs_tol=0.0)

    def _reference_changed(self, rule: EarlyStopRule) -> tuple[str, ...]:
        """Reasons the reference snapshot changed for ``rule``, if any.

        Compares the raw, unfiltered reference data with the previous
        snapshot: a change in the reference run set, in ``rule``'s metric
        history, or (for align modes) in its selector history.  An empty
        tuple means MLflow supplied nothing that could change this rule's
        early-stop decision, which is the case for ``all_at_epoch`` when the
        epoch merely advanced against an unchanged reference.  The first
        snapshot is acquisition, not a change, so ``_prior_view`` of ``None``
        yields no reasons.
        """
        prior = self._prior_view
        view = self._view
        if prior is None or view is None:
            return ()
        reasons: list[str] = []
        if prior.run_ids != view.run_ids:
            reasons.append("reference run set changed")
        if (
            prior.raw_metric_fingerprint(rule.metric)
            != view.raw_metric_fingerprint(rule.metric)
        ):
            reasons.append(f"{rule.metric} history changed")
        if rule.mode in _ALIGN_MODES and rule.selector_metric is not None:
            if (
                prior.raw_metric_fingerprint(rule.selector_metric)
                != view.raw_metric_fingerprint(rule.selector_metric)
            ):
                reasons.append(
                    f"{rule.selector_metric} selector history changed"
                )
        return tuple(reasons)

    def _detect_baseline_changes(
        self, epoch: int | None, baselines: dict[str, float]
    ) -> None:
        """Record and trace reference-data changes for this refresh.

        A change is traced when the MLflow server supplied data that can
        alter the rule's early-stop decision: new or removed reference runs,
        or new or revised points in the rule's metric history (or its
        selector's history for align modes).  Comparing the raw, unfiltered
        snapshots this way means a rule whose mode merely samples a different
        value for the advancing epoch -- notably ``all_at_epoch`` -- is not
        reported as a change, while a genuine server update is.

        Independently, every stored per-observation baseline is re-sampled
        and any that moved is recorded in ``_revised_epochs`` (which drives
        the ``baseline_moved`` stop reason) and replaced so a revision is
        reported once.  The trace fires whether or not the run stops.
        """
        view = self._view
        for rule in self.config.rules:
            stored = self._observed[rule.metric]
            revised: list[int] = []
            for index, (observed_epoch, value, stored_baseline) in enumerate(
                stored
            ):
                fresh = (
                    view.baseline(rule, observed_epoch)
                    if view is not None
                    else None
                )
                if not self._baselines_equal(stored_baseline, fresh):
                    revised.append(observed_epoch)
                    stored[index] = (observed_epoch, value, fresh)
            self._revised_epochs[rule.metric] = tuple(revised)
            reasons = self._reference_changed(rule)
            if reasons:
                self._log_baseline_change(
                    epoch,
                    rule,
                    baselines.get(rule.metric),
                    tuple(revised),
                    reasons,
                )

    def _log_baseline_change(
        self,
        epoch: int | None,
        rule: EarlyStopRule,
        new_current: float | None,
        revised: tuple[int, ...],
        reasons: tuple[str, ...],
    ) -> None:
        """Trace one rule's reference-data change for this refresh."""
        previous_current = self._baselines.get(rule.metric)
        if rule.metric in self._baselines and not self._baselines_equal(
            previous_current, new_current
        ):
            current_fragment = f"current {previous_current} -> {new_current}"
        else:
            current_fragment = f"current unchanged at {new_current}"
        reference_fragment = f"; reference {', '.join(reasons)}"
        run_fragment = ""
        if rule.mode in _ALIGN_MODES:
            selector = rule.selector_metric
            run_fragment = (
                "; selected run "
                f"{self._prior_selected_reference_runs.get(selector)} -> "
                f"{self._selected_reference_runs.get(selector)}"
            )
        revised_fragment = (
            f"; revised observed epochs {list(revised)}" if revised else ""
        )
        logger.info(
            "Early-stop baseline changed at epoch %s for metric %r "
            "(mode %s): %s%s%s%s",
            epoch,
            rule.metric,
            rule.mode.value,
            current_fragment,
            reference_fragment,
            run_fragment,
            revised_fragment,
        )

    def _log_rule_evaluation(
        self,
        rule: EarlyStopRule,
        epoch: int,
        value: float,
        baseline: float,
        failed: bool,
        trailing: int,
    ) -> None:
        """One readable line per rule per evaluation.

        Shows the current value, the absolute cutoff the metric is compared
        against, the reference value before the threshold calculation, the
        pass/fail verdict, and the trailing failure count out of patience.
        """
        logger.info(
            "Early-stop epoch %d rule %r: value=%g, threshold=%g, "
            "reference=%g, direction=%s -> %s; consecutive failures %d/%d",
            epoch,
            rule.metric,
            value,
            self._threshold_value(baseline, rule),
            baseline,
            rule.direction,
            "FAIL" if failed else "pass",
            trailing,
            rule.patience,
        )

    def _log_stop(
        self,
        rule: EarlyStopRule,
        epoch: int,
        baseline: float,
        trailing: int,
    ) -> None:
        """Log the stop and, for a moved baseline, the counterfactual."""
        selector = rule.selector_metric
        logger.warning(
            "Early stopping at epoch %d: metric %r failed %d trailing "
            "evaluation(s) (patience %d) under baseline %s (previous %s); "
            "reason=%s, selector %r, selected run %s -> %s, "
            "last passing epoch=%s",
            epoch,
            rule.metric,
            trailing,
            rule.patience,
            baseline,
            self._prior_baselines.get(rule.metric),
            self.stop_reason,
            selector,
            self._prior_selected_reference_runs.get(selector),
            self._selected_reference_runs.get(selector),
            self.last_passing_epoch,
        )

    def should_stop(
        self, metrics: dict[str, float], epoch: int
    ) -> bool:
        """Fold one epoch's metrics in and report whether to stop.

        Metrics absent from ``metrics`` were not evaluated this epoch and
        neither increment nor reset their patience counter.

        The counter is a trailing recompute over the observed history, not a
        live increment.  Every observation is re-judged each epoch against the
        baseline the current reference view samples for its own epoch, so a
        reference run that revises a past MLflow point re-judges that past
        evaluation; for ``all_any_epoch`` the sampled baseline is the global
        best and a strictly tighter one can stop the run at once, while a
        reference that only improves at a later step cannot retroactively
        fail earlier epoch-bounded epochs.  A re-sampled baseline of ``None``
        never counts as a failure.  When a stop fires, its reason is
        ``baseline_moved`` if the firing rule had a previously observed epoch
        whose baseline was revised by the latest refresh, else ``threshold``.
        """
        if not self._has_snapshot:
            return False
        view = self._view
        if view is None:
            return False
        for rule in self.config.rules:
            if rule.metric not in metrics:
                continue
            baseline = self._baselines.get(rule.metric)
            if baseline is None:
                # No qualifying reference point this epoch: inert, and the
                # epoch is not observed so a later baseline counts from zero.
                continue
            value = metrics[rule.metric]
            self._observed[rule.metric].append((epoch, value, baseline))
            failed = self._fails(value, baseline, rule)
            trailing, last_passing = self._consecutive_failures(
                rule, lambda moment, rule=rule: view.baseline(rule, moment)
            )
            self._log_rule_evaluation(
                rule, epoch, value, baseline, failed, trailing
            )
            if trailing < rule.patience:
                continue
            self.stopped = True
            self.stop_metric = rule.metric
            self.stop_epoch = epoch
            self.stop_reason = (
                "baseline_moved"
                if self._revised_epochs.get(rule.metric)
                else "threshold"
            )
            self.last_passing_epoch = last_passing
            self._log_stop(rule, epoch, baseline, trailing)
            return True
        return False


def extract_top_directions(source: bytes | None) -> dict[str, str]:
    """Read ``_TOP_DIRECTIONS`` out of an instance-config file's bytes.

    Best-effort: an unparsable or absent mapping yields ``{}`` so the
    default direction map still applies.  ``_TOP_DIRECTIONS`` must be a
    literal assignment for the CLI to see it; a computed mapping is
    invisible to this AST scan.
    """
    if not source:
        return {}
    try:
        tree = ast.parse(source.decode("utf-8"))
    except (SyntaxError, UnicodeDecodeError):
        return {}
    for node in tree.body:
        target = None
        value = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        if isinstance(target, ast.Name) and target.id == "_TOP_DIRECTIONS":
            if value is None:
                return {}
            try:
                literal = ast.literal_eval(value)
            except (ValueError, TypeError):
                return {}
            if isinstance(literal, dict):
                return {str(k): str(v) for k, v in literal.items()}
    return {}


def _resolve_selector_direction(
    selector: str, directions: dict[str, str], *, context: str = ""
) -> str:
    """Resolve a selector metric's direction or raise ``ValueError``."""
    direction = resolve_direction(selector, directions)
    if direction is None:
        raise ValueError(
            f"Unknown early-stop selector metric {selector!r}{context}: no "
            "direction is known. Add it to the instance config's "
            "_TOP_DIRECTIONS or choose a metric with a default direction."
        )
    if direction not in ("min", "max"):
        raise ValueError(
            f"Early-stop selector metric {selector!r}{context} resolves to "
            f"direction {direction!r}; expected 'min' or 'max'"
        )
    return direction


def parse_metric_spec(
    spec: str,
    *,
    threshold: float,
    patience: int,
    directions: dict[str, str],
    default_mode: EarlyStopMode = EarlyStopMode.all_any_epoch,
    default_selector_metric: str | None = None,
    default_selector_direction: str | None = None,
) -> EarlyStopRule:
    """Parse ``name[:t=THRESHOLD[,p=PATIENCE][,m=MODE[:SELECTOR]]]`` into a rule.

    ``t``/``threshold``, ``p``/``patience`` and ``m``/``mode`` are aliases and
    may appear in either order; omitted fields fall back to the ``threshold``,
    ``patience`` and ``default_*`` arguments.  A spec's own ``m=`` overrides
    both the default mode and its selector; a spec without ``m=`` inherits the
    pair together.  Raises ``ValueError`` for a malformed spec or a metric
    with no known direction (an unknown metric must crash before a remote job
    is spawned).
    """
    name, separator, params = spec.partition(":")
    name = name.strip()
    if not name:
        raise ValueError(
            f"Early-stop metric requires a name in spec {spec!r}: "
            f"expected {_SPEC_FORM}"
        )

    explicit_threshold: float | None = None
    explicit_patience: int | None = None
    explicit_mode: EarlyStopMode | None = None
    explicit_selector: str | None = None
    if separator:
        if not params.strip():
            raise ValueError(
                f"Invalid early-stop metric {spec!r}: expected {_SPEC_FORM}"
            )
        for field in params.split(","):
            key, equals, value = field.partition("=")
            key = key.strip()
            value = value.strip()
            if not equals or not key or not value:
                raise ValueError(
                    f"Invalid parameter {field.strip()!r} in early-stop "
                    f"metric {spec!r}: expected {_SPEC_FORM}"
                )
            if key in _THRESHOLD_KEYS:
                if explicit_threshold is not None:
                    raise ValueError(
                        f"Duplicate threshold in early-stop metric {spec!r}"
                    )
                try:
                    explicit_threshold = float(value)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid threshold in early-stop metric {spec!r}"
                    ) from exc
            elif key in _PATIENCE_KEYS:
                if explicit_patience is not None:
                    raise ValueError(
                        f"Duplicate patience in early-stop metric {spec!r}"
                    )
                try:
                    explicit_patience = int(value)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid patience in early-stop metric {spec!r}"
                    ) from exc
            elif key in _MODE_KEYS:
                if explicit_mode is not None:
                    raise ValueError(
                        f"Duplicate mode in early-stop metric {spec!r}"
                    )
                try:
                    explicit_mode, explicit_selector = parse_mode_token(value)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid mode in early-stop metric {spec!r}: {exc}"
                    ) from exc
            else:
                raise ValueError(
                    f"Unknown parameter {key!r} in early-stop metric "
                    f"{spec!r}: expected {_SPEC_FORM}"
                )

    parsed_threshold = (
        threshold if explicit_threshold is None else explicit_threshold
    )
    parsed_patience = (
        patience if explicit_patience is None else explicit_patience
    )

    if parsed_threshold < 0:
        raise ValueError(
            f"Early-stop threshold for {name!r} must be >= 0"
        )
    if parsed_patience < 1:
        raise ValueError(
            f"Early-stop patience for {name!r} must be >= 1"
        )

    direction = resolve_direction(name, directions)
    if direction is None:
        raise ValueError(
            f"Unknown early-stop metric {name!r}: no direction is known. "
            "Add it to the instance config's _TOP_DIRECTIONS or choose a "
            "metric with a default direction."
        )
    if direction not in ("min", "max"):
        raise ValueError(
            f"Early-stop metric {name!r} resolves to direction "
            f"{direction!r}; expected 'min' or 'max'"
        )

    if explicit_mode is not None:
        mode = explicit_mode
        selector_metric = explicit_selector
        selector_direction = (
            _resolve_selector_direction(
                selector_metric,
                directions,
                context=f" in early-stop metric {spec!r}",
            )
            if selector_metric
            else None
        )
    else:
        mode = default_mode
        selector_metric = default_selector_metric
        selector_direction = default_selector_direction
        if selector_metric and selector_direction is None:
            selector_direction = _resolve_selector_direction(
                selector_metric,
                directions,
                context=f" in early-stop metric {spec!r}",
            )
    if mode in _ALIGN_MODES and not selector_metric:
        raise ValueError(
            f"Early-stop metric {spec!r} in mode {mode.value!r} requires a "
            f"selector metric: m={mode.value}:<metric>"
        )
    if selector_metric and mode not in _ALIGN_MODES:
        raise ValueError(
            f"Early-stop metric {spec!r} in mode {mode.value!r} does not take "
            "a selector metric"
        )

    return EarlyStopRule(
        metric=name,
        threshold=parsed_threshold,
        patience=parsed_patience,
        direction=direction,
        mode=mode,
        selector_metric=selector_metric,
        selector_direction=selector_direction,
    )


def build_early_stop_config(
    *,
    specs: list[str],
    threshold: float,
    patience: int,
    parent_ids: list[str],
    run_names: list[str],
    directions: dict[str, str],
    default_mode: EarlyStopMode = EarlyStopMode.all_any_epoch,
    default_selector_metric: str | None = None,
    auto_parent: bool = True,
) -> EarlyStopConfig:
    """Validate every spec and assemble the config; at least one is required.

    ``default_mode``/``default_selector_metric`` are the global defaults for
    specs that omit ``m=``; a spec's own ``m=`` overrides both together.
    """
    if not specs:
        raise ValueError(
            "--early-stop requires at least one --early-stop"
        )
    if default_mode in _ALIGN_MODES:
        if not default_selector_metric:
            raise ValueError(
                f"--early-stop-mode {default_mode.value!r} requires a selector "
                f"metric: {default_mode.value}:<metric>"
            )
    elif default_selector_metric:
        raise ValueError(
            f"--early-stop-mode {default_mode.value!r} does not take a selector metric"
        )
    default_selector_direction: str | None = None
    if default_selector_metric:
        default_selector_direction = _resolve_selector_direction(
            default_selector_metric, directions
        )
    parsed: list[EarlyStopRule] = []
    seen: set[str] = set()
    for spec in specs:
        rule = parse_metric_spec(
            spec,
            threshold=threshold,
            patience=patience,
            directions=directions,
            default_mode=default_mode,
            default_selector_metric=default_selector_metric,
            default_selector_direction=default_selector_direction,
        )
        if rule.metric in seen:
            raise ValueError(
                f"Duplicate early-stop metric {rule.metric!r}"
            )
        seen.add(rule.metric)
        parsed.append(rule)
    return EarlyStopConfig(
        rules=tuple(parsed),
        parent_ids=tuple(parent_ids),
        run_names=tuple(run_names),
        default_mode=default_mode,
        default_selector_metric=default_selector_metric,
        default_selector_direction=default_selector_direction,
        auto_parent=auto_parent,
    )
