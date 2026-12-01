"""Engine-owned early stopping against reference-run metrics.

The stopper watches metrics named on the CLI.  For each metric it builds a
baseline from other MLflow runs in the same experiment, filtered by parent id
and/or run name in one OR chain; with no filters every other run counts.  A
metric fails an epoch when its reported value drifts further than its relative
threshold from the best reference value in the metric's direction.  After
``patience`` consecutive failed *evaluations* of any watched metric the engine
ends the run early.  Patience is recomputed each epoch from the observed
history: in ``all_any_epoch`` a new reference point can revise the global
baseline for any earlier epoch, so earlier evaluations are re-judged against
the latest value and a run that only cleared an older, looser baseline can stop
at once.  The epoch-bounded modes sample a baseline per epoch, so each
evaluation keeps the baseline in force at its own epoch; a reference run that
merely improves at a later step does not retroactively fail the whole run.  A
baseline that loosens recomputes to a smaller trailing count the same way.

Reference values are a moving target: sibling sweep runs may still be
training.  Baselines are cached at launch and refreshed once per epoch; a
failed refresh keeps the last good cache and never stops training by itself.
When no cache was ever retrieved the engine treats the reference data as
unavailable and ends the run.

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
from typing import Protocol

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
        # ``selector:<name>`` and ``search:<filter>``.
        self._warned_no_reference: set[str] = set()
        self._baselines: dict[str, float] = {}
        self._prior_baselines: dict[str, float] = {}
        self._has_snapshot = False
        self._reference_run_ids: tuple[str, ...] = ()
        # Selected reference run per selector metric, so rules that share a
        # selector read the same selection.
        self._selected_reference_runs: dict[str, str | None] = {}
        self._prior_selected_reference_runs: dict[str, str | None] = {}
        self._counters: dict[str, int] = {
            rule.metric: 0 for rule in config.rules
        }
        # ``(epoch, value, baseline)`` per watched metric, appended only when
        # the metric is present and a baseline exists.  The baseline is the
        # value in force at that epoch.  The trailing failure count is
        # recomputed from this history each epoch: ``all_any_epoch`` re-judges
        # every observation against the latest global baseline, while the
        # epoch-bounded modes judge each observation against its own stored
        # near-contemporaneous baseline so a reference that simply improves at
        # a later step cannot retroactively fail the whole run.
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

    def _all_any_epoch_value(
        self, runs: list, epoch: int | None, rule: EarlyStopRule
    ) -> float | None:
        """Best value in ``rule``'s metric across every logged reference step.

        ``epoch`` only feeds the warning text: this mode deliberately scans
        the whole history, including steps beyond the current epoch.  A run
        whose history read fails is skipped; a run whose history read succeeds
        but holds no points falls back to its ``data.metrics`` snapshot.
        """
        values: list[float] = []
        for run in runs:
            try:
                history = self._client.get_metric_history(
                    run.info.run_id, rule.metric
                )
            except Exception as exc:  # noqa: BLE001 - a read must never kill a run
                logger.warning(
                    "Early-stop metric history read failed for run %r "
                    "metric %r: %s",
                    run.info.run_id,
                    rule.metric,
                    exc,
                )
                continue
            points = [
                value
                for point in history
                if (value := _finite_float(point.value)) is not None
            ]
            if not points:
                snapshot = _finite_float(
                    getattr(run.data, "metrics", {}).get(rule.metric)
                )
                if snapshot is not None:
                    points = [snapshot]
            values.extend(points)
        if not values:
            self._warn_no_reference(
                f"metric:{rule.metric}",
                "Early-stop metric %r is absent from all %d reference "
                "run(s) at every step (epoch %s)",
                rule.metric,
                len(runs),
                epoch,
            )
            return None
        self._clear_no_reference(f"metric:{rule.metric}")
        return max(values) if rule.direction == "max" else min(values)

    def _all_to_epoch_value(
        self, runs: list, epoch: int | None, rule: EarlyStopRule
    ) -> float | None:
        """Best value in ``rule``'s metric at or before ``epoch``.

        Only metric-history points whose ``.step`` is less than or equal to
        ``epoch`` count; points beyond the current epoch are excluded even when
        they are better.  A reference run with no qualifying point contributes
        nothing, and a successful history read that holds no such point never
        falls back to the run's latest ``data.metrics`` snapshot (that snapshot
        may reflect a step after ``epoch``).  A failed history read is logged
        and skipped so a read never kills the run.
        """
        if epoch is None:
            return None
        values: list[float] = []
        for run in runs:
            try:
                history = self._client.get_metric_history(
                    run.info.run_id, rule.metric
                )
            except Exception as exc:  # noqa: BLE001 - a read must never kill a run
                logger.warning(
                    "Early-stop metric history read failed for run %r "
                    "metric %r: %s",
                    run.info.run_id,
                    rule.metric,
                    exc,
                )
                continue
            for point in history:
                if point.step > epoch:
                    continue
                value = _finite_float(point.value)
                if value is None:
                    continue
                values.append(value)
        if not values:
            self._warn_no_reference(
                f"metric:{rule.metric}",
                "Early-stop metric %r has no reference point at or "
                "before step %s over %d reference run(s)",
                rule.metric,
                epoch,
                len(runs),
            )
            return None
        self._clear_no_reference(f"metric:{rule.metric}")
        return max(values) if rule.direction == "max" else min(values)

    def _all_at_epoch_value(
        self, runs: list, epoch: int | None, rule: EarlyStopRule
    ) -> float | None:
        """Best value in ``rule``'s metric among reference points at ``epoch``.

        Only metric-history points whose ``.step`` equals ``epoch`` count; a
        reference run with no point at that step contributes nothing.  A
        failed history read is logged and skipped so a read never kills the
        run.
        """
        if epoch is None:
            return None
        values: list[float] = []
        for run in runs:
            try:
                history = self._client.get_metric_history(
                    run.info.run_id, rule.metric
                )
            except Exception as exc:  # noqa: BLE001 - a read must never kill a run
                logger.warning(
                    "Early-stop metric history read failed for run %r "
                    "metric %r: %s",
                    run.info.run_id,
                    rule.metric,
                    exc,
                )
                continue
            for point in history:
                if point.step != epoch:
                    continue
                value = float(point.value)
                if value != value:  # NaN carries no comparison
                    continue
                values.append(value)
        if not values:
            self._warn_no_reference(
                f"metric:{rule.metric}",
                "Early-stop metric %r has no reference point at step %s "
                "over %d reference run(s)",
                rule.metric,
                epoch,
                len(runs),
            )
            return None
        self._clear_no_reference(f"metric:{rule.metric}")
        return max(values) if rule.direction == "max" else min(values)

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

    def _select_reference_run(
        self, runs: list, metric: str | None, direction: str | None
    ) -> _SelectedRun | None:
        """The reference run whose selector metric is best over any epoch.

        Reads every candidate's full metric history, keeps finite values, and
        picks the run with the best value in ``direction``.  Ties break on run
        id ascending so the choice is deterministic.  A run whose history read
        fails is skipped, and there is no ``data.metrics`` snapshot fallback.
        """
        if metric is None or direction is None:
            logger.warning(
                "Early-stop align mode has no selector metric; no reference "
                "run is selected"
            )
            return None
        selected: _SelectedRun | None = None
        for run in sorted(runs, key=lambda candidate: candidate.info.run_id):
            try:
                history = self._client.get_metric_history(
                    run.info.run_id, metric
                )
            except Exception as exc:  # noqa: BLE001 - a read must never kill a run
                logger.warning(
                    "Early-stop selector metric history read failed for run "
                    "%r metric %r: %s",
                    run.info.run_id,
                    metric,
                    exc,
                )
                continue
            point = _best_point(history, direction)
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
        if selected is None:
            self._warn_no_reference(
                f"selector:{metric}",
                "Early-stop selector metric %r is absent from all %d "
                "reference run(s); no reference run is selected",
                metric,
                len(runs),
            )
        else:
            self._clear_no_reference(f"selector:{metric}")
        return selected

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

    def _selection_for(
        self,
        runs: list,
        epoch: int | None,
        rule: EarlyStopRule,
        cache: dict[str, _SelectedRun | None],
    ) -> _SelectedRun | None:
        """The run ``rule``'s selector picks, cached within one refresh."""
        selector = rule.selector_metric
        if selector is None:
            logger.warning(
                "Early-stop align mode has no selector metric; no reference "
                "run is selected"
            )
            return None
        if selector not in cache:
            cache[selector] = self._select_reference_run(
                runs, selector, rule.selector_direction
            )
            self._track_selection(selector, cache[selector], epoch)
        return cache[selector]

    def _align_to_best_value(
        self,
        runs: list,
        epoch: int | None,
        rule: EarlyStopRule,
        selected: _SelectedRun | None,
    ) -> float | None:
        """Best value in ``rule``'s metric in the selected run up to ``epoch``."""
        if selected is None:
            return None
        selected_runs = [
            run for run in runs if run.info.run_id == selected.run_id
        ]
        return self._all_to_epoch_value(selected_runs, epoch, rule)

    def _align_to_best_at_epoch_value(
        self,
        runs: list,
        epoch: int | None,
        rule: EarlyStopRule,
        selected: _SelectedRun | None,
    ) -> float | None:
        """Best value in ``rule``'s metric in the selected run at ``epoch``."""
        if selected is None:
            return None
        selected_runs = [
            run for run in runs if run.info.run_id == selected.run_id
        ]
        return self._all_at_epoch_value(selected_runs, epoch, rule)

    def _is_epoch_bounded(self, metric: str) -> bool:
        """True when ``metric``'s effective mode cannot reuse a later epoch."""
        return self._modes.get(metric, EarlyStopMode.all_any_epoch) in (
            _EPOCH_BOUNDED_MODES
        )

    def _rule_baseline(
        self,
        runs: list,
        epoch: int | None,
        rule: EarlyStopRule,
        selections: dict[str, _SelectedRun | None],
    ) -> float | None:
        """One rule's baseline, sampled by that rule's effective mode."""
        if rule.mode is EarlyStopMode.all_to_epoch:
            return self._all_to_epoch_value(runs, epoch, rule)
        if rule.mode is EarlyStopMode.all_at_epoch:
            return self._all_at_epoch_value(runs, epoch, rule)
        if rule.mode is EarlyStopMode.align_to_best:
            selected = self._selection_for(runs, epoch, rule, selections)
            return self._align_to_best_value(runs, epoch, rule, selected)
        if rule.mode is EarlyStopMode.align_to_best_at_epoch:
            selected = self._selection_for(runs, epoch, rule, selections)
            return self._align_to_best_at_epoch_value(
                runs, epoch, rule, selected
            )
        return self._all_any_epoch_value(runs, epoch, rule)

    def _compute_baselines(
        self, runs: list, epoch: int | None
    ) -> dict[str, float]:
        """Baseline per rule, dispatching on each rule's effective mode."""
        baselines: dict[str, float] = {}
        selections: dict[str, _SelectedRun | None] = {}
        for rule in self.config.rules:
            value = self._rule_baseline(runs, epoch, rule, selections)
            if value is not None:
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
            kept = {
                metric: value
                for metric, value in self._baselines.items()
                if not self._is_epoch_bounded(metric)
            }
            if any(
                mode in _EPOCH_BOUNDED_MODES for mode in self._modes.values()
            ):
                # Per-epoch rules cannot reuse a later epoch's baseline.
                self._baselines = kept
                self._warn_no_reference(
                    "search:all",
                    "Early-stop reference refresh failed at epoch %s; "
                    "discarding per-epoch baselines",
                    epoch,
                )
            else:
                self._warn_no_reference(
                    "search:all",
                    "Early-stop reference refresh failed at epoch %s; "
                    "keeping cached baselines",
                    epoch,
                )
            return True
        self._clear_no_reference("search:all")

        baselines = self._compute_baselines(runs, epoch)
        self._prior_baselines = dict(self._baselines)
        self._baselines = baselines
        self._has_snapshot = True
        self._reference_run_ids = tuple(run.info.run_id for run in runs)
        self.last_good_epoch = epoch
        logger.info(
            "Early-stop baselines at epoch %s over %d reference run(s) "
            "(%s): %s",
            epoch,
            len(runs),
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

    @staticmethod
    def _rejudges_whole_history(rule: EarlyStopRule) -> bool:
        """True when the latest baseline applies to every observed epoch.

        ``all_any_epoch`` scans every logged step, so a new reference point
        can revise the baseline for any earlier epoch and re-judging the
        history against the latest value is meaningful.  Every epoch-bounded
        mode samples a baseline per epoch, so applying a later, tighter
        baseline to older epochs compares different training points and
        manufactures failures.  Those modes judge each observation against
        the baseline stored for its own epoch instead.
        """
        return rule.mode not in _EPOCH_BOUNDED_MODES

    def _observation_baseline(
        self,
        rule: EarlyStopRule,
        current_baseline: float,
        observed_baseline: float,
    ) -> float:
        """Baseline to judge one observed evaluation against."""
        if self._rejudges_whole_history(rule):
            return current_baseline
        return observed_baseline

    def _trailing_failures(
        self, metric: str, baseline: float, rule: EarlyStopRule
    ) -> int:
        """Consecutive failing evaluations at the end of the observed history.

        Absent evaluations were never appended, so they neither break nor
        advance a streak.  ``all_any_epoch`` judges against ``baseline``;
        epoch-bounded modes judge each entry against its own stored baseline.
        """
        count = 0
        for _epoch, value, observed_baseline in reversed(
            self._observed[metric]
        ):
            effective = self._observation_baseline(
                rule, baseline, observed_baseline
            )
            if not self._fails(value, effective, rule):
                break
            count += 1
        return count

    def _last_passing_epoch(
        self, metric: str, baseline: float, rule: EarlyStopRule
    ) -> int | None:
        """Epoch of the most recent passing evaluation under ``baseline``."""
        for epoch, value, observed_baseline in reversed(
            self._observed[metric]
        ):
            effective = self._observation_baseline(
                rule, baseline, observed_baseline
            )
            if not self._fails(value, effective, rule):
                return epoch
        return None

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
        live: int,
        trailing: int,
    ) -> None:
        """Log the stop and, for a moved baseline, the counterfactual."""
        selector = rule.selector_metric
        logger.warning(
            "Early stopping at epoch %d: metric %r failed %d trailing "
            "evaluation(s) (patience %d) under baseline %s (previous %s); "
            "reason=%s, live count=%d, selector %r, selected run %s -> %s, "
            "last passing epoch=%s",
            epoch,
            rule.metric,
            trailing,
            rule.patience,
            baseline,
            self._prior_baselines.get(rule.metric),
            self.stop_reason,
            live,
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
        live increment.  In ``all_any_epoch`` earlier evaluations are
        re-judged against the latest global baseline, so a strictly tighter
        baseline can stop the run at once.  The epoch-bounded modes judge each
        observation against the baseline in force at its own epoch, so a
        reference that improves at a later step cannot retroactively fail the
        whole run.
        """
        if not self._has_snapshot:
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
            previous_counter = self._counters[rule.metric]
            live = previous_counter + (1 if failed else 0)
            trailing = self._trailing_failures(
                rule.metric, baseline, rule
            )
            self._counters[rule.metric] = trailing
            self._log_rule_evaluation(
                rule, epoch, value, baseline, failed, trailing
            )
            if trailing < rule.patience:
                continue
            self.stopped = True
            self.stop_metric = rule.metric
            self.stop_epoch = epoch
            self.stop_reason = (
                "baseline_moved" if trailing > live else "threshold"
            )
            self.last_passing_epoch = self._last_passing_epoch(
                rule.metric, baseline, rule
            )
            self._log_stop(rule, epoch, baseline, live, trailing)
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
