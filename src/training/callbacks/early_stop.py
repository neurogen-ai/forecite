"""Engine-owned early stopping against reference-run metrics.

The stopper watches metrics named on the CLI.  For each metric it builds a
baseline from other MLflow runs in the same experiment, filtered by parent id
and/or run name in one OR chain; with no filters every other run counts.  A
metric fails an epoch when its reported value drifts further than its relative
threshold from the best reference value in the metric's direction.  After
``patience`` consecutive failed *evaluations* of any watched metric the engine
ends the run early.

Reference values are a moving target: sibling sweep runs may still be
training.  Baselines are cached at launch and refreshed once per epoch; a
failed refresh keeps the last good cache and never stops training by itself.
When no cache was ever retrieved the engine treats the reference data as
unavailable and ends the run.

The mode selects which reference points form the baseline.  In ``best`` mode
(the default) the baseline is the best value across *every* logged step of
every reference run, read from ``get_metric_history``; a run with no metric
history falls back to its latest ``data.metrics`` snapshot.  In
``best_to_epoch`` mode the baseline is the best value among reference points
*at or before* the current epoch E: points with ``step <= E`` count, points
with ``step > E`` are excluded even when they are better, and a run with no
qualifying point contributes nothing (there is no snapshot fallback, because
the snapshot may reflect a step after E).  In ``align`` mode
(``EarlyStopMode.align``) the baseline for epoch E is the best value among the
reference runs *at the same step E*.  In ``best_to_epoch`` and ``align`` modes
a reference run with no qualifying point contributes nothing to that epoch,
and when no reference has a qualifying point the rule is inert for the epoch
(no counter change, no stop): a successful search never ends a run merely
because no reference reached E.  A failed history read skips that run for that
metric only.  Both epoch-bounded modes warn when a reference run's
comparability params (``examples_per_epoch``, ``EPOCHS``, ``_EPOCHS``,
``epochs``) differ from the current run's, because epoch-aligned comparison
assumes matching values.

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

from training.tracking.best_metrics import resolve_direction
from utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)

DEFAULT_THRESHOLD = 0.05
DEFAULT_PATIENCE = 5
DEFAULT_MAX_REFERENCE_RUNS = 200

# Params that make epoch E the same training point across runs; a mismatch
# makes step-aligned comparison meaningless.
_COMPARABILITY_PARAM_KEYS = ("examples_per_epoch", "EPOCHS", "_EPOCHS", "epochs")

# ``--early-stop`` spec grammar: ``name[:t=THRESHOLD[,p=PATIENCE]]``.
_SPEC_FORM = "name[:t=THRESHOLD[,p=PATIENCE]]"
_THRESHOLD_KEYS = frozenset({"t", "threshold"})
_PATIENCE_KEYS = frozenset({"p", "patience"})


class EarlyStopMode(StrEnum):
    """How reference baselines are sampled each epoch.

    ``best`` scans every logged step of every reference run; ``best_to_epoch``
    scans steps at or before the current epoch; ``align`` scans only the
    current epoch's step.
    """

    best = "best"
    best_to_epoch = "best_to_epoch"
    align = "align"


@dataclass(frozen=True, kw_only=True)
class EarlyStopRule:
    """One watched metric and its stopping policy."""

    metric: str
    threshold: float
    patience: int
    direction: str  # "min" or "max"


@dataclass(frozen=True, kw_only=True)
class EarlyStopConfig:
    """Declarative early-stop configuration carried on ``TrainJob``."""

    rules: tuple[EarlyStopRule, ...] = ()
    parent_ids: tuple[str, ...] = ()
    run_names: tuple[str, ...] = ()
    max_reference_runs: int = DEFAULT_MAX_REFERENCE_RUNS
    mode: EarlyStopMode = EarlyStopMode.best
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
        self._warned_param_mismatches: set[tuple[str, str]] = set()
        self._warned_all_runs = False
        self._baselines: dict[str, float] = {}
        self._has_snapshot = False
        self._reference_run_ids: tuple[str, ...] = ()
        self._counters: dict[str, int] = {
            rule.metric: 0 for rule in config.rules
        }
        self.stopped = False
        self.stop_metric: str | None = None
        self.stop_epoch: int | None = None
        self.last_good_epoch: int | None = None

    @property
    def baselines(self) -> dict[str, float]:
        return dict(self._baselines)

    @property
    def reference_run_ids(self) -> tuple[str, ...]:
        return self._reference_run_ids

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
        return self._refresh(epoch=None)

    def refresh(self, epoch: int) -> bool:
        """Refresh baselines for ``epoch``.

        Returns ``True`` when a cache (fresh or previous) is available and
        ``False`` when the search failed and no cache was ever retrieved.
        """
        return self._refresh(epoch=epoch)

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
                logger.warning(
                    "Early-stop reference search failed for %r: %s",
                    filter_string,
                    exc,
                )
                continue
            succeeded = True
            for run in runs:
                merged.setdefault(run.info.run_id, run)
        if not succeeded:
            return None
        return list(merged.values())

    def _best_baselines(
        self, runs: list, epoch: int | None
    ) -> dict[str, float]:
        """Best value per metric across every logged step of the references.

        ``epoch`` only feeds the warning text: best mode deliberately scans
        the whole history, including steps beyond the current epoch.  A run
        whose history read fails is skipped for that metric; a run whose
        history read succeeds but holds no points falls back to its
        ``data.metrics`` snapshot.
        """
        baselines: dict[str, float] = {}
        for rule in self.config.rules:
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
                logger.warning(
                    "Early-stop metric %r is absent from all %d reference "
                    "run(s) at every step (epoch %s)",
                    rule.metric,
                    len(runs),
                    epoch,
                )
                continue
            baselines[rule.metric] = (
                max(values) if rule.direction == "max" else min(values)
            )
        return baselines

    def _best_to_epoch_baselines(
        self, runs: list, epoch: int | None
    ) -> dict[str, float]:
        """Best value per metric among reference points at or before ``epoch``.

        Only metric-history points whose ``.step`` is less than or equal to
        ``epoch`` count; points beyond the current epoch are excluded even when
        they are better.  A reference run with no qualifying point contributes
        nothing, and a successful history read that holds no such point never
        falls back to the run's latest ``data.metrics`` snapshot (that snapshot
        may reflect a step after ``epoch``).  A failed history read is logged
        and skipped so a read never kills the run.
        """
        if epoch is None:
            return {}
        baselines: dict[str, float] = {}
        for rule in self.config.rules:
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
                logger.warning(
                    "Early-stop metric %r has no reference point at or "
                    "before step %s over %d reference run(s)",
                    rule.metric,
                    epoch,
                    len(runs),
                )
                continue
            baselines[rule.metric] = (
                max(values) if rule.direction == "max" else min(values)
            )
        return baselines

    def _aligned_baselines(
        self, runs: list, epoch: int | None
    ) -> dict[str, float]:
        """Best value per metric among reference points at ``epoch``.

        Only metric-history points whose ``.step`` equals ``epoch`` count; a
        reference run with no point at that step contributes nothing.  A
        failed history read is logged and skipped so a read never kills the
        run.
        """
        if epoch is None:
            return {}
        baselines: dict[str, float] = {}
        for rule in self.config.rules:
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
                logger.warning(
                    "Early-stop metric %r has no reference point at step %s "
                    "over %d reference run(s)",
                    rule.metric,
                    epoch,
                    len(runs),
                )
                continue
            baselines[rule.metric] = (
                max(values) if rule.direction == "max" else min(values)
            )
        return baselines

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

    def _refresh(self, *, epoch: int | None) -> bool:
        runs = self._search()
        if runs is None:
            if not self._has_snapshot:
                logger.warning(
                    "Early-stop reference search failed and no cache exists "
                    "(epoch %s)",
                    epoch,
                )
                return False
            if self.config.mode in (
                EarlyStopMode.align,
                EarlyStopMode.best_to_epoch,
            ):
                # Per-epoch values cannot be reused for a new epoch.
                self._baselines = {}
                logger.warning(
                    "Early-stop reference refresh failed at epoch %s; "
                    "discarding per-epoch baselines",
                    epoch,
                )
            else:
                logger.warning(
                    "Early-stop reference refresh failed at epoch %s; "
                    "keeping cached baselines",
                    epoch,
                )
            return True

        if self.config.mode is EarlyStopMode.align:
            baselines = self._aligned_baselines(runs, epoch)
        elif self.config.mode is EarlyStopMode.best_to_epoch:
            baselines = self._best_to_epoch_baselines(runs, epoch)
        else:
            baselines = self._best_baselines(runs, epoch)

        self._baselines = baselines
        self._has_snapshot = True
        self._reference_run_ids = tuple(run.info.run_id for run in runs)
        self.last_good_epoch = epoch
        logger.info(
            "Early-stop baselines at epoch %s over %d reference run(s): %s",
            epoch,
            len(runs),
            baselines,
        )
        if self.config.mode in (
            EarlyStopMode.align,
            EarlyStopMode.best_to_epoch,
        ):
            self._warn_param_mismatches(runs)
        return True

    def should_stop(
        self, metrics: dict[str, float], epoch: int
    ) -> bool:
        """Fold one epoch's metrics in and report whether to stop.

        Metrics absent from ``metrics`` were not evaluated this epoch and
        neither increment nor reset their patience counter.
        """
        if not self._has_snapshot:
            return False
        for rule in self.config.rules:
            if rule.metric not in metrics:
                continue
            baseline = self._baselines.get(rule.metric)
            if baseline is None:
                continue
            value = metrics[rule.metric]
            if value != value:  # NaN counts as a failure
                failed = True
            else:
                failed = (
                    value < baseline * (1.0 - rule.threshold)
                    if rule.direction == "max"
                    else value > baseline * (1.0 + rule.threshold)
                )
            if failed:
                self._counters[rule.metric] += 1
            else:
                self._counters[rule.metric] = 0
            if self._counters[rule.metric] >= rule.patience:
                self.stopped = True
                self.stop_metric = rule.metric
                self.stop_epoch = epoch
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


def parse_metric_spec(
    spec: str,
    *,
    threshold: float,
    patience: int,
    directions: dict[str, str],
) -> EarlyStopRule:
    """Parse ``name[:t=THRESHOLD[,p=PATIENCE]]`` into a validated rule.

    ``t``/``threshold`` and ``p``/``patience`` are aliases and may appear in
    either order; omitted fields fall back to the ``threshold`` and
    ``patience`` defaults.  Raises ``ValueError`` for a malformed spec or a
    metric with no known direction (an unknown metric must crash before a
    remote job is spawned).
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
    return EarlyStopRule(
        metric=name,
        threshold=parsed_threshold,
        patience=parsed_patience,
        direction=direction,
    )


def build_early_stop_config(
    *,
    specs: list[str],
    threshold: float,
    patience: int,
    parent_ids: list[str],
    run_names: list[str],
    directions: dict[str, str],
    mode: EarlyStopMode = EarlyStopMode.best,
    auto_parent: bool = True,
) -> EarlyStopConfig:
    """Validate every spec and assemble the config; at least one is required."""
    if not specs:
        raise ValueError(
            "--early-stop requires at least one --early-stop"
        )
    parsed: list[EarlyStopRule] = []
    seen: set[str] = set()
    for spec in specs:
        rule = parse_metric_spec(
            spec,
            threshold=threshold,
            patience=patience,
            directions=directions,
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
        mode=mode,
        auto_parent=auto_parent,
    )
