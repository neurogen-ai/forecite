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

Thresholds are relative for every metric: a maximised metric fails when
``value < best * (1 - threshold)``, a minimised metric when
``value > best * (1 + threshold)``.  Tiny-valued metrics need a larger
threshold to be meaningful.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from logging import getLogger
from typing import Protocol

from training.tracking.best_metrics import resolve_direction
from utils.logging import setup_logger

logger = getLogger(__name__)
_ = setup_logger(logger)

DEFAULT_THRESHOLD = 0.05
DEFAULT_PATIENCE = 5
DEFAULT_MAX_REFERENCE_RUNS = 200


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

    @property
    def enabled(self) -> bool:
        return bool(self.rules)


class _SearchClient(Protocol):
    """The slice of ``MlflowClient`` the stopper needs."""

    def search_runs(
        self,
        *,
        experiment_ids: list[str],
        filter_string: str = "",
        max_results: int = DEFAULT_MAX_REFERENCE_RUNS,
    ) -> list: ...


def _quote(value: str) -> str:
    """Escape a string literal for an MLflow filter expression."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


class EarlyStopper:
    """Per-epoch reference-metric watcher owned by the training engine."""

    def __init__(
        self,
        *,
        config: EarlyStopConfig,
        client: _SearchClient,
        experiment_id: str,
        current_run_id: str,
    ) -> None:
        self.config = config
        self._client = client
        self._experiment_id = experiment_id
        self._current_run_id = current_run_id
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
            logger.warning(
                "Early-stop reference refresh failed at epoch %s; keeping "
                "cached baselines",
                epoch,
            )
            return True

        baselines: dict[str, float] = {}
        for rule in self.config.rules:
            values = [
                float(run.data.metrics[rule.metric])
                for run in runs
                if rule.metric in getattr(run.data, "metrics", {})
                and run.data.metrics[rule.metric]
                == run.data.metrics[rule.metric]
            ]
            if not values:
                logger.warning(
                    "Early-stop metric %r is absent from all %d reference "
                    "run(s) at epoch %s",
                    rule.metric,
                    len(runs),
                    epoch,
                )
                continue
            baselines[rule.metric] = (
                max(values) if rule.direction == "max" else min(values)
            )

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
    """Parse ``name[:threshold[:patience]]`` into a validated rule.

    Raises ``ValueError`` for a malformed spec or a metric with no known
    direction (an unknown metric must crash before a remote job is spawned).
    """
    parts = spec.split(":")
    if len(parts) > 3:
        raise ValueError(
            f"Invalid early-stop metric {spec!r}: expected "
            "name[:threshold[:patience]]"
        )
    name = parts[0].strip()
    if not name:
        raise ValueError("Early-stop metric requires a name")

    parsed_threshold = threshold
    if len(parts) > 1 and parts[1].strip():
        try:
            parsed_threshold = float(parts[1])
        except ValueError as exc:
            raise ValueError(
                f"Invalid threshold in early-stop metric {spec!r}"
            ) from exc

    parsed_patience = patience
    if len(parts) > 2 and parts[2].strip():
        try:
            parsed_patience = int(parts[2])
        except ValueError as exc:
            raise ValueError(
                f"Invalid patience in early-stop metric {spec!r}"
            ) from exc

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
) -> EarlyStopConfig:
    """Validate every spec and assemble the config; at least one is required."""
    if not specs:
        raise ValueError(
            "--early-stop requires at least one --early-stop-metric"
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
    )
