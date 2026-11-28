"""Cross-epoch best-metric tracking (v2.6b test implementation).

Implements plans/legacy/proposals/v2.6-best-metric-logging.md: ``top.<metric>`` and
``top.<metric>-epoch`` run tags, written as a best changes and flushed at
end of fit, plus resume seeding from a prior run's metric history.

The prefix is ``top.`` for tags, not ``best``: the binary classification
tracker already emits names like ``val_best_accuracy`` where ``best`` means
best-over-thresholds within one epoch (MUST-FIX 1).

Direction resolution is an explicit map (AD3), never a guess: a metric whose
name resolves to no direction is excluded from best tracking entirely.
"""

from __future__ import annotations

from typing import Protocol

# Best-so-far state: metric name -> (best value, epoch it was set).
BestState = dict[str, tuple[float, int]]

# Explicit default direction map over the name families the trackers emit
# (AD3). Matched case-sensitively as substrings, most specific first; an
# entry mapped to None is an explicit exclusion.
#   excluded: *_theta (binary tracker's best-over-thresholds companions)
#   lower-is-better: _MAE, _WAPE, _WassersteinDist, entropy, loss,
#                     perplexity
#   higher-is-better: ROC_AUC/roc_auc, PR_AUC, accuracy, F1/f1, recall,
#                     precision, _3sd_capture
# Names with no meaningful direction (e.g. the heteroscadastic tracker's
# learned ``_sigma``) match nothing and are excluded.
_DEFAULT_DIRECTIONS: tuple[tuple[str, str | None], ...] = (
    ("_theta", None),
    ("_MAE", "min"),
    ("_WAPE", "min"),
    ("_WassersteinDist", "min"),
    ("_3sd_capture", "max"),
    ("ROC_AUC", "max"),
    ("roc_auc", "max"),
    ("PR_AUC", "max"),
    ("accuracy", "max"),
    ("_F1", "max"),
    ("_f1", "max"),
    ("recall", "max"),
    ("precision", "max"),
    ("entropy", "min"),
    ("loss", "min"),
    ("perplexity", "min"),
)


def resolve_direction(
    name: str,
    override: dict[str, str] | None = None,
) -> str | None:
    """Resolve a metric name to ``"min"``/``"max"``, or ``None`` to exclude.

    An exact-name entry in ``override`` (the instance config's
    module-level ``_TOP_DIRECTIONS`` mapping) wins over the default map;
    anything unresolvable is excluded rather than guessed.
    """
    if override and name in override:
        return override[name]
    for token, direction in _DEFAULT_DIRECTIONS:
        if token in name:
            return direction
    return None


def update_best(
    state: BestState,
    metrics: dict[str, float],
    epoch: int,
    override: dict[str, str] | None = None,
) -> set[str]:
    """Fold one epoch's reported metrics into ``state`` in place.

    Returns the names whose best changed this epoch (the engine writes the
    ``top.<metric>`` tags for those names only). NaN values are skipped;
    metrics with no resolved direction are never tracked (AD3).
    """
    changed: set[str] = set()
    for name, value in metrics.items():
        direction = resolve_direction(name, override)
        if direction is None or value != value:  # NaN guard
            continue
        current = state.get(name)
        better = current is None or (
            value < current[0] if direction == "min" else value > current[0]
        )
        if better:
            state[name] = (value, epoch)
            changed.add(name)
    return changed


class _MetricClient(Protocol):
    """The slice of ``MlflowClient`` seeding needs (AD4)."""

    def get_run(self, run_id: str): ...

    def get_metric_history(self, run_id: str, key: str): ...


def _best_from_history(
    history: list,
    direction: str,
) -> tuple[float, int] | None:
    """Reduce one metric's history points to (best value, step)."""
    points = [(p.value, p.step) for p in history if p.value == p.value]
    if not points:
        return None
    return min(points) if direction == "min" else max(points)


def seed_best_from_history(
    client: _MetricClient,
    run_id: str,
    override: dict[str, str] | None = None,
) -> BestState:
    """Initialise best-so-far state from a prior run's logged history (AD4).

    Prefers a prior run's own legacy ``top-<metric>`` series when present (so
    resume chains from runs logged before the tags-only change compound),
    falling back to the raw epoch-level metric history. Batch-level metrics
    (``*-batch``) are excluded per AD2; metrics with no resolved direction
    are never tracked.
    """
    state: BestState = {}
    data = client.get_run(run_id).data.metrics

    for name in data:
        if name.startswith("top-") or "-batch" in name:
            continue
        direction = resolve_direction(name, override)
        if direction is None:
            continue
        best = _best_from_history(
            client.get_metric_history(run_id, name), direction
        )
        if best is not None:
            state[name] = best

    for name, value in data.items():
        if not name.startswith("top-") or name.endswith("-step"):
            continue
        metric = name[len("top-") :]
        if resolve_direction(metric, override) is None:
            continue
        step_history = client.get_metric_history(run_id, f"{name}-step")
        epoch = int(step_history[-1].value) if step_history else None
        if epoch is None:
            direction = resolve_direction(metric, override)
            best = (
                _best_from_history(
                    client.get_metric_history(run_id, metric), direction
                )
                if direction is not None
                else None
            )
            if best is None:
                continue
            value, epoch = best
        state[metric] = (float(value), epoch)
    return state
