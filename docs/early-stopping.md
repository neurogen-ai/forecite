# Early stopping

_The engine-owned stopper. See [training.md](training.md) for the Engine loop,
strategies, and trackers._

The engine owns the stopper. The `train` CLI configures it and `tune` forwards
the same flags to every launch. Stopping is declared on the command line, not
in the experiment config.

Code: src/neurogen/training/callbacks/early_stop.py

`--early-stop <spec>` is repeatable and both enables early stopping and names
the watched metric. The spec grammar is
`name[:t=THRESHOLD[,p=PATIENCE][,m=MODE[:SELECTOR]]]`; `t=`/`threshold=`,
`p=`/`patience=`, and `m=`/`mode=` are aliases and may appear in either order.
A spec may omit any field and inherit the global `--early-stop-threshold`
(default 0.05), `--early-stop-patience` (default 5, minimum 1), and
`--early-stop-mode` with its selector. The old positional
`name:threshold:patience` form is not accepted. At least one `--early-stop` is
required to turn the stopper on; `--early-stop-mode`, `--early-stop-parent-id`,
`--early-stop-run-name`, and `--no-early-stop-auto-parent` are rejected without
it.

Each watched metric carries its own mode. A spec's `m=` sets that metric's mode
and selector; a spec without `m=` inherits the global `--early-stop-mode` mode
and its selector together. The pair is all-or-nothing: a metric never takes its
own mode with the global selector. The modes are described under
[Reference baselines](#reference-baselines). For example:

```
--early-stop val_MAE:p=2,t=0.03,m=align_to_best:val_loss
--early-stop val_loss:p=5,t=0.05
--early-stop-mode all_any_epoch
```

Here `val_MAE` follows the single reference run selected by `val_loss`, while
`val_loss` keeps the global `all_any_epoch` default.

Thresholds are relative. A maximised (`max`) metric fails an epoch when
`value < best * (1 - threshold)`; a minimised (`min`) metric fails when
`value > best * (1 + threshold)`; a NaN value counts as a failure. A
metric stops the run after `patience` consecutive failed evaluations; a passing
evaluation resets its counter, and a metric absent from an epoch's report
neither increments nor resets it.

The counter is recomputed each epoch from the observed history. Every
evaluation is re-judged against the baseline the current reference data
samples for its own epoch, so a concurrent reference run that revises a past
MLflow point re-judges that past evaluation. For `all_any_epoch` the sampled
baseline is the global best across every step, so a tighter one can stop the
run at once; for the epoch-bounded modes (`all_to_epoch`, `all_at_epoch`,
`align_to_best`, `align_to_best_at_epoch`) the baseline for epoch E only draws
on reference points at or before E, so a reference that merely improves at a
later step does not retroactively fail earlier epochs. A baseline that loosens
recomputes to a smaller trailing count the same way. A previously observed
epoch whose freshly sampled baseline is `None` is treated as passing and
breaks the trailing streak; a successful search never ends a run merely
because a reference point went missing.

Every successful refresh traces baseline changes at INFO: the stopper logs
when the current-epoch baseline moves or any previously observed epoch's
baseline is revised, independently of whether the run stops, so asynchronous
reference updates that alter early stopping stay visible. A stop is tagged
`baseline_moved` when the firing rule has revised past epochs this refresh,
and `threshold` otherwise.

Every active rule also logs one INFO line per epoch: the current value, the
absolute cutoff the metric is compared against, the reference value before the
threshold calculation, the rule's direction, the pass or fail verdict, and the
trailing failure count out of patience.

## Reference baselines

Baselines are built from other MLflow runs in the same experiment.
`--early-stop-parent-id` and `--early-stop-run-name` are OR-combined: MLflow's
run-search grammar is AND-only, so the stopper issues one query per predicate
and merges the results by run id. `--early-stop-auto-parent` (default on)
appends the current run's `mlflow.parentRunId` to the parent-id set when the run
has one. With no parent ids and no run names, the stopper compares against
every other run in the experiment and warns once at launch; that scope is a
fallback, not a recommendation.

`--early-stop-mode` is the default for specs without `m=`; each metric's
effective mode picks how its baseline is sampled:

- `all_any_epoch` (default): the best value across every logged step of every
  reference run, read from `get_metric_history`, including steps past the
  current epoch. A run whose history read succeeds but holds no points for a
  metric falls back to its latest `data.metrics` snapshot; a run whose history
  read fails is skipped for that metric only.
- `all_to_epoch`: the best value among reference points at or before the
  current epoch E (`step <= E`). Points beyond E are excluded even when they
  are better, and a run whose history has no qualifying point contributes
  nothing. There is no snapshot fallback in this mode, because the snapshot
  may reflect a step after E.
- `all_at_epoch`: the best value among reference points at the same step E as
  the current epoch. A reference with no point at E contributes nothing.
- `align_to_best:<metric>`: first pick the single reference run whose best
  value of `<metric>` over any epoch is best in that metric's direction, then
  use the `all_to_epoch` rule against that one run (`step <= E`).
- `align_to_best_at_epoch:<metric>`: the same single-run selection, then the
  `all_at_epoch` rule (`step == E`).

The selector metric for the `align_to_best` modes must resolve to a known
`min`/`max` direction, watched or not. Selection reads metric history only,
with no snapshot fallback, breaks ties on run id ascending, and is
re-evaluated every epoch, so the selected run can move as sibling runs keep
training; the selected run is logged each epoch and whenever it changes. Rules
that share a selector share the selection, so they follow the same run. Rules
with different selectors select different runs and warn once at launch. In
all four epoch-bounded modes, the rule is inert for the epoch when no
reference has a qualifying point (no counter change, no stop), and the mode
warns when a reference run's comparability params (`examples_per_epoch`,
`EPOCHS`, `_EPOCHS`, `epochs`) differ from the current run's.

Baselines are cached at launch and refreshed once per epoch; a failed refresh
keeps the previous reference view and all cached baselines for every mode, and
never stops a run by itself. When no cache was ever retrieved the engine
treats the reference data as unavailable and ends the run. Each successful
refresh also reads the current run's own logged metric history for watched
metrics and merges any epoch this process has not seen, so a resumed run
re-judges epochs it logged before `start_epoch`; the epoch under evaluation is
excluded, in-memory values win, and epochs with no sampled baseline are
skipped.

Checkpointing runs before the eval pass (epoch order: train -> scheduler step
-> checkpoint -> train report -> eval -> val report -> early-stop check), so an
interval epoch is saved even when the eval pass fails or the early-stop check
ends the run at that epoch. The stopping epoch is checkpointed; a resume starts
at the next epoch.

## What the run records

`_log_early_stop_params` logs the resolved policy as MLflow params:
`early_stop.<metric>.threshold`, `.patience`, `.direction`, and `.mode`, plus
`early_stop.default_mode`, `early_stop.auto_parent`, and
`early_stop.reference_scope` (`filtered` when a reference predicate exists,
else `all_runs`); `early_stop.parent_ids` and `early_stop.run_names` are logged
only when those sets are non-empty. Selector metrics and selected runs are not
logged as params, because they do not apply to every mode. At launch the
pipeline also sets the
`early_stop.reference_scope` tag. When the run stops, the pipeline sets the
`stopped_early` tag. For a stop that names a metric it also sets `early_stop.metric` and
`early_stop.stop_epoch`; `early_stop.reason` is set to `threshold`,
`baseline_moved`, or `reference_unavailable` depending on why the run stopped.
The stop epoch is also logged as the `early_stop.stop_epoch` metric.

## Direction resolution

Each watched metric must resolve to `min` or `max` before the run is spawned.
An exact-name entry in the instance config's module-level `_TOP_DIRECTIONS`
mapping wins. Otherwise the default direction map matches name substrings. For
example, `_MAE`/`_WAPE`/`loss`/`entropy`/`perplexity` are min, and
accuracy/F1/ROC_AUC/recall/precision/`_3sd_capture` are max. An unresolved
metric fails `--early-stop` validation with a parameter error, before any
remote job is dispatched.

Code: src/neurogen/training/tracking/best_metrics.py

