# Training internals

`src/neurogen/training/` owns everything that happens inside a run: the epoch loop,
strategies, losses, optimizers, schedulers, metric trackers, and checkpointing.
The CLI apps build a `TrainJob`/`EvalJob` and hand it to the runtime; this page
explains what the pipelines call into.

## The Engine (`engine.py`)

The Engine is the only place with an epoch or batch loop. It takes an
`Experiment`, a `RunContext`, and three Rich progress bars (epochs, train
examples, eval examples) passed as `progress`. The bars are optional: pass
`progress=None` to run headless (no TTY), which remote execution uses.
Every `add_task`, `reset`, and `advance` call is guarded behind that `None`
check, so the loop behaves identically either way.

`fit(start_epoch, run_id)` runs this per epoch, in order:

1. Log current LRs to MLflow
2. `train_epoch()` - tell an epoch-aware dataset which virtual epoch it is
   (`Dataset.set_epoch`), then iterate `experiment.train_loader`, calling
   `strategy.training_step(batch)` per batch
3. `strategy.scheduler_step()`
4. Checkpoint every `experiment.checkpoint_interval` epochs: model + optimizer +
   scheduler state dicts plus the main-process RNG state (`torch` CPU/CUDA,
   python `random`, numpy) go to `experiment.checkpoints.save(state, run_id)`
5. Eval every `experiment.eval_interval` epochs via `eval_epoch()`
6. Compute `train_*` metrics, call `tracker.report()`, log the returned dict to
   MLflow, then `tracker.clear()`

It returns the final epoch's reported metrics dict (`None` when no epochs ran),
which the train pipeline forwards into its `RunResult`.

`eval_epoch(loader=None)` calls `strategy.showcase(dataset=..., epoch=...)`
once at the start of the pass, then runs `strategy.validation_step` over a
loader (the val loader by default) and computes `val_*` metrics. The eval app
reuses it with windowed loaders.

Progress totals come from the sampler when one exists, otherwise the dataset.
In headless mode the rich table render is skipped too: `tracker.report()`
takes `progress_bar=None` and returns the aggregated metrics dict without
drawing a table.

## Train/eval pipelines (`pipeline/`)

`src/neurogen/training/pipeline/` holds frozen job dataclasses and plain runner
functions that execute a full train or eval schedule:

- `TrainJob` / `run_train_pipeline(job, progress=None)`: writes the job's raw
  experiment-file bytes to a temp file, builds a `RunContext`, loads the
  experiment from that path, handles compile and checkpoint resume, then runs
  `Engine.fit` inside the pre-created MLflow run (`job.run_id`). The runtime
  wrapper owns creating that run client-side and stamping the id onto the job.
- `EvalJob` / `run_eval_pipeline(job, progress=None)`: downloads the training
  run's experiment file and checkpoint through `MlflowCheckpointProcessor`
  (failing fast with "No experiment file found" when missing), rebuilds the
  sliding-window loaders, and logs per-window metrics plus prediction exports
  as `exports/<year>` MLflow artifacts on the eval run.

Both functions are identical on every execution venue; machine-level settings
arrive only via the `Env` on the job. Dispatch is owned by the `Runtime`
backends: `LocalRuntime` creates the MLflow run client-side and runs the
pipeline in-process; `ModalRuntime` (`--runtime modal`) maps the `Env` onto
Modal volumes and spawns a headless `ModalTrainingGPU` container running the
same pipeline, returning a `RunResult(status="spawned")` plus the Modal
FunctionCall id for follow-up. The CLI apps stay thin parse-and-delegate
layers.

Shared helpers live in `pipeline/_common.py`: `experiment_file` (temp-file
context manager for experiment bytes), `build_run_context` (device selection
stays inside the venue, jobs never carry one), and `model_source_file`
(resolves a model's source file through the imported module rather than a
project-root marker).

## Cross-runtime resume and staged data

MLflow artifacts are the canonical checkpoint store. A checkpoint saved on
Modal resumes locally and vice versa with no new code paths: the same
`MlflowCheckpointProcessor` uploads on save (`artifact_loc` is in-container
scratch on the checkpoint volume) and downloads on load. Resume with
`--load-id <run> --load-epoch <n>` from either venue.

### Deterministic resume

A resume continues the original run's random streams instead of restarting from
the experiment seed:

- The checkpoint carries the main-process RNG state (`checkpointing/rng.py`),
  captured at save time and restored by `run_train_pipeline` before
  `Engine.fit`. This reproduces sampler index order and model dropout.
- Each loader gets a dedicated `torch.Generator`, so the multiprocessing
  `_base_seed` draw never touches the global RNG. Without it, resume would
  build a fresh iterator and shift the sampler stream by one draw.
- DataLoader worker RNG is deliberately not captured. The only worker-side
  randomness in this tree is the `truncate_method="random"` offset, which
  `TextSequenceDataset` derives deterministically from
  `(trunc_seed, epoch, sample index)`. The engine calls `Dataset.set_epoch`
  before each epoch, and the dataset reads the value from a shared
  `multiprocessing.Value` the persistent workers inherit.

`Checkpoint.rng` is optional and defaults to `None`, so checkpoints written
before this field still load; such a resume restarts sampling from the base
seed.

The builtin experiments keep persistent workers so the per-worker RNG advances
across virtual epochs instead of being reseeded each epoch. The shared epoch
value makes truncation resume-exact without capturing per-worker RNG state.

A missing staged dataset fails fast when the dataset is constructed:
`assert_dataset_present` (in `data/datasets/presence.py`) resolves the source
and raises `FileNotFoundError` naming the resolved path instead of letting an
empty Modal volume surface as an opaque polars scan error deep in training.
Produce the dataset with `neurogen preprocess --runtime modal` before training on
Modal.

## Strategies (`strategies/`)

A strategy owns device placement, the per-batch step, and optimizer/scheduler
construction. The contract is the `Strategy` protocol in `base.py`
(Lightning-compatible hook names): `configure_optimizers`, `start_epoch`,
`move_to_device`, `training_step`, `validation_step`, `showcase`,
`scheduler_step`, `load_optimizer_state`.

- **`StrategyConfig`** - Pydantic model with `extra="forbid"` declaring what every
  strategy gets: model, loss_fn, tracker, optimizer spec, scheduler spec, CUDA
  stream, device, `examples_per_epoch`, `accumulation_steps` (default 1),
  `showcase`, and `numerics` (`NumericsConfig`: compute dtype, optional fp32
  precision and reduced-precision reduction flags, and the autocast policy).
  Runtime values like device are injected; experiment-relevant values come from
  the experiment module.
- **`BaseStrategy`** - shared machinery: applies the experiment's `NumericsConfig`
  (skipping unset precision fields so torch's defaults stay in place), exposes
  `numerics_context()` for strategies to wrap their forward+loss, builds the
  optimizer/scheduler from specs, resets per-epoch counters in `start_epoch`,
  moves nested batch objects to device non-blocking, and restores
  optimizer/scheduler state on resume (accepting live objects or raw state dicts).
- **`ClassificationStrategy`** - the concrete binary-classification strategy.
  Batch layout protocol: `(id, x, y, mask, weight)` tensors; model output must
  expose `.logits` and `.probs`.

Its training step does: stash targets in the tracker, move batch to device under
the CUDA stream, forward, compute loss, divide by `accumulation_steps`, backward,
and take an optimizer step every `accumulation_steps` batches (or at the last
partial step of the epoch). The forward and loss run inside
`numerics_context()`, so autocast is explicitly disabled unless the run enables
it. Loss and detached logits/probs go into the tracker; per-batch loss is also
logged as `train_loss-batch`. Validation steps run under `torch.no_grad()` and
the same numerics context, with `val_*` prefixes.

### The `showcase` hook

`eval_epoch` calls `strategy.showcase(dataset=..., epoch=...)` once at the
start of every evaluation pass, before any `validation_step`. It is the escape
hatch for heavy, qualitative eval artifacts that do not belong in the scalar
`val_*` metrics: a generated-text comparison panel, a confusion matrix, a
dump of misclassified examples, top-k retrieval hits, and so on.

The convention, which the engine relies on:

- **Name and signature**: keep the method `showcase` and
  `showcase(*, dataset, epoch=None)`, so the engine can call it on any strategy
  without type-specific wiring. The default `BaseStrategy.showcase` is a no-op,
  so a strategy opts in simply by overriding it.
- **Timing**: once per eval pass, before the example loop. The hook reads the
  model and `dataset` directly; it never consumes validation outputs, so it
  sees the same model state it would at the end of the pass.
- **Ownership**: the strategy owns the artifact's format, filename, and
  destination, plus its own failure handling. The engine calls the hook
  unconditionally, so it must not raise (a showcase failure must never fail
  the run); write to the active MLflow run when one exists and fall back to a
  log line when not.
- **Epoch**: `epoch` is the eval step, which lets a strategy emit one artifact
  per window instead of overwriting a single file.
- **Config**: `StrategyConfig.showcase` carries optional per-strategy settings
  (`ShowcaseConfig` for the text strategy). A strategy decides whether those
  settings apply to it; the engine never interprets them.

`TextSequenceStrategy.showcase` is the reference implementation: it copies the
dataset with `with_config(pad=False, truncate=False)`, samples a deterministic
panel, runs the model, and renders original-vs-generated HTML. A classification
or retrieval strategy can follow the same shape without touching the engine.

New task types mean new strategies: implement `BaseStrategy` for the batch/model
protocol you need, following `classification.py`.

## Optimizers and schedulers

Optimizer and scheduler choices are dataclass specs rather than live objects so
experiments can declare them declaratively:

- `optimizers/specs.py` - `OptimizerSpec` protocol plus `AdamWSpec(lr, weight_decay)`
- `schedulers.py` - `LRSchedulerSpec` protocol plus two warmup+cosine specs:
  - `WarmupCosineSpec(milestones, warmup_start_factor, eta_min, interval)` -
    linear warmup over `milestones[0]`, then `CosineAnnealingWarmRestarts` with
    `T_0 = interval - milestones[0]`. `interval` is the scheduler's own cycle
    length and is independent of the experiment's `epochs`.
  - `WarmupCosineAnnealingSpec(milestones, warmup_start_factor, eta_min, epochs)` -
    same warmup, then a smooth `CosineAnnealingLR` decay to `eta_min` over the
    remaining `epochs`.

Both filter milestones below 1 (legacy behaviour), reject a milestone sum equal
to their horizon (`interval` and `epochs` respectively), and compose phases with
`SequentialLR`. Schedulers step once per epoch, not per batch.

## Losses (`losses/`)

All loss modules are `nn.Module`s taking `(model_output, batch)`:

| Class | Task |
|---|---|
| `CrossEntropyLoss` | multiclass |
| `BinaryCrossEntropyLoss` | binary classification |
| `MAE`, `MAE_Var` | regression / heteroscedastic regression |
| `WassersteinLoss`, `WassersteinSigmaLoss` | distribution-aware ordinal targets |
| `WassersteinCrossEntropyLoss`, `WassersteinEntropyLoss` | Wasserstein-distance CE variants |

`norm_entropy_loss` (in `entropy.py`) is used internally by trackers to convert
probability distributions into scalar entropy scores. The `__init__.py` export
block is generated by `src/neurogen/utils/build_helper.py`; don't edit it
by hand.

## Metric trackers (`tracking/`)

Trackers accumulate raw outputs on CPU during steps, then compute task metrics
at report time. The base `MetricTracker` stores named tensors, supports
weighted metrics, prints a Rich results table, optionally exports stores to disk
(`export`, `export_loc`, used by eval), and clears between epochs.

Subclasses declare which stores they consume via `store_names` and override
`calc_metrics`:

| Tracker | For |
|---|---|
| `BinaryClassificationTracker` | binary tasks: ROC/PR curves, thresholded metrics |
| `ClassificationTracker` | multiclass |
| `OrdinalRegressionTracker` | ordinal citation bands |
| `HeteroscedasticRegressionTracker` | mean/variance regression heads |
| `RegressionTracker` | plain regression |

Supporting modules: `plot_funcs.py` (curve plots), `calc_metrics.py`,
`log_lrs.py` / `log_params.py` (MLflow logging helpers).

## Early stopping

The engine owns the stopper (`callbacks/early_stop.py`); the `train` CLI
configures it and `tune` forwards the same flags to every launch. Stopping is
declared on the command line, not in the experiment config.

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

### Reference baselines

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

The stop decision runs before checkpointing (epoch order: train -> scheduler
step -> eval -> metric report -> early-stop check -> checkpoint), so the
stopping epoch leaves no checkpoint for that epoch.

### What the run records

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

### Direction resolution

Each watched metric must resolve to `min` or `max` before the run is spawned.
An exact-name entry in the instance config's module-level `_TOP_DIRECTIONS`
mapping wins; otherwise the default direction map in `tracking/best_metrics.py`
matches name substrings (for example, `_MAE`/`_WAPE`/`loss`/`entropy`/`perplexity`
are min; accuracy/F1/ROC_AUC/recall/precision/`_3sd_capture` are max). An unresolved
metric fails `--early-stop` validation with a parameter error, before any
remote job is dispatched.

### NaN detection is not a callback

Each training strategy checks `math.isfinite(loss_cpu_item)` on the loss it
already materialises for logging, so the check adds no extra device sync, and a
non-finite loss raises `RuntimeError("Loss is NaN, training collapsed")`. The
check runs immediately after `backward` and before the accumulation-boundary
`optimizer.step()`/`zero_grad()`, so a poisoned update is never applied and the
accumulated gradients are still attached to the parameters while the
diagnostics run.

Before raising, the strategy emits a report through
`training.diagnostics.NaNInspector`:

- **Weights and accumulated gradients** (`p.grad`) are always probed, at no
  cost on the hot path: they are read from `named_parameters()` only once a
  non-finite loss is detected. The report lists every parameter/module with its
  NaN/Inf counts, sum, and absmax, non-finite rows first, so the module that
  first diverged is visible.
- **Activations** are opt-in. `--diagnose-nan` (carried on
  `TrainJob.diagnose_nan`, handed to `StrategyConfig.nan_diagnostics`) installs a
  forward hook on every named submodule; each hook keeps 0-dim summary tensors on the
  device and never calls `.item()`, so capture adds no host sync to the step,
  only the per-step forward-hook reductions. The model's `forward` is wrapped
  so the capture clears and the execution index restarts at the start of each
  pass; strategies call `model.forward(...)` directly, which a root
  `register_forward_pre_hook` would not catch, so the capture holds only the
  most recent forward. Because module hooks force graph
  breaks under `torch.compile`, a diagnostics run is forced uncompiled.

The rendered report opens with a high-level summary that rolls the probes up
to the highest-level module names (`encoder_cycles`, `decoder_cycles`,
`gen_layers`, ...), listing each group's non-finite counts, its worst status,
and its earliest non-finite probe. Activation rows carry an execution index, so
repeated invocations of the same module (the decoder runs twice per forward)
are distinguishable. The report is logged at ERROR level, written to
`logs/nan_report_<utc>.txt` locally, and uploaded to the active MLflow run as
`diagnostics/nan_report_step<step>_<utc>.txt`. A weights-and-gradients-only
report is suffixed `-approx` in both sinks
(`logs/nan_report_<utc>-approx.txt`); that covers capture turned off and, since
some submodules are reached only through `forward()`, capture enabled with no
recorded activation. The upload is what makes the report
survive an ephemeral venue such as a Modal container, where the container
filesystem is discarded. All three sinks are best effort: a missing run or a
write/upload failure is logged and never masks the original error.

## Adding a component

1. New loss: add `src/neurogen/training/losses/<name>.py`, then regenerate exports with
   the build helper.
2. New tracker: subclass `MetricTracker`, set `store_names`, override
   `calc_metrics`.
3. New strategy/task type: subclass `BaseStrategy`, define the batch and output
   protocols, implement the two step methods.
4. Wire all three from an experiment module in `src/neurogen/experiments/`;
   nothing in the Engine needs to change.
