# Ray Tune backend for the tune app

Status: proposed. Depends on the stability of the existing `TrainJob` pipeline
and the `tune` sweep spec.

## Problem

`neurogen tune` currently renders one temporary config file per grid
combination and launches a child `neurogen train` process with
`subprocess.run` at `src/neurogen/apps/tune.py:352`. The launches are
sequential. A failed launch aborts the whole sweep. There is no queue, no GPU
concurrency limit, and no crash recovery beyond starting the command again and
duplicating finished runs.

Ray Tune already provides the scheduler, placement, retry, and experiment
restore behavior this app needs. The training path does not need a CLI
subprocess. `src/neurogen/training/pipeline/train.py:502` already accepts a
fully specified `TrainJob` and a pre-created MLflow run id. `LocalRuntime`
already runs that pipeline in process at `src/neurogen/runtime/local.py:60`.

## Goal

Keep the `neurogen tune` command and the project-owned sweep spec. Replace the
sequential subprocess loop with a Ray Tune backend.

- One Tune trial runs one `TrainJob`.
- `max_concurrent_trials` controls how many train jobs run at once.
- One job per GPU remains the default placement shape.
- MLflow remains the system of record for metrics, params, tags, artifacts,
  and real checkpoints.
- Tune stores experiment state and small checkpoint pointers only.
- The engine reports epoch metrics and checkpoint pointers to Tune through an
  optional reporter. The engine does not import Ray.
- `--dry-run`, `--samples`, parent runs, and the existing sweep validation keep
  their current behavior.
- A failed trial can resume from its last checkpoint.

## Non-goals

- Replacing the `.py` instance config format with TOML, JSON, or YAML.
- Replacing `SweepSpec`, `grid`, or `render_config`.
- Distributed training. The engine still runs one GPU per trial.
- Running Ray inside the Modal runtime.
- Making Tune's result store the source of truth for metrics.
- Copying full model checkpoints into Tune's result directory.
- Custom HPO algorithms beyond grid search and ASHA in the first release.
- Supporting multiple simultaneous `neurogen tune` sessions in one project.
  The auto-resume feature owns that problem.

## Decisions

### Ray Tune is an optional extra

Add `ray[tune]` under a `tune` optional dependency group. Do not add Ray to the
core dependency list. `import neurogen.cli` must stay free of Ray, torch,
MLflow, and the other heavy imports pinned by
`tests/test_cli_import_weight.py`. All Ray imports stay inside the tune command
body or the trainable module, which is imported lazily.

### The trainable is a function, not a `tune.Trainable` subclass

The current `Engine.fit` runs a complete schedule. A function trainable that
calls `run_train_pipeline` once matches that shape. It also keeps Ray out of
the training core.

A class trainable would require splitting `Engine.fit` into a `step` method and
moving pipeline setup into `setup`. That is a larger refactor and is not needed
for scheduling, checkpoint resume, or ASHA metric reporting.

### MLflow stays authoritative

The trainable reports the same metric dict the engine logs to MLflow. Tune uses
those values for scheduling and early stopping. It does not replace MLflow.
Do not enable Tune's MLflow logger callback. It creates separate MLflow runs and
does not understand the existing parent run tree, `config_override.py`, or
early-stop tags.

### Real checkpoints stay in the artifact store

The Tune checkpoint is a small directory with a `meta.json` pointer:

```json
{
  "schema_version": 1,
  "experiment_id": "123",
  "run_id": "mlflow-run-id",
  "epoch": 20,
  "checkpoint_epoch": 20
}
```

The model, optimizer, scheduler, and RNG state remain in the configured
artifact processor, normally S3 or MLflow. A resumed trial reads the pointer,
builds a `TrainJob` with `load_id` and `load_epoch`, and lets
`run_train_pipeline` load the real checkpoint through `CheckpointRef`.

### Config overrides stay byte-based

`TrainJob.config_override` is already `bytes`. The tune app no longer needs a
temporary config file. The trainable renders the base config bytes with
`render_config` and passes them directly. `config_module` still names the
`sys.modules` key the experiment imports, so the bytes alone are not enough.

The trainable receives either the override dict or a base config reference.
Passing the override dict is preferred because Tune logs trial configs. Avoid
putting raw config source or secrets in `param_space`.

### The old subprocess loop is removed after parity

The first implementation can sit behind `--backend ray` if the extra is not
installed. Once the Ray path passes the tune tests and the import-weight tests,
make it the default and delete the sequential subprocess loop. Keeping two
schedulers means two failure models and two sets of tests.

## Architecture

```text
neurogen tune
  -> load env, experiment ref, base config bytes
  -> load_sweep, validate_sweep, grid
  -> create MLflow parent run and per-combination sub-parents
  -> build Ray param_space from combos
  -> tune.Tuner.fit
       -> module-level trainable(config)
            -> render_config(base_bytes, overrides)
            -> build TrainJob
            -> create or resume the MLflow run
            -> run_train_pipeline(job, epoch_reporter=...)
                 -> Engine.fit
                      -> per-epoch metrics
                      -> engine checkpoint at checkpoint_interval
                      -> epoch_reporter(epoch, metrics, run_id, experiment_id)
                           -> ray.train.report(metrics, checkpoint=pointer)
       -> Tune scheduler, default none
       -> Tune retry or experiment restore
```

## Parameter definition

### Preserve the existing sweep spec

The existing spec already produces a list of override dictionaries.

```python
combos = grid(spec)

param_space = {
    "overrides": tune.grid_search(combos),
}
```

Each element is one dict of config overrides. Tune treats the dict as a single
config value. This preserves the single-grid and staged forms, including the
rule that stages concatenate instead of cross-multiplying.

`--samples N` flattens each combination and sample index into one grid entry,
with the seed offset applied exactly as `apps/tune.py` does today. Do not rely
on `num_samples` alone when each sample needs a different seed.

### Direct search spaces, later

A later release can expose Tune distributions directly:

```python
param_space = {
    "_LR": tune.loguniform(1e-5, 1e-3),
    "_N": tune.choice([16, 32, 64]),
    "seed": tune.randint(0, 10000),
}
```

The trainable treats the config as the override dict and calls
`render_config`. The current validation still applies. Only module-level scalar
literal assignments can be swept. Constructed values and multi-line
assignments remain unsupported.

## CLI surface

Keep the existing flags. Add:

- `--max-concurrent N`, default to the number of available GPU groups, capped
  by the run count.
- `--gpus-per-trial N`, default 1. A value of 0 means CPU-only.
- `--cpus-per-trial N`, default derived from the host CPU count divided by the
  expected concurrency.
- `--tune-storage-uri URI`, default from the new `[tune]` settings table.
- `--tune-name NAME`, default `tune-<experiment>`.
- `--scheduler none|asha`, default `none`.
- `--metric NAME`, `--mode min|max`, `--grace-period N`,
  `--reduction-factor N`, used only with ASHA.
- `--resume`, owned by the auto-resume feature. The first Ray release can
  accept it and fail clearly when no durable state is configured.

`--runtime modal` is rejected by the Ray backend in the first release.
`ModalRuntime.run_train` spawns and returns `status="spawned"` with no metrics,
so Tune cannot rank or stop the trial. A synchronous Modal path is a separate
feature.

`--dry-run` stays Ray-free. It prints the resolved run count and names and
touches nothing.

## Trainable

Create `src/neurogen/training/tune_trainable.py` with a module-level function.
Do not define the trainable as a closure in `apps/tune.py`. Ray must be able to
import it on workers.

```python
def tune_trainable(config: dict) -> dict[str, float]:
    from neurogen.runtime.local import LocalRuntime

    job = build_train_job(
        experiment_spec=config["experiment_spec"],
        project_root=config["project_root"],
        settings_spec=config["settings_spec"],
        overrides=config["overrides"],
        parent_id=config["parent_id"],
        run_name=config["run_name"],
        gpu=config["gpu"],
        progress=False,
        load_id=config.get("load_id", ""),
        load_epoch=config.get("load_epoch"),
    )

    checkpoint = ray.train.get_checkpoint()
    if checkpoint is not None:
        pointer = read_pointer(checkpoint)
        job = replace(
            job,
            run_id=pointer["run_id"],
            load_id=pointer["run_id"],
            load_epoch=pointer["epoch"],
        )

    result = LocalRuntime(job.env).run_train(job)
    return result.metrics
```

The exact builder location is an implementation choice. Extract a shared
`build_train_job` helper from `src/neurogen/apps/train.py` so the CLI and the
trainable resolve experiment refs, config bytes, early-stop config, and
provenance tags the same way. Duplicating that logic in the trainable is how
the two paths drift.

The trainable must set `progress=False`. Rich progress bars from several
workers interleave badly in Tune logs.

`LocalRuntime.run_train` currently always creates a new MLflow run at
`src/neurogen/runtime/local.py:60`. Same-run resume needs one change there.
When `job.run_id` is already set and a `reuse_run_id` flag is true, skip
`create_run` and execute against the stored id. Verify that the run belongs to
the expected experiment before dispatch. The trainable sets
`reuse_run_id=True` only when it read a pointer checkpoint. A fresh trial keeps
the current create-then-dispatch behavior.

## Engine reporting

The engine must not import Ray. Add a small reporter protocol in the training
package.

```python
class EpochReporter(Protocol):
    def on_epoch(
        self,
        *,
        epoch: int,
        metrics: dict[str, float],
        run_id: str,
        experiment_id: str,
        checkpoint_epoch: int | None,
    ) -> None: ...
```

`Engine.fit` calls the reporter after it computes the epoch metrics and after
the checkpoint block has run. The call includes:

- `epoch`, the absolute epoch number.
- `metrics`, the same `{**train_metrics, **val_metrics}` dict used for logging
  and early stopping.
- `run_id` and `experiment_id`, from `fit`.
- `checkpoint_epoch`, set only when `experiment.checkpoints.save` ran for this
  epoch, otherwise `None`.

The reporter writes a Tune checkpoint only when `checkpoint_epoch` is not
`None`. This avoids pointing Tune at a checkpoint that does not exist.

The Tune reporter then calls:

```python
ray.train.report(
    {**metrics, "epoch": epoch},
    checkpoint=pointer_checkpoint,
)
```

Use `time_attr="epoch"` in the scheduler. Do not rely on Tune's automatic
`training_iteration` after a resume, because the trial may start at epoch 21
with only one report in the new attempt. An explicit absolute epoch keeps the
rungs meaningful.

`run_train_pipeline` gains an optional `epoch_reporter` argument and passes it
to `Engine`. The default is `None`, so train and eval behavior is unchanged.

## Checkpoint and resume semantics

The Tune checkpoint is registered through `ray.train.report`. Tune stores it
under `storage_path`. It is a pointer, not the weights.

On a trial retry, Tune passes the latest pointer to `train.get_checkpoint`.
The trainable reads it and sets:

- `job.run_id` to the stored run id, so the resumed run continues the same
  MLflow run.
- `job.load_id` to the same run id.
- `job.load_epoch` to the stored epoch.

`run_train_pipeline` then loads the real checkpoint at
`pipeline/train.py:558-570` and starts at `load_epoch + 1`.

A resumed trial should not repeat initial-only logging. Add a flag or infer
`is_resume = bool(job.load_id and job.run_id == job.load_id)`. When true, skip:

- `model_init_checksum`, because the model now holds resumed weights, not
  initial weights.
- Initial artifact uploads that are already present.
- Initial param logging that would duplicate or overwrite the original values.

The exact skip set is an implementation decision, but the model checksum must
not be recomputed from resumed weights and written as if it were the starting
checksum.

If a fresh MLflow run per attempt is preferred, keep `load_id` as the old run
and create a new run id. The tradeoff is a split metric history. The first
release should pick same-run resume because the pointer already carries the
run id and epoch. That requires the `LocalRuntime.run_train` reuse path above.
Without it, the trainable can still resume training, but the metrics land in a
new MLflow run and the pointer's run id becomes a load reference rather than the
current run.

## Early stopping

The existing engine early stopper remains the default. Pass the same
`EarlyStopConfig` into `TrainJob`. Tune uses `scheduler=None`. This gets
parallel scheduling and crash resume without changing stopping behavior.

ASHA is opt-in. When `--scheduler asha` is set:

- Report epoch metrics through the Tune reporter.
- Set `metric` to a key that exists at every reported epoch, normally
  `val_loss`.
- Require `eval_interval=1` for the swept experiment, or report only on
  evaluation epochs and accept uneven rungs.
- Reject a simultaneous engine early stopper. Two independent stopping rules
  make the run outcome hard to explain.

ASHA config:

```python
ASHAScheduler(
    metric=metric,
    mode=mode,
    grace_period=grace_period,
    reduction_factor=reduction_factor,
    max_t=experiment_epochs,
    time_attr="epoch",
)
```

## Parent MLflow run tree

Create the tune parent run before `Tuner.fit`. Create one sub-parent per
combination when `--samples` is greater than 1, matching the current tree.
Pass the parent id into each trial config. The trainable creates the trial's
child run with that parent id.

Tune trial names should carry the combination name and sample suffix. Keep
`combination_name` as the naming source. Do not build a second naming scheme.

## Implementation phases

### Phase 1: scheduling only

- Add the optional `ray[tune]` dependency and the tune settings table.
- Extract `build_train_job` from the train app.
- Add `tune_trainable`.
- Replace the subprocess loop with `Tuner.fit`.
- Keep the engine early stopper and `scheduler=None`.
- Keep `--dry-run` Ray-free.
- Add tests for param space, combo mapping, parent ids, concurrency defaults,
  and no-Ray error messages.

Acceptance: a four-combination sweep on two GPUs runs two at a time, creates
the same MLflow run tree as before, and finishes without a subprocess.

### Phase 2: reporting and resume

- Add the `EpochReporter` protocol.
- Add optional `epoch_reporter` plumbing to `run_train_pipeline` and `Engine`.
- Add the Tune pointer checkpoint and resume path.
- Add `FailureConfig(max_failures=N)`.
- Add `Tuner.restore` support behind `--resume`.
- Add tests for pointer round trip, same-run resume, skip of initial-only
  logging, and checkpoint interval alignment.

Acceptance: kill a worker mid-trial, restart the Tune experiment, and the trial
resumes from its last engine checkpoint without repeating completed epochs.

### Phase 3: ASHA

- Add the scheduler flags.
- Add mutual exclusion with the engine early stopper.
- Add tests for metric presence, `time_attr="epoch"`, and the ASHA stop path.
- Update docs and release notes.

Acceptance: a deliberately bad learning rate is stopped at the first ASHA rung
while good trials continue.

### Phase 4: remove the old backend

- Delete the temporary config file creation, `_passthrough`, the subprocess
  environment setup, and the sequential launch loop.
- Update `docs/apps.md`, `docs/training.md`, `README.md`, and the changelog.
- Keep the `--config` source resolver because it still serves manual `train`
  runs and remote base configs.

## Test plan

- `tests/test_tune_ray.py` for param space, combo mapping, parent ids, resource
  defaults, scheduler selection, and no-Ray errors.
- `tests/test_tune_trainable.py` for `TrainJob` construction, config byte
  rendering, pointer read and write, and same-run resume.
- `tests/test_engine_tune_reporting.py` for reporter calls, checkpoint flag,
  missing metrics, and engine behavior when no reporter is set.
- `tests/test_tune_app.py` keeps the dry-run, spec validation, parent tags, and
  seed-offset tests. Subprocess launch tests move to the trainable tests.
- `tests/test_cli_import_weight.py` gains a probe that importing
  `neurogen.apps.tune` and `neurogen.cli` does not import Ray.
- A slow integration test runs two one-epoch trials on CPU with a fake
  checkpoint processor.

## Risks

- Ray wheel support for Python 3.13 may lag. The project supports 3.12 and
  3.13. Verify the wheel before pinning, or constrain the tune extra to 3.12
  initially.
- MLflow with SQLite will lock under concurrent trial writes. Use an HTTP
  tracking server for real multi-GPU sweeps. Add a startup warning when the
  tracking URI is `sqlite://`.
- `torch.compile(max-autotune)` and auto batch probing run per trial. Short
  sweeps spend most of their time warming up. Sweeps should force
  `--compile ""` or account for warmup in scheduler settings.
- ASHA compares `training_iteration` by default. A resumed trial can have a
  mismatched counter. Use absolute `epoch` as `time_attr`.
- Tune's restore expects the same trainable code and Ray version. Store a code
  version in the experiment manifest and fail clearly on mismatch.
- Tune's result store and MLflow both hold metrics. Keep MLflow authoritative
  and do not use Tune's MLflow logger.
- The old design explicitly rejected in-process launches and any scheduler in
  `plans/legacy/proposals/v2.6-tune-app-grid-sweep.md`. This plan reverses those
  decisions. Update that record in the release note rather than leaving two
  contradictory designs.

## Open questions

1. Should the first release default `--scheduler asha` or keep it opt-in?
   Recommendation: opt-in until the epoch metric is proven for every swept
   experiment.
2. Should a resumed Tune trial reuse the same MLflow run or create a child run?
   Recommendation: same run, with initial-only logging skipped.
3. Should Tune's `storage_path` default to the artifact S3 bucket or require an
   explicit `[tune].storage_uri`? Recommendation: explicit, because Tune's
   state has different retention and access needs than run artifacts.
4. Which Ray version is pinned? Recommendation: pin the newest version that
   has a wheel for the supported Python range and passes the import-weight
   probe.
