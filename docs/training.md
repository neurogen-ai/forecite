# Training internals

`training/` owns everything that happens inside a run: the epoch loop,
strategies, losses, optimizers, schedulers, metric trackers, and checkpointing.
The CLI apps build a `TrainJob`/`EvalJob` and hand it to the runtime. This page
explains what the pipelines call into.

Code: src/neurogen/training/

## The Engine

The Engine is the only place with an epoch or batch loop. It takes an
`Experiment`, a `RunContext`, and three Rich progress bars (epochs, train
examples, eval examples) passed as `progress`. The bars are optional: pass
`progress=None` to run headless (no TTY), which remote execution uses.
Every `add_task`, `reset`, and `advance` call is guarded behind that `None`
check, so the loop behaves identically either way.

`fit(start_epoch, run_id)` seeds the epoch progress bar at `start_epoch - 1`
(its total is `experiment.epochs`, so it reports absolute epochs completed),
then runs this per epoch, in order:

1. Log current LRs to MLflow
2. `train_epoch()` - tell an epoch-aware dataset which virtual epoch it is
   (`Dataset.set_epoch`), then iterate `experiment.train_loader`, calling
   `strategy.training_step(batch)` per batch. The batch loop is timed and
   `train_examples_per_second` is logged directly to MLflow at the epoch step
3. `strategy.scheduler_step()`
4. Checkpoint every `experiment.checkpoint_interval` epochs: model + optimizer +
   scheduler state dicts plus the main-process RNG state (`torch` CPU/CUDA,
   python `random`, numpy) go to `experiment.checkpoints.save(state, run_id)`
5. Compute `train_*` metrics, call `tracker.report()`, log the returned dict to
   MLflow, then `tracker.clear()`
6. Eval every `experiment.eval_interval` epochs via `eval_epoch()`, report the
   `val_*` metrics, log them, then `tracker.clear()`
7. Update the `top.*` best tags from the union of the epoch's train and val
   metrics, then run the early-stop check on the same dict

The loop is `range(start_epoch, experiment.epochs + 1)`: `experiment.epochs`
is the absolute final epoch, and `start_epoch` is inclusive. A fresh run starts
at 1, so `epochs` is also the total. A resume must set `epochs` to the final
target, not the number of epochs left to run. Checkpoint and eval intervals are
checked against the absolute epoch (`epoch % interval == 0`), so they keep the
original schedule's phase rather than restarting the interval at resume.

The `train_examples_per_second` timer starts after the loader iterator is
created and its first batch is fetched, so epoch 1 does not include DataLoader
worker startup. It stops after the last training step and a device sync, before
`flush_metrics()`, reporting, checkpointing, or eval. Throughput is calculated
as the training sampler length divided by the timed batch-loop seconds. It is
not derived from `len(train_loader)` and does not use batch size. Experiments
keep batches aligned with the sampler, including virtual epochs. The metric is
performance data, so it is logged beside the tracker's metrics rather than
added to the reported/early-stop dict (or `top.*` best tags).

It returns the final epoch's reported metrics, or `None` when no epochs ran.
That dict is the union of the epoch's train and val reports, and the train
pipeline forwards it into its `RunResult`.

`eval_epoch(loader=None)` calls `strategy.showcase(dataset=..., epoch=...)`
once at the start of the pass, then runs `strategy.validation_step` over a
loader (the val loader by default) and computes `val_*` metrics. The eval app
reuses it with windowed loaders.

Progress totals come from the sampler when one exists, otherwise the dataset.
In headless mode the rich table render is skipped too: `tracker.report()`
takes `progress_bar=None` and returns the aggregated metrics dict without
drawing a table.

Code: src/neurogen/training/engine.py

## Train/eval pipelines

`pipeline/` holds frozen job dataclasses and plain runner functions that
execute a full train or eval schedule:

- `TrainJob` / `run_train_pipeline(job, progress=None)`: writes the job's raw
  experiment-file bytes to a temp file and builds a `RunContext`. It loads the
  experiment from that path, handles compile and checkpoint resume, then runs
  `Engine.fit` inside the pre-created MLflow run (`job.run_id`). The runtime
  wrapper owns creating that run client-side and stamping the id onto the job.
- `EvalJob` / `run_eval_pipeline(job, progress=None)`: resolves the run's
  artifact URI, downloads its experiment file and checkpoint through artifact
  processors, and fails fast when the experiment file is missing. It then
  rebuilds the sliding-window loaders, and logs per-window metrics plus
  prediction exports as `exports/<year>` MLflow artifacts on the eval run.

Both functions are identical on every execution venue; machine-level settings
arrive only via the `Env` on the job. Dispatch is owned by the `Runtime`
backends. `LocalRuntime` creates the MLflow run client-side and runs the
pipeline in-process. `ModalRuntime`, selected by `--runtime modal`, maps the
`Env` onto Modal volumes. It spawns a headless `ModalTrainGPU` (train) or
`ModalEvalGPU` (eval) container running the same pipeline, and returns a
`RunResult(status="spawned")` plus the
Modal FunctionCall id for follow-up. The CLI apps stay thin parse-and-delegate
layers.

Shared helpers live in the pipeline common module.

- `experiment_file` is a temp-file context manager for experiment bytes.
- `build_run_context` selects the device inside the venue, and jobs never
  carry one.
- `model_source_file` resolves a model's source file through the imported
  module rather than through a project-root marker.

Code: src/neurogen/training/pipeline/train.py,
src/neurogen/training/pipeline/eval.py, src/neurogen/training/pipeline/_common.py

## Artifact processors

`training/checkpointing/` persists checkpoints and the small artifacts a run
needs for resume and eval. `ArtifactProcessor` is the runtime-checkable
protocol. It has `save` and `load` for checkpoints, `save_artifact`,
`artifact_exists`, and `download_artifact` for named small artifacts, and
`get_filesize`. A write returns a locator or `None` when the processor declines
the object. `ArtifactNotFoundError` means the object genuinely does not exist;
authentication, transport, and verification errors propagate unchanged.

| Class | Destination |
| --- | --- |
| `LocalArtifactProcessor` | a local directory |
| `MlflowLocalArtifactProcessor` | MLflow artifacts under the configured local artifact root |
| `MLflowArtifactProcessor` | MLflow artifacts, with a byte limit |
| `S3ArtifactProcessor` | S3-compatible object storage, with an MLflow run-id lookup |
| `CompositeArtifactProcessor` | an ordered tuple of the above |

`MLflowArtifactProcessor` accepts a checkpoint at or below `max_object_bytes`.
Above the limit it returns `None` and leaves the checkpoint to another
processor. Small named artifacts are always accepted. The default limit is
100 MiB. The builtin experiments raise it to 512 MiB. Metrics, plots, and
exports are not artifact objects; the metric tracker still logs them to MLflow.

### Explicit composition

Each experiment builds its stack in `build()`. There is no TOML backend
selector and no implicit default stack. Machine settings decide the endpoint
and credentials; the experiment decides the order.

```python
mlflow = MLflowArtifactProcessor(
    tracking_uri=env.tracking_uri,
    experiment_name=experiment_name,
    max_object_bytes=512 * 1024**2,
)
if env.artifact_uri == "mlflow://":
    checkpoints = mlflow
else:
    s3 = env.source["s3"]
    checkpoints = CompositeArtifactProcessor(
        processors=(
            S3ArtifactProcessor(
                artifact_uri=env.artifact_uri,
                endpoint_url=s3["endpoint_url"],
                region=s3.get("region", "auto"),
                path_style=s3.get("path_style", True),
                local_cache_bytes=20 * 1024**3,
            ),
            mlflow,
        )
    )
```

A composite write fans out to every child that accepts the object. A read tries
children in constructor order and returns the first hit, logging which child
served it. Only `ArtifactNotFoundError` advances to the next child, so a broken
backend is not silently skipped.

`S3ArtifactProcessor` keys objects as
`s3://<artifact-prefix>/<experiment-id>/<run-id>/<name>`. The experiment id is
the numeric MLflow id; the processor resolves a run's id once and caches it.
Uploads go through a temporary file and `upload_file`, so a key is written
atomically. A failed upload leaves no partial object, and a persistent failure
raises with the key and run id.

On run start, train mirrors `experiment.py`, `config_override.py`, and the
model source through the composite. S3 receives each object. MLflow receives
the same objects when they are under its byte limit. A run with
`artifact_uri = "mlflow://"` uses the MLflow processor alone.

### Local checkpoint retention

`S3ArtifactProcessor` writes each checkpoint to a local per-run directory,
uploads it, and writes an uploaded marker only after the upload succeeds. When
the directory exceeds `local_cache_bytes` it deletes the oldest marked
checkpoints until the directory is under the budget. A checkpoint still
uploading, or one without a marker, is never deleted. A single checkpoint
larger than the budget is deleted only after its S3 presence is confirmed.

`local_cache_bytes` defaults to 20 GiB. `upload_retries` defaults to 3. The
local directory is derived from the cache root, not a separate user setting. A
deleted local checkpoint is downloaded from S3 again on resume.

### Resume and eval reads

A train resume calls `experiment.checkpoints.load`. An S3 composite tries S3
first and falls back to MLflow for objects written before 0.12.0, logging the
fallback. S3 is the ground truth for resume-critical data.

Eval resolves its source before loading anything:

1. `--artifact-uri` when supplied.
2. Otherwise the `ARTIFACT_URI` recorded in the run's `config_override.py`
   artifact, fetched through MLflow with `--run-id` and the tracking URI.
3. Otherwise a failure that names `--artifact-uri`.

Step 2 is metadata bootstrap, not a checkpoint-backend fallback. The resolved
URI, not MLflow, decides the backend. Eval then reads `experiment.py` and the
checkpoint through the resolved stack, so an `s3://` run reads S3 first and
falls back to its MLflow mirror.

The MLflow fallback is storage compatibility only. Eval executes the frozen
experiment snapshot with the current framework. A historical or custom snapshot
that imports a retired processor class or reads `Env.artifact_loc` must be
migrated to `ArtifactProcessor` and `artifact_uri`, or evaluated with the
framework version it was written for. No compatibility alias or deprecated
`Env.artifact_loc` is provided.

```console
neurogen eval --run-id <run-id> --epoch 8 --start-date 2020-01-01 --interval 1
neurogen eval --run-id <run-id> --epoch 8 --artifact-uri s3://my-bucket/runs
```

Code: src/neurogen/training/checkpointing/,
src/neurogen/training/pipeline/train.py, src/neurogen/training/pipeline/eval.py

## Auto batch size

`BATCH_SIZE_TRAIN`, `BATCH_SIZE_VAL`, and the classification `BATCH_SIZE`
constant accept `"auto"` as well as an integer. The experiment resolves the
value before it constructs the `DataLoader`, because `DataLoader.batch_size`
is fixed at construction.

Resolution takes the first `n` examples from the dataset, collates them with
the loader's collate function, and runs one real step at each candidate size.
Training probes run forward, backward, and an optimizer step. Validation
probes run a no-grad forward and loss. The probe snapshots model, optimizer,
RNG, and train/eval mode before it materialises the candidate batch, then
restores that state around every attempt. This also restores global RNG used
by dataset indexing or collation. Device memory is cleared before each attempt
and after the selected size is found, so a failed or successful probe does not
leave cached allocations for the main run.

Expected memory failures are quiet: `torch.cuda.OutOfMemoryError`,
`MemoryError`, and runtime errors naming an allocation failure such as
`CUBLAS_STATUS_ALLOC_FAILED` are logged at debug level without a traceback.
Any other exception is logged at warning level with its full traceback and
collected into one summary at the end of resolution, then the search tries the
next smaller divisor.

Auto candidates are the divisors of `batch_size_max` between
`batch_size_auto_base` (default 16) and that maximum. The experiment passes
`ACCUMULATION_EXAMPLES` as `batch_size_max`, so every candidate divides the
target and the derived accumulation steps keep the effective batch exact.
Candidates are tried largest first. The first one that completes a probe is
selected. If the smallest candidate also fails, its original exception is
re-raised with the full traceback; earlier unexpected failures are attached to
it as notes.

If restoring model, optimizer, RNG, or mode state fails after a probe, the
failure is fatal rather than treated as another batch-size failure. The
candidate list and selected size are logged at info level.

`ACCUMULATION_EXAMPLES` must be at least 16 (the default
`batch_size_auto_base`) and have a divisor at or above that base. The generated
configs default it to 1, so setting `BATCH_SIZE` to `"auto"` without raising the
accumulation target fails before training.

There is no throughput tuning or headroom reservation. The selected candidate
is not re-probed.

The declared constant stays `auto` in the MLflow params, while the resolved
loader sizes are written to the mutable `resolved.batch_size_train` and
`resolved.batch_size_val` tags. On resume, a different resolved size updates
the tags instead of trying to overwrite an immutable param.

Accumulation is configured as `ACCUMULATION_EXAMPLES`, the target examples per
optimizer step. After the batch size is resolved, `strategy.set_batch_size`
derives `accumulation_steps = accumulation_examples // batch_size`, with a
minimum of one. Auto mode only selects divisors, so the effective batch stays
exact. An explicit integer batch size that does not divide the target logs a
warning and uses the floored effective batch.

Code: src/neurogen/training/auto_batch.py

## Config sources

`--config` is the one override surface for `train`, `eval`, and `tune`. It
accepts a local path, a `file://` URI, an HTTP(S) URL, an `s3://` object, an
`mlflow://<run_id>/<artifact_path>` run artifact, or `-` for standard input.
`--config-file` is removed in 0.9.0 with no alias. A run without `--config`
uses the experiment's base config module, read from its installed path. An
experiment with inline config has no module to pin, so it rejects `--config`.

| Form | Meaning |
| --- | --- |
| `path/to/config.py` | local file, resolved relative to the current working directory |
| `file:///path/to/config.py` | local file URI |
| `https://host/path` or `http://host/path` | HTTP GET |
| `s3://bucket/key` | S3-compatible object |
| `mlflow://<run_id>/<artifact_path>` | MLflow run artifact |
| `-` | read bytes from standard input |

`neurogen.config.source.resolve_config_source` owns resolution and returns a
`ConfigSource(data, sha256, scheme, location)`. The module is import-light:
paths, `file://`, stdin, and HTTP use the standard library, and the S3 and
MLflow clients are imported inside their resolver branches. `import
neurogen.cli` stays free of every optional client. The base-config path still
goes through `config.loader.read_config_bytes`.

The fetched bytes are the `config_override` the container execs and pins under
`config_module`. They are logged as the `config_override.py` artifact next to
`experiment.py`. `TrainJob` and `EvalJob` carry `config_source` (the normalised,
redacted location) and `config_sha256` (the digest of the bytes) as strings, so
the Modal wire guard keeps rejecting `pathlib` objects.

### Credentials

The resolver does not add a second secret manager. It uses the credentials each
provider or protocol already uses.

| Source | Credential source |
| --- | --- |
| local path, `file://`, `-` | filesystem permissions and standard input |
| `s3://` | the standard object-store credential chain and endpoint environment |
| `mlflow://` | existing `MLFLOW_TRACKING_TOKEN` or `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` |
| `http(s)://` | one optional generic header pair |

For HTTP, set `NEUROGEN_CONFIG_AUTH_HEADER` (the header name, such as
`Authorization`) and `NEUROGEN_CONFIG_AUTH_VALUE` (the value) together. If only
one is set, resolution fails before any request with an error naming both. The
header name is not secret; the header value is secret and is never logged. R2
uses the standard object-store environment, with
`AWS_ENDPOINT_URL=https://<account>.r2.cloudflarestorage.com` and
`AWS_REGION=auto`; there is no `r2://` scheme and no `[source.s3]` table in
0.9.0.

### Fetch venue and provenance

The process that constructs the job fetches the config. Locally that is the CLI
process. On Modal it is the dispatching client, before `spawn`, so config
credentials stay out of the image and job payload. In a generic image or on
Vast the CLI process inside the container fetches, because it is the process
that builds the job. `tune` running in a container fetches its base config
once, renders child configs locally, and passes each child a local temporary
`--config` path.

HTTP follows at most three redirects, never forwards the auth header across an
origin change, verifies TLS, caps the response at 1 MiB, and retries a GET once
on a connection error. There is no TLS opt-out flag in 0.9.0. Log lines carry
the scheme and redacted host/path, never the query string.

`ConfigSource.location` is normalised before it enters a job field, tag, or log
line:

| Input | `location` |
| --- | --- |
| local path or `file://` | absolute `file://` URI |
| `-` | `stdin` |
| `http(s)://`, `s3://`, `mlflow://` | normalised URI with query and userinfo removed |
| base config module | `module:<ref.config_module>` |

Runs are tagged with `config.source` and `config.sha256`, plus `type=train`,
`type=eval`, or `type=tune`. A sweep's parent and sub-parents carry the base
config source and digest; each child carries the source and digest of its
rendered temporary config. A sweep attached to an existing run with
`--parent-id` leaves that run's tags alone; only the sub-parents and children
carry the new provenance. An inline-config experiment with no explicit source
omits both config tags. The digest makes drift visible after a run; there is no `--config-sha256`
flag and no pre-run pin or signature check in 0.9.0.

The main risk is treating a config artifact as trusted code. It is. A person
who can write a config artifact can run code in the training container. The
digest tag identifies accidental drift, not a compromised config store.

Code: src/neurogen/config/source.py, src/neurogen/config/loader.py,
src/neurogen/config/override.py, src/neurogen/apps/train.py,
src/neurogen/apps/eval.py, src/neurogen/apps/tune.py

## Cross-runtime resume and staged data

`[env].artifact_uri` selects the canonical checkpoint destination:
`mlflow://` writes MLflow artifacts and uses `tracking_uri` for the server, and
`s3://<bucket>[/<prefix>]` writes S3 objects with an MLflow mirror for objects
under the MLflow byte limit. A checkpoint saved on Modal resumes locally when
the resolved artifact destination is reachable from the local process. For
`s3://`, that means local S3 credentials and `[source.s3]` identity. Resume with
`--load-id <run> --load-epoch <n>` from either venue.

On Modal, the checkpoint volume holds the per-run local checkpoint cache and
other in-container scratch. It is not the canonical store.

Train resume uses the experiment's processors built from the current
environment, so pass the same `[env].artifact_uri` used for training. Eval uses
the run's recorded URI or an explicit `--artifact-uri`, as described in
[artifact processors](#artifact-processors).

### Deterministic resume

A resume continues the original run's random streams instead of restarting from
the experiment seed:

- The checkpoint carries the main-process RNG state, captured at save time and
  restored by `run_train_pipeline` before `Engine.fit`. This reproduces sampler
  index order and model dropout.
- Each loader gets a dedicated `torch.Generator`, so the multiprocessing
  `_base_seed` draw never touches the global RNG. Without it, resume would
  build a fresh iterator and shift the sampler stream by one draw.
- DataLoader worker RNG is not captured. The only worker-side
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

A missing staged dataset fails fast when the dataset is constructed.
`assert_dataset_present` resolves the source and raises `FileNotFoundError`
naming the resolved path. An empty Modal volume therefore fails at construction,
not as an opaque polars scan error deep in training. Produce the dataset with
`neurogen preprocess --runtime modal` before training on Modal.

Code: src/neurogen/training/checkpointing/rng.py,
src/neurogen/data/datasets/presence.py

## Strategies

A strategy owns device placement, the per-batch step, and optimizer/scheduler
construction. The contract is the `Strategy` protocol, with
Lightning-compatible hook names: `configure_optimizers`, `start_epoch`,
`move_to_device`, `training_step`, `validation_step`, `flush_metrics`,
`bind_dataset`, `showcase`, `close`, `set_nan_diagnostics`, `scheduler_step`,
`load_optimizer_state`.

- **`StrategyConfig`** - Pydantic model with `extra="forbid"`. It declares what
  every strategy gets: model, loss_fn, tracker, optimizer spec, scheduler spec,
  CUDA stream, device, `examples_per_epoch`, `accumulation_examples`
  (default 1), `showcase`, and `numerics`. `NumericsConfig` carries the compute dtype, the
  optional fp32 precision and reduced-precision reduction flags, and the
  autocast policy. Runtime values like device are injected, and
  experiment-relevant values come from the experiment module.
- **`BaseStrategy`** - shared machinery. It applies the experiment's
  `NumericsConfig`, skipping unset precision fields so torch's defaults stay in
  place. It exposes `numerics_context()` for strategies to wrap their forward
  and loss, and builds the optimizer and scheduler from specs. It resets
  per-epoch counters in `start_epoch` and moves nested batch objects to device
  non-blocking. On resume it restores optimizer and scheduler state, accepting
  live objects or raw state dicts.
- **`ClassificationStrategy`** - the task-agnostic classification strategy.
  Batch layout protocol: `(id, x, y, mask, weight)` tensors. The model output
  must expose `.logits`, and the strategy stores them as `{prefix}_logits`. It
  never reads or stores probabilities: the selected loss owns the
  binary/multiclass distinction, and the tracker derives probabilities and
  predictions from the gathered logits and its configured class count.
- **`TextSequenceStrategy`** - the autoencoder strategy for `TextSequenceBatch`.
  The model output must expose `.logits`. It logs per-batch perplexity, token
  accuracy, bits-per-byte, and tail accuracies, and owns the validation
  showcase panel.

Its training step stashes targets in the tracker and moves the batch to device
under the CUDA stream. It then runs the forward, computes the loss, and divides
by the derived `accumulation_steps`. The optimizer steps every
`accumulation_steps` batches, or at the last partial step of the epoch. The forward and loss run inside
`numerics_context()`, so autocast is explicitly disabled unless the run enables
it. The detached logits go into the tracker; the per-batch loss is also logged
as `train_loss-batch`. Validation steps run under `torch.no_grad()` and the
same numerics context, with `val_*` prefixes.

### Text metrics and bits-per-byte

`TextSequenceStrategy` logs `{prefix}_perplexity`, `{prefix}_token_accuracy`,
`{prefix}_bits_per_byte`, and, when the target has an offset tail,
`{prefix}_offset-tokens-accuracy`, from the logits of each step. The corpus
metrics (ROUGE, BLEU) are validation-only and scored by the tracker at the
epoch boundary.

`{prefix}_bits_per_byte` normalises the loss by the amount of text, so runs
over different tokenisers stay comparable. It is the summed cross entropy over
the batch's text tokens divided by their UTF-8 byte count.

The denominator is a per-example `n_bytes` field on `TextSequenceBatch`. The
dataset owns it because it owns truncation and the offset target: the count is
taken from the final target window, not the source row. The dataset also builds
the per-vocabulary-id byte table once, when its `tokenizer_name` is set. Special
ids are zero, including BOS/EOS/PAD and the builtin `<mask>` id, and the builtin
`single_byte` layout assigns one byte to ids `0..255`. Every other token is
decoded and measured. A dataset without a tokenizer ref puts zero bytes on the
batch, so the strategy logs nothing.

The numerator comes from a metric-only, sum-reduced cross entropy over the same
logits. The dataset counts bytes for real target positions and excludes
zero-byte text tokens; the strategy then masks special ids (BOS/EOS/PAD and
`<mask>`) out of the numerator. The numerator and denominator therefore cover
the same text positions, and a batch with no text bytes logs nothing.

CLS is model-side, not a tokenizer token or dataset item. A model that needs a
CLS vector owns a learned parameter, appends or pools it inside `forward`, and
keeps `max_len` as the dataset's content length; the model sequence length is
`max_len + 1`, so any learned positional table must have room for the extra
position.

Perplexity and bits-per-byte both come from `_MetricCrossEntropy`, which
recomputes cross entropy from the logits with each reduction fixed in its own
method: `mean` for perplexity and `sum` for the bits-per-byte numerator. Its
ignore id is the tokeniser pad id. The optimisation loss is therefore
independent of the text metrics: it may use any reduction or ignore id, and the
metrics follow the target mask rather than the loss's configuration.

### The `showcase` hook

`eval_epoch` calls `strategy.showcase(dataset=..., epoch=...)` once at the
start of every evaluation pass, before any `validation_step`. It is the escape
hatch for heavy, qualitative eval artifacts, which do not belong in the scalar
`val_*` metrics. Examples are a generated-text comparison panel, a confusion
matrix, a dump of misclassified examples, or top-k retrieval hits.

The convention, which the engine relies on:

- **Name and signature**: keep the method `showcase` and
  `showcase(*, dataset, epoch=None)`, so the engine can call it on any strategy
  without type-specific wiring. The default `BaseStrategy.showcase` is a no-op,
  so a strategy opts in by overriding it.
- **Timing**: once per eval pass, before the example loop. The hook reads the
  model and `dataset` directly; it never consumes validation outputs, so it
  sees the same model state it would at the end of the pass.
- **Ownership**: the strategy owns the artifact's format, filename, and
  destination, plus its own failure handling. The engine calls the hook
  unconditionally, so it must not raise, because a showcase failure must never
  fail the run. Write to the active MLflow run when one exists, and fall back
  to a log line when not.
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
protocol you need, following the classification strategy.

Code: src/neurogen/training/strategies/base.py,
src/neurogen/training/strategies/classification.py,
src/neurogen/training/strategies/text_sequence.py

## Optimizers and schedulers

Optimizer and scheduler choices are dataclass specs rather than live objects so
experiments can declare them declaratively:

- `OptimizerSpec` protocol plus `AdamWSpec(lr, weight_decay)`
- `LRSchedulerSpec` protocol plus two warmup+cosine specs:
  - `WarmupCosineSpec(milestones, warmup_start_factor, eta_min, interval)` -
    linear warmup over `milestones[0]`, then `CosineAnnealingWarmRestarts` with
    `T_0 = interval - milestones[0]`. `interval` is the scheduler's own cycle
    length and is independent of the experiment's `epochs`.
  - `WarmupCosineAnnealingSpec(milestones, warmup_start_factor, eta_min, epochs)` -
    same warmup, then a smooth `CosineAnnealingLR` decay to `eta_min` over the
    remaining `epochs`.

Both filter milestones below 1, reject a milestone sum equal
to their horizon (`interval` and `epochs` respectively), and compose phases with
`SequentialLR`. Schedulers step once per epoch, not per batch.

Code: src/neurogen/training/optimizers/specs.py,
src/neurogen/training/schedulers.py

## Losses

All loss modules are `nn.Module`s taking `(model_output, batch)`:

| Class | Task |
|---|---|
| `CrossEntropyLoss` | classification logits `(B, n_classes)` |
| `SequenceCrossEntropyLoss` | text token logits `(B, T, n_classes)` |
| `BinaryCrossEntropyLoss` | binary classification |
| `MAE`, `MAE_Var` | regression / heteroscedastic regression |
| `WassersteinLoss`, `WassersteinSigmaLoss` | distribution-aware ordinal targets |
| `WassersteinCrossEntropyLoss`, `WassersteinEntropyLoss` | Wasserstein-distance CE variants |

`CrossEntropyLoss` is classification-only. `SequenceCrossEntropyLoss`
subclasses it for text token logits, flattens `B` and `T` for the shared CE
kernel, and expects `(B, T)` class-index targets. The builtin `rhae`,
`rhae_gen_base`, and `rhlm` experiments use it. Both validate the logits width
against `n_classes`, the target shape against the logits, and that targets are
integer class indices.

### Class weights

`CrossEntropyLoss` takes `weights`, a `(n_classes,)` table; the subclass
inherits it. The CE kernel indexes the table by each row's target, so a class
weight is a per-example weight derived from the target, and the loss never
reads `batch.weight` (`BinaryCrossEntropyLoss` owns that sample-weight field).
Under the default `reduction="mean"` the loss is the weighted mean
`sum(w[y_n] * l_n) / sum(w[y_n])`: `ignore_index` rows leave both the
numerator and the denominator, so a weighted run's loss value is not
comparable with an unweighted one. The table is validated at construction
(one dimension, `n_classes` entries, finite, non-negative, not all zero) and
registered as a buffer, so `loss_fn.to(device)` moves it; otherwise it follows
the logits device and dtype per call.

Define the table where the loss is built, not in the dataset. Inverse-frequency
weights from the training split, where `counts` holds the per-class counts
(computed with the same thresholds the target formatter uses):

```python
import torch

from neurogen.training.losses import CrossEntropyLoss

counts = torch.tensor([900.0, 80.0, 20.0])  # class counts, training split
weights = counts.sum() / (counts.numel() * counts)
loss_fn = CrossEntropyLoss(n_classes=counts.numel(), weights=weights)
```

`SequenceCrossEntropyLoss` takes the same `weights` for token-level training,
where the class axis is the vocabulary.

`norm_entropy_loss` is used internally by trackers to convert probability
distributions into scalar entropy scores. The package export block is generated
by the build helper; don't edit it by hand.

Code: src/neurogen/training/losses/, src/neurogen/training/losses/entropy.py,
src/neurogen/utils/build_helper.py

## Metric trackers

Trackers accumulate raw outputs on CPU during steps, then compute task metrics
at report time. The base `MetricTracker` stores named tensors and supports
weighted metrics. It prints a Rich results table, clears between epochs, and can
export stores to disk through `export` and `export_loc`, which eval uses.

Subclasses declare which stores they consume via `store_names` and override
`calc_metrics`:

| Tracker | For |
|---|---|
| `BinaryClassificationTracker` | single-logit binary tasks, plus a separate multilabel path |
| `MulticlassClassificationTracker` | single-label K-way classification from `(B, n_classes)` logits |
| `OrdinalRegressionTracker` | ordinal citation bands |
| `HSRegregressionTracker` | heteroscedastic regression |
| `RegregressionTracker` | plain regression |
| `TextAutoencoderTracker` | text-sequence autoencoders: validation-only ROUGE and BLEU |

`BinaryClassificationTracker` derives probabilities with a sigmoid and keeps
the single-logit binary path, where thresholds are swept to report best
accuracy and best F1. When the gathered logits store is wider than one column
it takes its separate multilabel path instead: per-class thresholded precision,
recall, and F1 averaged macro and micro, plus per-class ROC/PR curves capped at
the first 10 classes.

`MulticlassClassificationTracker` owns the single-label K-way path, taking
`(B, n_classes)` logits and `(B,)` class-index targets. It owns the whole
transform, because the strategy stores only logits:

- softmax over the class axis gives probabilities; `argmax` gives predictions.
- Accuracy and balanced accuracy are always logged; top-k accuracy only for the
  configured `top_k` values, which require `n_classes >= 3`.
- Macro, micro, and weighted precision, recall, and F1, computed from the
  per-class support and the confusion matrix.
- Per-class precision, recall, F1, and support.
- One-vs-rest ROC-AUC and PR-AUC per class, plus their macro and
  support-weighted means, and multiclass log loss.
- `ignore_index` targets are dropped before scoring, and classes with no
  positive or no negative examples are skipped in the averaged curve metrics.
  `curve_class_cap` limits how many classes get ROC/PR plots, and
  `confusion_class_cap` switches a wide confusion matrix from a heatmap to a
  CSV artifact.

It stores no probability tensor. Probabilities and predictions exist only
inside `calc_metrics`, derived from the gathered `{prefix}_logits`.

`TextAutoencoderTracker` holds no logit stores, because per-token logits of
shape `(B, T, V)` would grow with the vocabulary. It decodes and scores the
buffered validation predictions at the epoch boundary. Training text metrics
stay inline in the strategy.

Supporting modules cover curve plots, metric computation, and the MLflow
logging helpers.

Code: src/neurogen/training/tracking/metric_tracker.py,
src/neurogen/training/tracking/binary_classification_tracker.py,
src/neurogen/training/tracking/multiclass_classification_tracker.py,
src/neurogen/training/tracking/best_metrics.py,
src/neurogen/training/tracking/plot_funcs.py,
src/neurogen/training/tracking/log_lrs.py, src/neurogen/training/tracking/params.py,
src/neurogen/training/tracking/param_keys.py

## NaN detection

A non-finite loss stops training and leaves a report of where the values went
non-finite.

### What happens

- Each strategy checks `math.isfinite(loss_cpu_item)` on the loss it already
  materialises for logging, so the check adds no extra device sync.
- A non-finite loss raises `RuntimeError("Loss is NaN, training collapsed")`.
- The check runs after `backward` and before the accumulation-boundary
  `optimizer.step()`/`zero_grad()`, so a poisoned update is never applied.
- The accumulated gradients are still attached to the parameters while the
  diagnostics run.

### What the report contains

The strategy emits the report through `training.diagnostics.NaNInspector`.

- **Weights and accumulated gradients** are always probed, and at no cost on
  the hot path. They are read from `named_parameters()` only once a non-finite
  loss is detected.
- The report lists every parameter and module with its NaN/Inf counts, sum, and
  absmax, with non-finite rows first, so the module that diverged first is
  visible.
- **Activations** are opt-in. `--diagnose-nan` travels on
  `TrainJob.diagnose_nan` and reaches `StrategyConfig.nan_diagnostics`, which
  installs a forward hook on every named submodule.
- Each hook keeps 0-dim summary tensors on the device and never calls
  `.item()`. Capture therefore adds no host sync to the step, only the per-step
  forward-hook reductions.
- The model's `forward` is wrapped, so the capture clears and the execution
  index restarts at the start of each pass. Strategies call `model.forward`
  directly, which a root `register_forward_pre_hook` would not catch, so the
  capture holds only the most recent forward.
- Module hooks force graph breaks under `torch.compile`, so a diagnostics run
  is forced uncompiled.
- The report opens with a summary that rolls the probes up to the
  highest-level module names (`encoder_cycles`, `decoder_cycles`,
  `gen_layers`, and so on). Each group shows its non-finite counts, its worst
  status, and its earliest non-finite probe.
- Activation rows carry an execution index, so repeated invocations of the same
  module stay distinguishable. The decoder runs twice per forward.

### Where it goes

- The report is logged at ERROR level.
- It is written to `logs/nan_report_<utc>.txt` locally.
- It is uploaded to the active MLflow run as
  `diagnostics/nan_report_step<step>_<utc>.txt`.
- A weights-and-gradients-only report is suffixed `-approx` in both sinks, as
  `logs/nan_report_<utc>-approx.txt`. That covers capture turned off, and
  capture enabled with no recorded activation because some submodules are
  reached only through `forward()`.
- The upload is what keeps the report on an ephemeral venue such as a Modal
  container, where the container filesystem is discarded.
- All three sinks are best effort. A missing run, a write failure, or an
  upload failure is logged and never masks the original error.

Code: src/neurogen/training/diagnostics/

## Adding a component

1. New loss: add a module under `training/losses/`, then regenerate the exports
   with the build helper.
2. New tracker: subclass `MetricTracker`, set `store_names`, override
   `calc_metrics`.
3. New strategy/task type: subclass `BaseStrategy`, define the batch and output
   protocols, implement the two step methods.
4. Wire all three from an experiment module; nothing in the Engine needs to
   change.

Code: src/neurogen/experiments/
