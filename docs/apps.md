# CLI apps

The `apps` package holds the Typer applications that the CLI mounts. Each app
is a thin layer. It parses flags, resolves the environment, builds a job
object, and delegates to `runtime.run_train(...)` or `runtime.run_eval(...)`.
The app never branches on the runtime. The `Runtime` implementation owns
execution.

All apps are invoked as subcommands of `neurogen`, for example
`neurogen train --name my-run -e neurogen:rhlm`. The root command resolves the
experiment name from `--experiment` or the project `config.toml`.

Code: src/neurogen/apps/, src/neurogen/cli.py

## Shared options

The data-pipeline apps (preprocess, describe, engineer) accept source/env flags:

- `--source-backend` - `local` (default) or `modal`; defaults to `[source].default`
- `--source-opt key=value` - backend option overrides, repeatable; dotted keys nest
- `--source-base-dir` / `--source-volume` - shortcuts for local/modal backends
- `--tracking-uri`, `--artifact-loc` - override MLflow settings from env

`train` and `eval` do not take source flags. Experiments resolve their dataset
location from `env.source` (`[source].default` plus its config section), so
dataset identity lives in the experiment file and location in the environment.

Code: src/neurogen/apps/source_args.py, src/neurogen/config/env.py

## Defaults

| Setting | Default |
| --- | --- |
| Source backend | `local` |
| Runtime | `local` |
| Compile mode | `max-autotune` |
| Early-stop threshold | `0.05` |
| Early-stop patience | `5` |
| Early-stop mode | `all_any_epoch` |
| Engineer partitions | `64` |
| Preprocess dry-run rows | `500` |
| Engineer dry-run rows | `50` |
| Eval dry-run subsample | `512` |

## init

`neurogen init [NAME]` scaffolds a project in `NAME`, or in the current
directory when `NAME` is omitted. It writes the `neurogen.toml` marker, the
manifests, a `config.toml`, a `.gitignore`, and two classification examples,
and it runs no `git init` and no `pip install`. `--force` overwrites existing
files, `--examples/--no-examples` (default on) gates the example code and data,
and `--gitignore/--no-gitignore` skips the ignore file. The generated
`<package>/config/tune.py` carries an example `classification_example` sweep
over `BATCH_SIZE` and `LR`. See [README.md#quick-start](../README.md#quick-start)
for the generated layout.

Code: src/neurogen/apps/init.py

## preprocess

Runs the cleaning/tokenising/embedding pipeline. Takes an origin dataset as an
argument (dataset name or path under the source base dir) and writes
`<origin>-preprocessed` unless `--name`/`-n` is given.

The pipeline is a list of ordered ops, each given as
`"<kind>:<token>[,<token>...]"`. A token is either a bare column name or a
`key=value` pair. Kinds: `clean`, `dropna`, `tokenise`, `embed`,
`byte-encoding`. Steps run in the order the flags appear on the command line.

Keys per kind: `col` (all kinds, repeatable, identical to a bare column),
`suffix` (`tokenise`/`embed`/`byte-encoding`), `tokeniser` (`tokenise`) and
`embedder` (`embed`). Unknown keys are rejected with a close-match
suggestion. Token splitting is quote/bracket aware, so a JSON value with
commas survives as one token. `tokeniser=` and `embedder=` references are
validated at parse time (scheme syntax, and the builtin name against the
builder table), so a typo such as `builtin:single_byte_levl` fails before the
run starts instead of mid-pipeline.

Derived columns are named `<col><suffix>`. The defaults are `_tokens` for
tokenise, `_embedding` for embed and `_bytes` for byte-encoding; pass
`suffix=` in the op to change one, e.g. `--op "tokenise:text,suffix=_tok"`.

Clean params attach to clean ops in order (the Nth occurrence of each param
flag configures the Nth clean op). `--tokeniser-kwargs` and
`--embedder-kwargs` are comma-separated `key=value` lists; repeated
occurrences merge into one dict (later keys win) that applies to every
tokenise/embed op respectively, and is passed to the constructor with `**`
unpacking. Values are JSON-decoded when possible, so `batch_size=16` is an
int and `device=cpu` stays a string; quote a value (e.g. `revision="20240101"`)
to force it to stay a string.

Clean params: `--lowercase`, `--trim-min-chars <int>`, `--trim-max-sigma
<float>` (drop rows longer than mean + N*sigma lengths),
`--require-terminal-period`, `--lang-policy mark|drop|off` (default `mark`),
`--no-drop-quality`. See [data-pipeline.md](data-pipeline.md) for exact
semantics.

Examples (all verified against `neurogen preprocess --help`):

```bash
# Quality/language clean only
neurogen preprocess my-dataset --op "clean:text"

# Clean + lowercase + trim short rows, then drop rows null in title
neurogen preprocess my-dataset \
    --op "clean:title" --lowercase --trim-min-chars 20 --trim-max-sigma 3 \
    --op "dropna:title"

# Clean two columns with per-op params: first clean lowercases, second doesn't
neurogen preprocess my-dataset \
    --op "clean:title" --lowercase --op "clean:abstract"

# Tokenise then embed on GPU via Modal
neurogen preprocess my-dataset --runtime modal \
    --op "clean:text" --trim-min-chars 20 \
    --op "tokenise:text,tokeniser=whitespace" \
    --op "embed:text,abstract,embedder=modernbert-base" \
    --embedder-kwargs 'device=cpu'

# Custom derived-column names; kwargs apply to every matching op
neurogen preprocess my-dataset \
    --op "tokenise:title,abstract,suffix=_tok" \
    --op "embed:title,abstract,suffix=_vec,embedder=hf:modernbert-base" \
    --embedder-kwargs 'device=cuda,batch_size=16'
```

Also filters rows by date (`--start-date`/`--end-date`), field id, language,
document type, and license. License filtering is off by default
(`--filt-license` enables it, dropping non-permissive rows);
`--replace-non-permissive-col` names columns to null on non-permissive rows
and reads `is_license_safe` when provided.
Output is partitioned via
`--partitions`/`-p` or `--rows-per-part`/`-rp` with zstd compression
(`--compression-level`). Dataset-wide row numbering is off by default:
`--assign-id` opts in and writes the row number into `id`, offset by the rows
the destination already holds so ids stay unique across every run that feeds
it. With numbering on, a destination that already holds rows is appended to
without de-duplication, so re-applying the same source duplicates those rows,
and an `id` column the source carried is overwritten with its values dropped;
both cases log a warning. A default run leaves the source columns untouched.
`--field-id`, `--lang`, and `--type` whitelist rows by field id, language, and
document type. Each is repeatable and empty by default. `--max-threads`
(default 8) caps the polars thread pool. `--clear-temp` (default on) deletes
temp files whether the run succeeds or fails.

Supports `--runtime modal` for GPU embedding; `--dry-run` slices 500 rows.

Code: src/neurogen/apps/preprocess.py, src/neurogen/apps/preprocess_ops.py,
src/neurogen/data/preprocess/pipeline.py

## describe

Dataset profiling. Always logs every dataset column and its dtype as a
readable table at INFO (rendered and colourised by the logger's
`RichHandler`), then prints statistics over columns chosen with `--column`
(comma-separated and/or repeated),
optionally bucketed by value ranges (`--bucket`) and filtered by time window
(`--start-time`/`--end-time` on `--time-col`) or a raw Polars expression
(`--filter-expr`). Runs on any runtime.

A random row sample is printed after the statistics (`--sample`/`-n`, default
10; `0` disables it). Sampling uses `--column` when given and all columns
otherwise. Each sampled row is a separate segment: a bright coloured
separator and `Sample i/n` header, then the selected columns stacked
vertically, each value on its own line with a dim `dtype=` descriptor (plus
`charlength=` for string values) and a subtle dim separator between columns.
Values print in full up to `--char-limit`/`-cl` characters (default 500,
truncated with `…`); embedded newlines render as `↵` and nulls as `null`.

Code: src/neurogen/apps/describe.py, src/neurogen/data/pipeline/describe.py

## engineer

Feature engineering pass. Computes column lengths (`--calc-len`, written as
`<col>_len`) and years-to-first-citation (on by default; needs date-typed
`publication_date` and list-typed `referenced_works`/`counts_by_year_years`).
Input comes from `--input-path` or `--input-dataset`; output defaults to
`<input>-engineered`, overridable with `--output` (path or dataset name);
`--n-partitions` sets the partition split. Supports `--runtime modal`. Writes
`metadata.json` with the job parameters and runtime. `--dry-run` slices 50 rows,
prints the result, and writes `./temp/engineer-dry-run.json`.

Code: src/neurogen/apps/engineer.py, src/neurogen/data/pipeline/engineer.py

## tune

Grid sweeps over experiment config values. The app reads a per-experiment
sweep spec from the project's `<package>/config/tune.py` (`SWEEPS` mapping
config variable name to the values to sweep, in declaration order), validates
it strictly, and renders one temp instance config per cartesian-grid
combination. `neurogen init` scaffolds a spec with an example
`classification_example` sweep over `BATCH_SIZE` and `LR`; the spec and the
base configs it targets resolve from the project, so the same project
experiment can be swept without editing the installed package. A sweep needs a
project: builtin-only runs have no project-owned spec.
Each combination launches the real `train` CLI as a subprocess under a tune
parent MLflow run (`tune-<experiment>` by default, or `--name`, or attach with
`--parent-id`). Launches are sequential. `--runtime`, `--gpu`, `--progress`,
`--tracking-uri`, and `--artifact-loc` are forwarded to train; `--compile` is
deliberately not. The
early-stopping flags (`--early-stop`, `--early-stop-threshold`,
`--early-stop-patience`, `--early-stop-mode`, `--early-stop-auto-parent`,
`--early-stop-parent-id`, `--early-stop-run-name`) are validated against the
base config and forwarded to every launch; see
the [train early-stopping section](apps.md#early-stopping). Temp config files
are deleted after each launch.

`--dry-run` prints the resolved run count and every run name and touches
nothing. With `--samples N`, each combination gets a sub-parent run and N
train launches named `samp-1`..`samp-N`, where sample i sets
`seed = <base seed> + i`; unseeded experiments (base config declares
`seed = None`) reject `--samples > 1` because replicates differing only by
runtime nondeterminism are meaningless. An unknown spec variable or a
non-literal assignment fails at load time, before anything launches.

Recorded limitation: eval and resume rebuilds re-execute the experiment file
against the base config, so tuned values do not survive them until the eval
pipeline learns to fetch config artifacts. The per-run `config_override.py`
artifact is the mitigation and the data source for that future fix.

Code: src/neurogen/apps/tune.py, src/neurogen/config/tune_spec.py

## eval

Evaluates a trained run over sliding time windows. Requires an MLflow `--run-id`
and `--epoch` to load the checkpoint from, plus a window spec: `--start-date`,
`--interval` (in years; the only unit currently supported) and optional
`--end-date`. Omitting `--start-date` (with `--interval`/`--end-date`) skips
windowing and runs one evaluation pass over the whole validation split.

The app builds an `EvalJob`; `LocalRuntime.run_eval` creates the eval run
client-side in `<experiment>-EVAL` (or `eval-<run_id>` for a project
experiment), then runs `run_eval_pipeline` locally. For each window it slices
the validation dataset with `with_window`, runs one eval epoch through the
Engine, and logs both metrics and prediction exports as MLflow artifacts
(`exports/<year>`) on the eval run; a dateless single pass reuses the
experiment's own `val_loader` and logs one window as `exports/full`. The
experiment file is downloaded from the
checkpoint store, so the exact training config is reproduced without CLI
re-specification. The dataset must satisfy the `WindowedDataset` protocol,
which the shipped `TextSequenceDataset` does. `--no-gpu` forces CPU;
`--clean-up` deletes temp files afterwards.

`--interval-unit` (default `y`) sets the unit of the interval quantity, and
years are the only unit the pipeline accepts. `--prefix` (default empty)
prefixes the MLflow run name. `--temp-dir` (default `./.temp/`) is the folder
for temp data. `--dry-run` (default off) pins the dataset subsample to 512.

With `--runtime modal`, `ModalRuntime.run_eval` creates the eval run
client-side (same `<experiment>-EVAL` naming), maps the job onto the Modal
volumes (staged dataset + checkpoint scratch), and spawns a `ModalTrainingGPU`
container that runs the identical pipeline headless. It returns immediately
with the eval run id and the Modal FunctionCall id; follow the job with
`modal.FunctionCall.from_id(<id>).get()`. Exports land as
`exports/<year>` artifacts on that run either way. Modal eval runs builtin
experiments only: a project experiment is refused because the image carries no
project code.

Code: src/neurogen/apps/eval.py, src/neurogen/training/pipeline/eval.py,
src/neurogen/data/datasets/types.py

## train

Main training entry point. The app reads the experiment file's bytes into a
`TrainJob`. `LocalRuntime.run_train` creates the MLflow run client-side, then
`run_train_pipeline` loads the experiment from those bytes, compiles the model,
restores state when resuming, restores the checkpointed RNG state, and runs
`engine.fit()` inside the pre-created run.

### Naming

`--name` sets the run name explicitly. `--suffix` produces
`<ModelClass>-<suffix>`. Exactly one of the two is required. The final name is
applied inside the pipeline, once the model class is known.

Dataset subsample is a per-experiment config value (`SUBSAMPLE`), not a CLI
flag. The experiment module file and model source file are logged as artifacts,
along with dataset sizes and model class. Checkpoints go through the
experiment's configured processor: local, MLflow store, or S3.

### Experiment and config

`--runtime` selects the execution backend and overrides `[runtime].default`.
`--parent-id` nests the run under an MLflow parent run.
`--progress/--no-progress` toggles the Rich bars. `--gpu/--no-gpu` selects the
device.

`--config-file <path>` runs the experiment against a caller-selected instance
config instead of the base config module. The path is resolved relative to the
current working directory. For a builtin experiment the base config lives in
the packaged experiment configs. For a project experiment it lives at
`<project_root>/<package>/config/<stem>.py`.

The file's bytes are carried on the `TrainJob` and pinned in place of the base
config module for the run, so the experiment file's hardcoded config import
resolves to them. The file is logged onto the run as the `config_override.py`
artifact next to `experiment.py`. A path that is not a file raises a parameter
error.

This is how `tune` feeds each temp config to its train launches. It also works
for a one-off run against a hand-written config variant.

### Numerics

`--compile` selects the `torch.compile` mode and defaults to `max-autotune`, so
the model is compiled by default. An empty value (`--compile ""`) disables
compilation. `--diagnose-nan` turns compilation off for the run.

Compute numerics are experiment-level. Declare a `NumericsConfig` in the
experiment's instance config. `train` has no `--dtype` option. The config
carries the compute dtype, the optional fp32 precision and reduced-precision
reduction flags, and the autocast policy.

Precision and reduction fields default to `None`, which leaves torch's own
default in place. Set a concrete value only when the run needs a non-default
numeric contract. Autocast is off by default. Set `autocast=True`, and
optionally `autocast_dtype`, to autocast the forward and loss.

An experiment that declares `NumericsConfig` uses that dtype for model,
tracker, and eval, so a resumed run keeps the original numerics. fp16 ships
with a warning, not an error, because the training loop has no `GradScaler`.
Unset precision fields are logged as the param value `TORCH DEFAULT`.
`torch_version` is logged alongside, so the marker resolves against a concrete
build.

### Resume

`--load-id` names the run to load a checkpoint from, and `--load-epoch` names
the epoch. `--model-only` loads only the model weights and skips the optimizer
and scheduler. `--start-epoch` overrides the resume epoch.

The checkpointed RNG state is restored, so sampling continues the original
stream.

### Early stopping

`--early-stop <spec>` is repeatable. It turns early stopping on and names the
watched metric. A spec without `t=`, `p=`, or `m=` inherits
`--early-stop-threshold`, `--early-stop-patience`, and `--early-stop-mode`.

Reference runs come from `--early-stop-parent-id` and `--early-stop-run-name`.
`--early-stop-auto-parent` adds the current run's MLflow parent id. See
[Early stopping](early-stopping.md) for the spec grammar, the modes, and the
tags the run records.

Code: src/neurogen/apps/train.py,
src/neurogen/training/callbacks/early_stop.py

### Modal

With `--runtime modal`, `ModalRuntime.run_train` creates the MLflow run
client-side, maps the job onto the Modal volumes, and spawns a
`ModalTrainingGPU` container running the identical pipeline headless. It
returns immediately with the MLflow run id and the Modal FunctionCall id.
Checkpoints written in the container are uploaded as MLflow artifacts, so a
Modal-trained run resumes locally. The compile mode is forwarded to the
container unchanged, and experiment files are untouched.

### Modal config

`[runtime.modal]` in the project `config.toml` holds every Modal setting. The
data apps use `project`, `gpu`, `python_version`, and `embedder_batch_size`.
Train and eval additionally use `train_gpu`, `timeout`, `raw_volume`,
`staged_volume`, `checkpoint_volume`, and the optional `tracking_uri` override.
An empty `tracking_uri` inherits `[env].tracking_uri`.
`config.env.modal_runtime_config(env)` is the typed accessor. Pass
`require_checkpoint_volume=True` on train and eval dispatch paths, so a missing
`checkpoint_volume` fails fast with the key to set. The staged volume is not
auto-created. Create it once with `modal volume create <label>` before
dispatch.

`python_version` sets the image interpreter and may differ from the CLI's
Python. Modal pickles the job payload, and `pathlib.Path` is version-specific:
Python 3.13 pickles `pathlib._local.PosixPath`, which a 3.12 image cannot
import. The train and eval payload is therefore kept free of `pathlib`
objects. `runtime.modal_env.wire_env` stringifies `artifact_loc` on dispatch,
and `restore_env` rebuilds it in the container. `assert_no_paths` rejects any
new `Path` field before spawn, rather than failing inside the container.

Code: src/neurogen/apps/train.py, src/neurogen/training/pipeline/train.py,
src/neurogen/config/experiment_configs/, src/neurogen/runtime/modal_runtime.py

## cache

`neurogen cache` manages the shared dataset IPC cache. `cache list` prints the
cached datasets and takes `--experiment` and `--json`; `cache build` warms the
caches for the resolved experiment; `cache remove` deletes them and takes
`--all`, `--name`, `--experiment`, `--yes/-y`, and `--dry-run`. See
[data-pipeline.md#datasets](data-pipeline.md#datasets) for the cache layout.

Code: src/neurogen/apps/cache.py, src/neurogen/data/datasets/ipc_cache.py

## deploy

`neurogen deploy` builds a builtin-only Modal image from a locally built
`neurogen` wheel and shells out to the Modal CLI. It needs the `modal` extra
and a one-time `modal token new`. Core flags are `--wheel`, `--env`, `--tag`,
and `--strategy`. Packaging a user project into the image is not supported.
See [README.md#deploy-to-modal](../README.md#deploy-to-modal).

Code: src/neurogen/apps/deploy.py
