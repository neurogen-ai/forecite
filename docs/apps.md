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

- `--source-backend` - force `local` or `modal` for a bare loc; a loc with its
  own scheme wins. S3 is dataset-only, and the data apps reject it.
- `--source-opt key=value` - backend option overrides, repeatable; dotted keys nest
- `--source-base-dir` / `--source-volume` - shortcuts for local/modal backends
- `--tracking-uri`, `--artifact-uri` - override MLflow and artifact settings

All commands also take the root `--settings <spec>` option before the
subcommand. It accepts a local path, `file://`, `http(s)://`, `s3://`, or
`mlflow://<run_id>/<artifact_path>`, resolves through the same config source
resolver as `--config`, and replaces the project `config.toml` rather than
merging with it. `--tracking-uri` or `MLFLOW_TRACKING_URI` is resolved first; an
`mlflow://` settings source without either fails before any fetch.

`train` and `eval` do not take source flags. An experiment resolves its
dataset location from the dataset `loc` in its config through
`resolve_dataset_source`. A bare name follows `[source].default`; `local:<name>`,
`modal:<name>`, and `modal://<volume>/<name>` select those backends explicitly;
`s3://<bucket>[/<prefix>]` stages the remote prefix. The dataset name and
location stay in the experiment config; the source definitions and transport
identity stay in the environment.

The resolver reads only the section for the selected backend. An `s3://` loc
does not require `[source.local].base_dir` to exist, and a `modal:` loc does not
require S3 transport settings. This is what makes source switching safe across
a workstation and a Modal container.

Code: src/neurogen/data/sources/resolver.py, src/neurogen/apps/source_options.py,
src/neurogen/config/env.py

## Defaults

| Setting | Default |
| --- | --- |
| Source backend | `local` |
| Runtime | `local` |
| Artifact URI | `mlflow://` |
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
and it runs no `git init` and no `pip install`. The generated `config.toml`
includes `[runtime.modal]` defaults: `app_name` set to the package name,
`torch_version`, and `torch_index_url`. The generated gitignore includes
`dist/`, the project wheel output. The two examples are
`builtin_example` (builtin components plus its config) and `local_example`
(copied `My*` dataset, model, and strategy modules). `--force` overwrites
existing files, `--examples/--no-examples` (default on) gates the example code
and data, and `--gitignore/--no-gitignore` skips the ignore file. The scaffold
does not create a `tokenisers/` directory. It does create
`<package>/preprocess/`, and with `--examples` (the default) it fills that
directory with the project-op example `<package>/preprocess/my_lowercase.py`:
a `MyLowercaseConfig` Pydantic model plus a `MyLowercase` class decorated with
`@preprocess_op("my_lowercase")`.
`neurogen preprocess --list-ops` lists it under custom ops, and
`--op "my_lowercase:cols=text"` runs it; discovery parses that directory with
`ast`, so no registration is needed. The generated
`<package>/config/tune.py` carries an example `builtin_example` sweep over
`BATCH_SIZE` and `LR`. See [README.md#quick-start](../README.md#quick-start)
for the generated layout.

Code: src/neurogen/apps/init.py

## preprocess

Runs the cleaning/tokenising/embedding pipeline. Takes an origin dataset as an
argument (dataset name or path under the source base dir) and writes
`<origin>-preprocessed` unless `--name`/`-n` is given.

Every transform is an op. Builtin and project ops share one registry, so a
project can add its own decorated classes under `<package>/preprocess/` and
name them from `--op` with no registration step. Op names resolve through that
registry, and an unknown name fails with close-match suggestions.
`--list-ops` prints one coloured table per origin/scope group (custom and
builtin, dataset and partition) with each op's config fields, types, defaults
and description, then exits before the origin argument is validated.

A pipeline step is `--op "<op>:cols=<name>[,<name>],<field>=<value>..."`.
Repeat `--op` in execution order. Columns use the op config field name `cols`;
multiple columns are comma separated, e.g. `--op "embed:cols=text,abstract"`.
There is no `col` alias and no bare column token. Fields after the op name are
`key=value` pairs with JSON-scalar inline values, so quote a column name that
contains a comma: `--op 'lowercase:cols="a,b"'`. The one exception is a bare
token directly after a sequence-valued field, where it appends one more
element: `--op "filter-in:cols=lang,vals=en,de"` (also written as
`--op "filter-in:vals=en,de,cols=lang"`). Any other bare token, and any
repeated key, is rejected.

`--kwargs` carries structured or per-op config: `<op>:<json object>` or
`<op>:<key>=<json>,...`, repeatable. The target op name must appear exactly
once in the pipeline; date-generated steps are not targets. Repeated calls
merge different keys on that one op, and any duplicate key - within a call,
across calls, or between `--op` and `--kwargs` - is rejected. Values are
JSON-decoded, keeping the raw token as a string when it is not JSON. For
example:

```bash
neurogen preprocess my-dataset \
    --op "embed:cols=text,embedder=hf:modernbert-base" \
    --kwargs 'embed:embedder_kwargs={"device": "cpu", "batch_size": 16}'
```

Each op config is a Pydantic model validated at parse time. Unknown fields fail
before the run starts with a close-match suggestion, and `tokeniser=`/
`embedder=` references are checked locally for scheme syntax and builtin alias
names, so a typo such as `builtin:single_byte_tokn` never reaches the pipeline.
A bare tokeniser or embedder name defaults to the `hf:` scheme, except the
builtin tokeniser aliases (`single_byte`, `single-byte`), which resolve to
`builtin:`.

The builtin `single_byte` layout is ids `0..255` for bytes, `256`/`257`/`258`
for BOS/EOS/PAD, and `259` for `<mask>`, with `VOCAB_SIZE = 260`. `<mask>` is an
input-corruption token, not padding. A project using an HF tokenizer must add a
mask token before model construction, resize embeddings, and save the modified
tokenizer if later processes reload it; reference that artifact with `local:`
(or an `hf:` path) when needed. CLS is model-side, not a tokenizer token.

### Scopes

Each op declares a scope. Dataset-scope ops see the whole dataset; partition-
scope ops run once per partition. Every dataset-scope op must come before the
first partition-scope op, and the parser rejects a later dataset op by naming
both ops. Builtin ops by scope:

| Scope | Ops |
| --- | --- |
| `dataset` | `filter-eq`, `filter-in`, `filter-ge`, `filter-lt`, `filter-language`, `filter-html-error`, `filter-content`, `mark-language`, `require-terminal-period`, `lowercase`, `trim` |
| `partition` | `dropna`, `tokenise`, `embed`, `byte-encoding` |

Every builtin config requires `cols` and rejects unknown fields. The
remaining fields:

| Op | Fields |
| --- | --- |
| `filter-eq` | `val` |
| `filter-in` | `vals` |
| `filter-ge`, `filter-lt` | `val`, `value_type` (`auto` default, or `string`, `int`, `float`, `bool`, `date`, `datetime`) |
| `filter-language`, `filter-html-error`, `filter-content` | `cols` takes exactly one column |
| `mark-language` | `cols` takes one column, plus `language_col` (default `language`) |
| `require-terminal-period`, `lowercase` | `cols` only |
| `trim` | `min_chars`, `max_sigma` |
| `dropna` | `cols` only |
| `tokenise` | `tokeniser` (default `hf:whitespace`), `suffix`, `tokeniser_kwargs` |
| `embed` | `embedder` (default `hf:minilm`), `suffix`, `embedder_kwargs` |
| `byte-encoding` | `suffix` |

The filters and the pattern text ops operate on exactly one column each.
`tokenise`, `embed` and `byte-encoding` append a derived column named
`<col><suffix>`, defaulting to `_tokens`, `_embedding` and `_bytes`; pass
`suffix=` to change one, e.g. `--op "tokenise:cols=text,suffix=_tok"`.
Use `--list-ops` for the authoritative field list of builtin and project ops.

### Staged cache

After the dataset-scope ops, rows are numbered and split into partitions. Unless
`--dry-run` is set, the pipeline materialises that frame as one zstd parquet
file per partition under `$FORECITE_CACHE_DIR` (default `./.temp`)
`/preprocess/<uuid>/`, then each partition pass scans its own compact file
instead of re-evaluating the whole dataset pipeline. The streaming sink never
sorts or materialises the whole frame. `--cache/--no-cache` (default `--cache`)
toggles the materialisation; `--no-cache` builds each partition straight from
the lazy frame. The cache is run state, not a durable dataset cache.
`--clear-temp` is on by default: it removes the cache directory whether the run
succeeds or fails.

Output is partitioned via `--partitions`/`-p` or `--rows-per-part`/`-rp` with
zstd compression (`--compression-level`). Dataset-wide row numbering is off by
default. `--assign-id` opts in and writes the row number into `id`, offset by
the rows the destination already holds, so ids stay unique across every run
that feeds it.

With numbering on, a destination that already holds rows is appended to without
de-duplication. Re-applying the same source therefore duplicates those rows.
An `id` column the source carried is overwritten and its values dropped. Both
cases log a warning. A default run leaves the source columns untouched.
`--max-threads` (default 8) caps the polars thread pool. The date window is
built from ops: `--start-date`/`--end-date` prepend `filter-ge`/`filter-lt`
steps on `--time-col` (default `publication_date`), so they run before every
user op.

Supports `--runtime modal` for GPU embedding; `--dry-run` slices 500 rows.

Examples (all valid against the current CLI):

```bash
# Dataset-scope filters and cleanup, then drop rows null in a partition op
neurogen preprocess my-dataset \
    --op "filter-in:cols=lang,vals=en,de" \
    --op "filter-eq:cols=type,val=article" \
    --op "lowercase:cols=title" \
    --op "trim:cols=title,min_chars=20,max_sigma=3" \
    --op "dropna:cols=title"

# Date window via the dedicated flags, then tokenise and embed on Modal
neurogen preprocess my-dataset --runtime modal \
    --start-date 2020-01-01 --end-date 2024-01-01 \
    --op "tokenise:cols=text,tokeniser=whitespace,suffix=_tok" \
    --kwargs 'tokenise:tokeniser_kwargs={"batch_size": 16}' \
    --op "embed:cols=text,abstract,embedder=hf:modernbert-base" \
    --kwargs 'embed:embedder_kwargs={"device": "cpu"}'

# List values through --kwargs instead of the bare-token shorthand
neurogen preprocess my-dataset \
    --op "filter-in:cols=type" \
    --kwargs 'filter-in:{"vals": ["article", "review"]}'

# Byte columns with a custom suffix, no staged cache
neurogen preprocess my-dataset --no-cache \
    --op "byte-encoding:cols=abstract,suffix=_raw"
```

Code: src/neurogen/apps/preprocess.py, src/neurogen/apps/preprocess_ops.py,
src/neurogen/apps/preprocess_listing.py,
src/neurogen/data/preprocess/pipeline.py

## describe

Dataset profiling. The app always logs every dataset column and its dtype as a
readable table at INFO, rendered and colourised by the logger's `RichHandler`.
It then prints statistics over the columns chosen with `--column`, which is
comma-separated and repeatable.

`--bucket` buckets the values by range. A time window can filter the rows,
through `--start-time` and `--end-time` on `--time-col`, and `--filter-expr`
takes a raw Polars expression. All of this runs on any runtime.

A random row sample is printed after the statistics. `--sample`/`-n` sets the
row count, 10 by default, and `0` disables it. Sampling uses `--column` when
given and all columns otherwise.

Each sampled row is a separate segment. A bright coloured separator and a
`Sample i/n` header come first, then the selected columns stacked vertically.
Each value sits on its own line with a dim `dtype=` descriptor, plus
`charlength=` for string values, and a subtle dim separator sits between
columns. Values print in full up to `--char-limit`/`-cl` characters, 500 by
default, and truncation adds `…`. Embedded newlines render as `↵` and nulls as
`null`.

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
sweep spec from the project's `<package>/config/tune.py`. The `SWEEPS` mapping
goes from a config variable name to the values to sweep, in declaration order.
The app validates the spec strictly, then renders one temp instance config per
cartesian-grid combination.

`neurogen init` scaffolds a spec with an example `builtin_example`
sweep over `BATCH_SIZE` and `LR`. The spec and the base configs it targets
resolve from the project, so the same project experiment can be swept without
editing the installed package. A sweep needs a project, because builtin
experiments have no project-owned spec.

Each combination launches the real `train` CLI as a subprocess under a tune
parent MLflow run. The parent is `tune-<experiment>` by default, or `--name`,
or an existing run attached with `--parent-id`. Launches are sequential.
`--runtime`, `--gpu`, `--progress`, `--tracking-uri`, and `--artifact-uri` are
forwarded to train, and `--compile` is not. A child launch that exits non-zero
is logged as an error and the sweep continues with the remaining launches;
when the last one finishes, the command exits 1 if any launch failed.

`--config` names the base instance config the sweep reads and splices, using
the same forms as `train`. Without it, the experiment's imported base config
is used. A remote base config is fetched once by the tune process; each child
train process receives a local temporary `--config` path, so it does not refetch
the base over the network. The parent run tune creates and each sub-parent
carry the base config's `config.source` and `config.sha256` tags, and each
child carries the source and digest of its rendered temporary config. When
`--parent-id` attaches the sweep to an existing run, that run keeps its
existing tags; the sub-parents and children still carry the new provenance.

The early-stopping flags are validated against the base config and forwarded to
every launch. They are `--early-stop`, `--early-stop-threshold`,
`--early-stop-patience`, `--early-stop-mode`, `--early-stop-auto-parent`,
`--early-stop-parent-id`, and `--early-stop-run-name`. See the
[train early-stopping section](apps.md#early-stopping). Temp config files are
deleted after each launch.

`--dry-run` prints the resolved run count and every run name, and touches
nothing. With `--samples N`, each combination gets a sub-parent run and N train
launches named `<combination>-sample-1` to `<combination>-sample-N`. Sample 1
keeps the base seed; sample i sets `seed = <base seed> + i - 1`.
Unseeded experiments, whose base config declares `seed = None`, reject a sweep,
because tuned replicates that differ only by runtime nondeterminism are
meaningless. An unknown spec variable or a non-literal assignment fails at
load time, before anything launches.

Eval and resume rebuilds re-execute the experiment file against the base
config. Tuned values therefore do not survive them until the eval pipeline
learns to fetch config artifacts. The per-run `config_override.py` artifact is
the mitigation and the data source for that future fix.

Code: src/neurogen/apps/tune.py, src/neurogen/config/tune_spec.py

## eval

Evaluates a trained run over sliding time windows. It requires an MLflow
`--run-id` and `--epoch` to load the checkpoint from, plus a window spec:
`--start-date`, `--interval` in years, and an optional `--end-date`.

Omitting `--start-date` skips windowing and runs one evaluation pass over the
whole validation split. That form takes `--interval` or `--end-date` only.

The app builds an `EvalJob`. `LocalRuntime.run_eval` creates the eval run
client-side, named `<experiment>-EVAL`, or `eval-<run_id>` for a project
experiment, then runs `run_eval_pipeline` locally.

For each window the pipeline slices the validation dataset with `with_window`
and runs one eval epoch through the Engine. It logs metrics and prediction
exports as `exports/<year>` MLflow artifacts on the eval run. A dateless single
pass reuses the experiment's own `val_loader` and logs one window as
`exports/full`.

The experiment file and checkpoint are read through artifact processors. The
experiment file is fetched by its fixed name, so the exact training config is
reproduced without CLI re-specification.

`--artifact-uri` overrides both the experiment file and checkpoint source for
one eval, with `mlflow://` or `s3://<bucket>[/<prefix>]`. When it is omitted,
eval fetches `config_override.py` from MLflow using `--run-id` and the tracking
URI, parses the `ARTIFACT_URI` it records, and reads artifacts from there. That
fetch is metadata bootstrap, not a checkpoint-backend fallback. If the run has
no config artifact or no recorded URI, eval fails and names `--artifact-uri`;
it never silently defaults to MLflow. An `s3://` read stack tries S3 first and
falls back to the run's MLflow mirror with a log line.

`--config` overrides the downloaded experiment's config module for one eval,
using the same source forms as `train`; without it the base config is used. The
dataset must satisfy the `WindowedDataset` protocol, which the shipped
`TextSequenceDataset` does. `--no-gpu` forces CPU, and `--clean-up` deletes temp
files afterwards.

`--interval-unit` (default `y`) sets the unit of the interval quantity, and
years are the only unit the pipeline accepts. `--prefix` (default empty)
prefixes the MLflow run name. `--temp-dir` (default `./.temp/`) is the folder
for temp data. `--dry-run` (default off) pins the dataset subsample to 512.

With `--runtime modal`, `ModalRuntime.run_eval` creates the eval run
client-side, with the same `<experiment>-EVAL` naming. It maps the job onto the
Modal volumes, which hold the staged dataset and the checkpoint scratch. It
then spawns a `ModalEvalGPU` container that runs the identical pipeline
headless.

The call returns immediately with the eval run id and the Modal FunctionCall
id. Follow the job with `modal.FunctionCall.from_id(<id>).get()`. Exports land
as `exports/<year>` artifacts on that run either way.

Project experiments run remotely. The downloaded experiment artifact executes
under its real project module name, so relative imports resolve against the
installed project wheel while the bytes still come from the training run. Eval
resolves the canonical project wheel from `<project>/dist/` and warns rather
than fails when it is missing or stale. It tags the eval run with the actual
project name, version, and wheel digest, plus `project.expected_*` values when
they differ from the training run's identity. See
[modal-runtime.md](modal-runtime.md#deploy-the-project-image).

Code: src/neurogen/apps/eval.py, src/neurogen/training/pipeline/eval.py,
src/neurogen/data/datasets/types.py

## train

Main training entry point. The app reads the experiment file's bytes into a
`TrainJob`. `LocalRuntime.run_train` creates the MLflow run client-side, then
`run_train_pipeline` loads the experiment from those bytes and compiles the
model. It restores state when resuming, restores the checkpointed RNG state,
and runs `engine.fit()` inside the pre-created run.

### Naming

`--name` sets the run name explicitly. `--suffix` produces
`<ModelClass>-<suffix>`. Exactly one of the two is required. The final name is
applied inside the pipeline, once the model class is known.

Dataset subsample is a per-experiment config value (`SUBSAMPLE`), not a CLI
flag. The experiment module file and model source file are logged as artifacts,
along with dataset sizes and model class. Checkpoints go through the
experiment's explicitly built artifact processor stack, selected by
`[env].artifact_uri`: MLflow for `mlflow://`, or S3 plus the MLflow mirror for
`s3://`.

### Experiment and config

`--runtime` selects the execution backend and overrides `[runtime].default`.
`--parent-id` nests the run under an MLflow parent run.
`--progress/--no-progress` toggles the Rich bars. `--gpu/--no-gpu` selects the
device.

`--config <spec>` runs the experiment against a caller-selected instance config
instead of the base config module. `--config-file` is removed in 0.9.0; it is
not kept as a hidden alias. Without `--config`, the base config is used: the
module the experiment imports, read from its installed path. For a builtin
experiment that lives in the packaged experiment configs. For a project
experiment it lives at `<project_root>/<package>/config/<stem>.py`. An
experiment with inline config has no module to pin, so it rejects `--config`.

| Form | Meaning |
| --- | --- |
| `path/to/config.py` | local file, resolved relative to the current working directory |
| `file:///path/to/config.py` | local file URI |
| `https://host/path` | HTTP GET |
| `http://host/path` | HTTP GET |
| `s3://bucket/key` | S3-compatible object |
| `mlflow://<run_id>/<artifact_path>` | MLflow run artifact |
| `-` | read bytes from standard input |

The fetched bytes are carried on the `TrainJob`/`EvalJob` and pinned in place
of the base config module for the run. The experiment file's hardcoded config
import therefore resolves to them, including the MLflow `experiment_name` when
the experiment imports it from the config. The bytes are logged onto the run as
the `config_override.py` artifact next to `experiment.py`. A local path that is
not a file raises a parameter error.

This is how `tune` feeds each temp config to its train launches. It also works
for a one-off run against a hand-written or remote config variant.

#### Config credentials

The resolver stays provider-agnostic at the HTTP layer and does not add a
second secret manager. Credentials come from the mechanism each provider or
protocol already uses.

| Source | Credential source |
| --- | --- |
| local path, `file://`, `-` | filesystem permissions and standard input |
| `s3://` | the standard object-store credential chain; endpoint, region, and path style from the project `[source.s3]` bootstrap or the AWS environment |
| `mlflow://` | existing `MLFLOW_TRACKING_TOKEN` or `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` |
| `http(s)://` | one optional generic header pair |

`mlflow` and `boto3` are core dependencies. The `s3://` resolver still reports
a clear install hint if `boto3` is missing from a partial install.

For `http(s)://`, set both `NEUROGEN_CONFIG_AUTH_HEADER` (the header name, such
as `Authorization`) and `NEUROGEN_CONFIG_AUTH_VALUE` (the value, such as
`Bearer <token>` or an API key). Both variables must be set together. If only
one is set, resolution fails before any request with an error naming both. The
header name is not secret; the header value is secret and is never logged.

For Cloudflare R2, use the standard object-store environment:
`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optional `AWS_SESSION_TOKEN`,
`AWS_REGION` or `AWS_DEFAULT_REGION`, and `AWS_ENDPOINT_URL` or
`AWS_ENDPOINT_URL_S3`. Set the endpoint to
`https://<account>.r2.cloudflarestorage.com` and `AWS_REGION=auto`. R2 is not a
separate `r2://` scheme. A presigned URL needs no header; its query string is
redacted everywhere and the URL is never echoed on failure.

An `s3://` settings or `--config` fetch needs transport settings as well as
credentials. The document cannot name its own endpoint before it is read, so
the project `config.toml` `[source.s3]` table supplies the bootstrap: its
`endpoint_url`, `region`, and `path_style`. `AWS_ENDPOINT_URL_S3` or
`AWS_ENDPOINT_URL` overrides the endpoint, and `AWS_DEFAULT_REGION` or
`AWS_REGION` overrides the region; the environment wins over the project
table. A custom endpoint with no configured `path_style` is addressed
path-style. These fetches use a 10 second connect timeout, a 30 second read
timeout, and three attempts, so an unreachable endpoint fails before any run
starts. In a bare image with no project `config.toml`, set the AWS endpoint
and region variables explicitly.

#### Fetch venue

The process that constructs the job fetches the config, so config credentials
never enter the image or payload.

| Venue | Fetch location | Reason |
| --- | --- | --- |
| local | the CLI process | no extra transport |
| Modal | the dispatching client, before `spawn` | config credentials stay out of the image and payload |
| generic image or Vast | the CLI process inside the container | the container is the process that builds the job |

An HTTP GET follows at most three redirects and never forwards the auth header
across an origin change. The response is capped at 1 MiB, with a 10 second
connect and 30 second read timeout, and TLS certificates are verified. There is
no opt-out flag in 0.9.0.

A source location is normalised and redacted before it enters a job, tag, or
log line. Local paths and `file://` become an absolute `file://` URI, stdin
becomes `stdin`, and remote URIs drop their query string and userinfo, so a
presigned URL keeps its path but never its signature. Runs are tagged with the
dotted provenance tags `config.source` and `config.sha256`, plus `type=train`,
`type=eval`, or `type=tune`. The digest records drift after a run; no pre-run
digest check or signature verification runs in 0.9.0.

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

`epochs` is the absolute final epoch, not the number of epochs this invocation
runs. When resuming, keep the original final epoch in the config; the loop runs
from the resolved `start_epoch` through `epochs` inclusive.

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
`ModalTrainGPU` container running the identical pipeline headless. It
returns immediately with the MLflow run id and the Modal FunctionCall id.
Checkpoints written in the container go through the experiment's artifact
processors, so a Modal-trained run resumes locally when the artifact URI is
reachable from the local process. The compile mode is forwarded to the
container unchanged, and experiment files are untouched. The job carries the
framework version and the project name, version, and wheel digest resolved from
`<project>/dist/`. Train raises before dispatch when the canonical project wheel
is missing, and the container raises when the deployed identity differs; the
error names `neurogen deploy`. See
[modal-runtime.md](modal-runtime.md) for the settings and the volumes.

Code: src/neurogen/apps/train.py, src/neurogen/training/pipeline/train.py,
src/neurogen/runtime/modal_runtime.py, src/neurogen/config/experiment_configs/

## cache

`neurogen cache` manages the shared dataset IPC cache and any staged S3
dataset sources.

- `cache list` prints the cached datasets, including remote source identity,
  staged size, and object count for S3-staged caches, with `--experiment` and
  `--json`.
- `cache build` warms the caches for the resolved experiment. An S3 dataset is
  staged while the experiment's datasets are constructed, so a staging failure
  aborts the command before that dataset's IPC cache is written.
- `cache remove` deletes staged files and the IPC cache for the selected
  caches, with `--all`, `--name`, `--experiment`, `--yes/-y`, and `--dry-run`.
  It keeps staging shared by a remaining cache and never deletes remote
  objects.

See [data-pipeline.md#datasets](data-pipeline.md#datasets) for the cache
layout.

Code: src/neurogen/apps/cache.py, src/neurogen/data/datasets/ipc_cache.py

## deploy

`neurogen deploy` builds the framework and project wheels and deploys them as
one Modal image and one app. It auto-detects a project from `neurogen.toml` or
a `[tool.neurogen]` table in `pyproject.toml`, or uses the root `--project`
option. Deploying outside a project fails; there is no builtin-only deploy and
no `--with-project` flag. It needs the `modal` extra and a one-time
`modal token new`.

The `build` frontend is a core dependency, so `python -m build` is available
without a separate install step. `--wheel` is only for the framework wheel; a
project wheel belongs on `--project-wheel`.

Flags:

- `--wheel PATH` installs a prebuilt framework wheel instead of building one
  from the running checkout. It must provide the `neurogen` distribution and
  its version must equal `neurogen.__version__`.
- `--project-wheel PATH` stages a prebuilt project wheel instead of building
  one. It is validated against `pyproject.toml` and the project marker package,
  then copied to `<project>/dist/`.
- `--env`, `--tag`, and `--strategy` are forwarded to `modal deploy`.

The project `pyproject.toml` is the deploy manifest. It must declare a static
`[project].name`, static `[project].version`, a non-dynamic
`[project].dependencies` list (it may be absent), and `[build-system].build-backend`. `uv.lock` is not
read; optional extras and dependency groups are not installed. Direct
`neurogen` and `torch` entries are excluded because the framework and pinned
torch are installed explicitly.

Local dependencies are PEP 508 `file://` direct references or
`[tool.uv.sources]` path entries. They are built recursively, checked for
cycles and duplicate names, and written to `<project>/dist/` alongside the
project wheel. Editable and git dependencies are rejected. Existing wheels for
the project distribution are replaced; unrelated wheels in `dist/` are kept.

The image installs base, pinned torch from `[runtime.modal]`, external project
requirements, the framework wheel, local dependency wheels with `--no-deps`,
and the project wheel with `--no-deps`. No project source tree or project
`config.toml` is copied. The app name resolves from `[runtime.modal].app_name`,
then the project distribution name, then `neurogen`.

Project name, version, and wheel digest travel in train/eval jobs. Train
refuses a mismatch; eval warns and continues and records both identities. The
digest is also logged on the run as `project.sha256`.
See [README.md#deploy-to-modal](../README.md#deploy-to-modal) and
[modal-runtime.md](modal-runtime.md#deploy-the-project-image).

Code: src/neurogen/apps/deploy.py, src/neurogen/image/

## image

`neurogen image export` writes a portable Docker build context for the project,
plus a manifest that records every input. It builds the framework and local
dependency wheels, snapshots the project source, and renders files. The
subcommand is `export`, not `build`, because no builder runs. Nothing is
pushed to a registry, and no provider job or instance is created. The context
is meant for
`docker build` or a provider build service. See
[image-deployment.md](image-deployment.md) for the build, push, and provider handoff, with Vast as a worked example.

An export needs a project, discovered from `neurogen.toml`, a `[tool.neurogen]`
table in `pyproject.toml`, or the root `--project` option. Exporting outside a
project fails with the same project discovery error as `deploy`. The project
`pyproject.toml` is validated as for `deploy`: a static `[project].name`, a
static `[project].version`, a non-dynamic `[project].dependencies` list, and
`[build-system].build-backend`.

Image settings come from the `[image]` section of the machine settings
document, or of the `--settings` document. `[image]` is independent of
`[runtime.modal]`: it does not fall back to the Modal torch pin or base image,
and a missing section fails the export even when the flags supply every value.

### Image flags

| Option | Default | Purpose |
| --- | --- | --- |
| `--output` / `-o DIR` | `dist/images` | Parent directory for image exports. Each image is written to `<output>/<tag>/`. The output cannot be the project root, the working directory, or an ancestor of the working directory |
| `--framework` | `auto` | `auto` builds the local checkout wheel when one is found and otherwise installs `neurogen==<running version>` from PyPI. Any other value is rejected, because a prebuilt wheel belongs on `--framework-wheel` |
| `--framework-wheel PATH` | none | Use a prebuilt framework wheel. Its version must equal the installed `neurogen` version |
| `--requirements PATH` | none | Replace the requirements generated from `pyproject.toml` with this file |
| `--python VERSION` | `[image].python_version` | Image Python version, for example `3.12` |
| `--base-image IMAGE` | `[image].base_image` | Base image reference |
| `--torch SPEC` | `[image].torch_version` | Torch pin, for example `2.6.0+cu124` |
| `--torch-index-url URL` | `[image].torch_index_url` | Wheel index for the torch pin |
| `--platform PLATFORM` | `[image].platform` | Target platform, for example `linux/arm64` |
| `--cuda-version VERSION` | `[image.cuda].version` | CUDA toolkit version recorded in the tag and manifest, for example `12.4` |
| `--cuda-home PATH` | `[image.cuda].home` | CUDA toolkit container path, for example `/usr/local/cuda` |
| `--cuda-arch ARCH` | `[image.cuda].architectures` | CUDA compute architecture for native kernels, repeatable. Replaces the table list when supplied |
| `--cuda-max-jobs N` | `[image.cuda].max_jobs` | Maximum parallel native compile jobs |
| `--mamba-package PACKAGE` | `[image.mamba].packages` | Native package to build against the image torch/CUDA, repeatable. Replaces the table list when supplied |
| `--mamba-no-build-isolation/--mamba-build-isolation` | `[image.mamba].no_build_isolation` | Build mamba packages against the image environment or an isolated one |
| `--apt-package PACKAGE` | `[image].apt_packages` | Extra apt package, repeatable. Replaces the section list when supplied |
| `--exclude PATTERN` | `[image].exclude` | Project snapshot exclusion pattern, repeatable. Replaces the section list when supplied; the default exclusions always apply, and an in-project `--output` parent also adds generated-artifact excludes scoped to that parent |
| `--env KEY=VALUE` | none | Image env value, repeatable. Merges with `[image.env]` and wins on a shared key |
| `--label KEY=VALUE` | none | Image label, repeatable. Merges with `[image.labels]` and wins on a shared key |
| `--tag REF` | none | Repository prefix, or an exact `repo:tag` reference |
| `--force` | off | Replace a non-empty image output directory |

A CLI scalar replaces its section value only when the flag is supplied. A
repeated `--env` or `--label` key uses the last occurrence.

### Image settings

`[image]` is required for an export. An unknown key is rejected with the key
name in the message.

| Key | Default | Meaning |
| --- | --- | --- |
| `base_image` | required | Base image reference. Any reference is accepted, and the builder does not inspect the image |
| `python_version` | required | Image Python version. It must look like `3.12`; the builder validates this string, not the base image's Python version |
| `platform` | `linux/amd64` | Target platform |
| `torch_version` | none | Torch pin installed before the requirements. Without it the image carries no torch layer |
| `torch_index_url` | none | Index for the torch pin. It is required when `torch_version` carries a `+` tag, because PyPI has no local-tag wheels |
| `[image.cuda]` | omitted | Optional table. Its presence enables the CUDA build environment, even when every field uses its default |
| `[image.cuda].version` | none | CUDA toolkit version used to label the tag and manifest, for example `12.4`. It does not install or select the toolkit |
| `[image.cuda].home` | `/usr/local/cuda` | Absolute container path to the CUDA toolkit |
| `[image.cuda].architectures` | empty list | CUDA compute architectures for `TORCH_CUDA_ARCH_LIST`, for example `["8.6", "8.9", "10.0+PTX"]` |
| `[image.cuda].max_jobs` | none | `MAX_JOBS` value for the native build |
| `[image.mamba]` | omitted | Optional table. Its presence requires at least one package and also emits the default CUDA environment when `[image.cuda]` is omitted |
| `[image.mamba].packages` | required when the table is present | Packages built after torch and before project requirements, for example pinned `causal-conv1d` and `mamba-ssm` |
| `[image.mamba].no_build_isolation` | `true` | Build mamba packages against the image torch/CUDA instead of a pip build-isolation environment |
| `apt_packages` | empty list | Apt packages installed after the base image and before torch. Configuring `[image.mamba]` also adds `build-essential` and `ninja-build` |
| `exclude` | empty list | Extra project-snapshot exclusion patterns. They add to the default exclusions, which include VCS data, virtualenvs, caches, build output, logs, `.env`, `.env.*`, and key and database files. When `--output` is inside the project, the generated `context/` directory and `image.manifest.json` under that output parent are excluded there too, not at any depth across the project |
| `requirements` | none | Requirements file that replaces the generated one. A relative path resolves against the project root |
| `[image.env]` | empty table | Image env values, as `KEY = "value"` string pairs |
| `[image.labels]` | empty table | Image labels, as `KEY = "value"` string pairs |

The image also carries the project source snapshot at `/workspace`. Its real
`neurogen.toml` or `pyproject.toml` declaration lets the CLI discover the
project, and `NEUROGEN_PROJECT=/workspace` with `WORKDIR /workspace` makes the
same discovery work when a provider changes the working directory. The package
imports from the snapshot with no `pip install -e` and no project wheel. The
snapshot is writable but container-local: writes disappear when the container
stops, and the next export copies the host tree again. It normally includes
the project `config.toml`, so absolute host paths there do not exist in the
container; use relative paths, a remote URI, or `--settings` instead.

The image always bakes `NEUROGEN_IMAGE_FORMAT=1` and
`NEUROGEN_FRAMEWORK_VERSION=<framework version>`. Both keys are fixed: an
`[image.env]` entry may restate the exact value, but any other value is
rejected. Project identity goes in the
`org.opencontainers.image.title` and `org.opencontainers.image.version` labels,
which the plan adds from `pyproject.toml`; an `[image.labels]` value for either
key overrides it. A dotted label key needs quotes, because an unquoted dotted
key is a nested TOML table:

```toml
[image]
base_image = "python:3.12-slim"
python_version = "3.12"
torch_version = "2.6.0+cu124"
torch_index_url = "https://download.pytorch.org/whl/cu124"
apt_packages = ["git"]

[image.labels]
"org.opencontainers.image.source" = "https://example.invalid/project"
```

### CUDA and native kernels

`mamba-ssm` and `causal-conv1d` need a CUDA development toolkit to compile
their kernels. The exporter does not install the toolkit or inspect the base
image, so choose a CUDA devel base image that provides `nvcc`, CUDA headers, and
CUDA runtime libraries. The image's Python must match `[image].python_version`;
`python:*-slim` alone does not satisfy either requirement.

```toml
[image]
base_image = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"
python_version = "3.12"
torch_version = "2.6.0+cu124"
torch_index_url = "https://download.pytorch.org/whl/cu124"

[image.cuda]
version = "12.4"
home = "/usr/local/cuda"
architectures = ["8.6", "8.9", "10.0+PTX"]
max_jobs = 4

[image.mamba]
packages = ["causal-conv1d==<pin>", "mamba-ssm==<pin>"]
no_build_isolation = true
```

The `[image.cuda]` and `[image.mamba]` tables are optional and leave the
original `[image]` keys unchanged. The Dockerfile sets `CUDA_HOME`, `CUDACXX`,
`PATH`, and `LD_LIBRARY_PATH` before installing torch, then optionally sets
`TORCH_CUDA_ARCH_LIST` and `MAX_JOBS`. With the default no-build-isolation, it
installs `ninja`, `packaging`, `wheel`, and `setuptools`, then installs the
mamba packages in the configured order. Keep `causal-conv1d` before
`mamba-ssm`; its optimized convolution path is a dependency, not an optional
extra. The resolver adds `build-essential` and `ninja-build` when
`[image.mamba]` is configured.

`[image.cuda].architectures` is optional; when omitted, torch chooses its
default architecture list for the installed CUDA build. Set it to cover every
target GPU, because a kernel built only for one compute capability fails to
load on another. A `[image.cuda]` table alone enables the CUDA environment,
including when it only sets defaults; `[image.mamba]` alone also emits the
default CUDA environment. The generated tag records the configured CUDA
version and an architecture slug, but use an exact `--tag` when the base image
or build inputs vary outside those fields.

`[image.mamba].no_build_isolation` defaults to `true` so pip builds against the
same torch/CUDA ABI that remains in the image. Isolated builds may install a
different torch and leave an extension that cannot be imported. Setting
`no_build_isolation = false` requires the `packages` list in the same table. If
`[image.mamba]` is set with a non-CUDA torch pin, whether CPU or ROCm, the
export fails before writing the context. An explicit requirements file or a
generated project dependency that contains `torch` is also rejected when
`[image.mamba]` is configured; keep torch in `[image].torch_version`.

The CUDA variables are Docker `ENV` values, so they persist in the final image.
`LD_LIBRARY_PATH` matters when mamba imports its compiled extension. Do not put
`PATH` or `LD_LIBRARY_PATH` expansion in `[image.env]`; that table treats values
literally. Use the `[image.cuda]` table instead.

The export command still does not build the image or prove the extension
imports. Run a Docker smoke test after `docker build`, and use a GPU runtime for
a real kernel test.

### Output

`--output` names the parent directory for the image collection and defaults to
`dist/images`. One invocation writes one image variant into a directory named
after its tag. The output cannot be the project root, the working directory,
or an ancestor of the working directory. A non-empty image directory is
refused unless `--force` is passed. The tree is staged in a temporary directory beside the image directory
and renamed into place, so a failed export leaves the previous image directory
unchanged. The default `dist` exclusion covers the default output parent.
Only an in-project `--output` parent gets scoped generated-artifact excludes:
for each image directory below it, the snapshot drops `context/`,
`image.manifest.json`, and leftover `.<tag>.tmp-*` and `.<tag>.replaced-*`
staging directories. The whole output parent is not excluded, and the
generated `context` and `image.manifest.json` exclusions are scoped to that
output parent rather than applied at any depth across the project.

```text
OUT/
  <tag>/
    image.manifest.json
    context/
      Dockerfile
      .dockerignore
      neurogen-<version>-py3-none-any.whl
      <local-dependency>-<version>-py3-none-any.whl
      source/
        neurogen.toml
        pyproject.toml
        <package>/
      requirements.txt
```

`OUT` defaults to `dist/images`, resolved from the working directory. Different
tags collect under the same parent, so repeated exports do not overwrite each
other. The tag is the directory name; an exact `--tag repo:tag` uses its final
tag component.

The framework wheel is absent when the source is PyPI, and `requirements.txt`
is present only when the plan has a requirements source. `source/` is the
writable project snapshot: the real project marker or `pyproject.toml`, the
package, and the other project files that are not excluded. It normally
includes `config.toml` and the instance configs. The generated `.dockerignore`
denies every path and then allows the wheels, `source/`, `requirements.txt`,
`.dockerignore`, and `Dockerfile`. The build command the output is meant for
is:

```console
docker build -t <image> OUT/<tag>/context
```

The Dockerfile installs the base image, the apt packages, the CUDA build
environment when configured, the pinned torch, the mamba build prerequisites
and packages when configured, the project requirements, the framework wheel or
`neurogen==<version>` source, and the local dependency wheels with `--no-deps`.
It then copies the project snapshot to `/workspace`, sets
`NEUROGEN_PROJECT=/workspace`, and uses `/workspace` as the working directory.
It never copies a generated marker or installs a project wheel. The image has no `ENTRYPOINT`, and its default `CMD`
blocks, so a start with no command stays up for the provider's start script. A
provider command replaces the default and runs as PID 1, so it names the
program: `neurogen train --name smoke`. Experiments travel with the snapshot,
and the real project declaration keeps their bare names resolvable.

A successful export echoes one line per resolved input, then the reference, the
platform, the secret check result, the image directory, the manifest path, and
the `docker build` line:

```text
framework: source=checkout version=0.13.0 wheel=neurogen-0.13.0-py3-none-any.whl
project: name=demo version=0.1.0 mode=source wheel=- source=files=12 bytes=3456
requirements: source=generated entries=3
cuda: version=- home=- arch=- max_jobs=-
mamba: packages=0 no_build_isolation=-
image: demo-image:0.13.0-py3.12-torch2.6.0-cu124
platform: linux/amd64
secret check: ok
output: dist/images/0.13.0-py3.12-torch2.6.0-cu124
manifest: dist/images/0.13.0-py3.12-torch2.6.0-cu124/image.manifest.json
docker build -t demo-image:0.13.0-py3.12-torch2.6.0-cu124 dist/images/0.13.0-py3.12-torch2.6.0-cu124/context
```

### Requirements

Project requirements come from the static `[project].dependencies` list. The
precedence is:

| Rank | Source |
| --- | --- |
| 1 | `--requirements PATH` |
| 2 | `[image].requirements` |
| 3 | Generated from `[project].dependencies` |

An explicit file replaces the generated file and does not add to it.
`neurogen`, `torch`, and the local dependency names are excluded from the
generated file, because the framework, the torch pin, and the local dependency
wheels are installed explicitly. The builder runs no resolver and reads no
`uv.lock`, optional extras, or dependency groups.

Every requirements entry must be installable from an index. A local path, an
editable install, a direct reference, a pip option line such as `-r` or
`--index-url`, or a git reference without a full 40-character commit SHA is
rejected before any output is written.

### Image tag

The default repository is `<project>-image`, from the normalised project
distribution name. The generated tag is
`<framework>-py<python>-torch<torch>-<accelerator>`, with `+` in the torch
version replaced by `-`:

```text
demo-image:0.13.0-py3.12-torch2.6.0-cu124
demo-image:0.13.0-py3.12-torch2.6.0-rocm6.2
demo-image:0.13.0-py3.12-torch2.6.0-cpu
demo-image:0.13.0-py3.12
demo-image:0.13.0-py3.12-torch2.6.0-cu124-cuda12.4-arch8.6-8.9-10.0ptx
```

The accelerator comes from the torch local tag, then from the last path
segment of the torch index URL, then from a `cpu` default. Without a torch pin
the tag ends at `-py<python>`. A configured CUDA version appends
`-cuda<version>`; configured architectures append `-arch<slug>`, where each
architecture is lowercased, `+` is removed, and other punctuation except dots
is removed (`8.6` stays `8.6`, `86` stays `86`, and `10.0+PTX` becomes
`10.0ptx`). A platform other than
`linux/amd64` appends its architecture, so `linux/arm64` yields
`...-torch2.6.0-cu124-arm64`.

`--tag REF` is exact when the last path segment of `REF` contains a colon, and
a repository prefix otherwise. A prefix keeps the generated repository and tag:
`--tag registry.example.com/team` yields
`registry.example.com/team/demo-image:<generated tag>`. An exact reference is
used unchanged: `--tag registry.example.com/team/demo:custom` yields
`registry.example.com/team/demo:custom`. The test is the last path segment, so
a registry host with a port and no repository, such as
`--tag registry.example.com:5000`, is read as an exact reference too. The
generated tag does not encode the project version or the base image; use an
exact `--tag` when those variants need distinct tags.

### Manifest

`image.manifest.json` sits next to `context/` and has a fixed schema version of
`1` and a fixed key order. It records the image reference, the platform, the
framework source kind and version, the framework wheel filename and SHA-256,
the project name, version, and mode, the project source snapshot path, file
count, byte count, digest, and applied exclusions, the requirements source and
SHA-256 (or `null` when the run has no requirements source), the Python, torch,
accelerator, and base image values, the CUDA and mamba inputs when configured,
the install order, and the env and label names. The CUDA object records the
version, home, architectures, max jobs, and build env key names; the mamba
object records package pins and the build-isolation choice. Values are never
recorded. A PyPI framework source records `null` for
its wheel filename and SHA-256, and the project wheel fields are `null` for a
source snapshot. Filenames are relative. The manifest holds no timestamp,
absolute path, config byte, secret value, or presigned URL, so identical
inputs produce an identical manifest.

### Secret guard

The builder rejects an env or label entry whose name ends in `_TOKEN`,
`_SECRET`, `_PASSWORD`, or `_KEY`, or starts with `AWS_`, when it carries a
non-empty value. It also rejects URL userinfo in an env value, a label value, a
requirements entry, the torch index URL, and the base image. The manifest
records env and label names, never values, and the checks log a result without
a value. There is no escape hatch.

### Known limits

The builder does not invoke a builder, push an image, or submit a provider job
or instance. OCI and Docker archive output are not available, and the context
needs an external Docker-compatible builder. The image contains no dataset or
checkpoint. It carries a writable, container-local snapshot of the project
source at `/workspace`, not a project wheel or an editable install. The
snapshot normally includes the project `config.toml`, so absolute host paths
in that file do not resolve in the container. The package must use the flat
layout, `<package>/__init__.py` at the project root; a `src/` layout fails the
export. The builder does not inspect the base image Python, CUDA, or ROCm
versions, so torch and base image compatibility remain operator
responsibilities. It does not install a CUDA toolkit: a CUDA devel base image
must provide `nvcc` and the CUDA development libraries. The package is checked
for presence at export time, but import verification, including any mamba
extension, stays a separate Docker smoke test.

Code: src/neurogen/apps/image.py, src/neurogen/image/plan.py,
src/neurogen/image/resolve.py, src/neurogen/image/dockerfile.py,
src/neurogen/image/context.py

## Troubleshooting

The table lists the errors the CLI and the pipelines raise most often. Each
message is quoted from the code that writes it.

| Message or symptom | Cause | Fix |
| --- | --- | --- |
| `No experiment selected. Use --experiment/-e or set 'experiment' in the project config.toml` | No `-e` flag was passed and `config.toml` sets no `experiment` key. | Pass `-e`, or set `experiment` in `config.toml`. |
| `No neurogen project found for experiment <name>` | The name is a project experiment and no project marker was found. | Run the command inside the project, pass `--project`, or name a builtin as `neurogen:<name>`. An exported image built before the source snapshot change needs a rebuild. |
| `[env].artifact_loc was removed; use [env].artifact_uri with mlflow:// or s3://<bucket>[/<prefix>]` | The project config still sets the retired artifact key. | Rename the key to `artifact_uri` and set `mlflow://` or `s3://<bucket>[/<prefix>]`. |
| `No artifact URI recorded for run <run_id> and none supplied` | Eval found no `--artifact-uri` and the run's config artifact records no `ARTIFACT_URI`. | Pass `--artifact-uri`; runs before 0.12.0 have no recorded URI. |
| `Artifact URI '<uri>' requires [source.s3].endpoint_url in machine settings` | Eval resolved an `s3://` artifact URI without the S3 transport section. | Add `[source.s3].endpoint_url`, `region`, and `path_style` to `config.toml` or the `--settings` document. |
| `s3:// artifact_uri requires [source.s3].endpoint_url in machine settings` | A builtin experiment resolved an `s3://` artifact URI without the S3 transport section. | Add `[source.s3].endpoint_url`, `region`, and `path_style` to `config.toml` or the `--settings` document. |
| `Source resolution failed.` with `reason: endpoint_url: Field required` | A dataset `loc` uses `s3://` without `[source.s3].endpoint_url`. A settings or `--config` fetch does not use this handler: it falls back to the AWS endpoint environment. | Add `[source.s3].endpoint_url` to the project `config.toml`, or set `AWS_ENDPOINT_URL_S3` or `AWS_ENDPOINT_URL`; the bucket and prefix come from the dataset `loc`. |
| `Source resolution failed.` with `reason: base_dir: Field required` (or `base_dir: Value error, base_dir is required` for a blank value) | A local source was selected and `[source.local].base_dir` is unset or empty. | Set `[source.local].base_dir`, or select a `modal:` or `s3://` loc so the local section is not used. |
| `Source resolution failed.` with `reason: dataset directory does not exist` | The selected backend resolved, but the dataset is absent at that path. | Inspect the reported resolved path, then stage or preprocess the dataset there. |
| `Unknown experiment <name>. Available: [...]` | No builtin module stem matches the name. | Fix the name, or check the printed list. |
| `Unknown experiment <name> in project <package>` | The project package holds no experiment module with that stem. | Add the module under `<package>/experiments/`, or fix the name. |
| `Experiment file not found: <path>` | `-e` named a `.py` path that does not exist. | Check the path, or pass an experiment name instead. |
| `No experiment file found for run <run_id>` | The run carries no `experiment.py` artifact, so eval cannot rebuild it. | Check the run id, or retrain so the run logs the artifact. |
| `--config needs an experiment that imports a config module; <module> has inline config` | `--config` was passed for an experiment that has no config module. | Drop `--config`, or use an experiment with a config module. |
| `neurogen deploy requires a project` | Deploy ran outside a project. | Run it in the project, or pass `--project PATH`. |
| `Project <path> has no pyproject.toml` | The deploy manifest is missing. | Add a buildable `pyproject.toml` with a `[project]` table, or check the project root. |
| `has no [build-system].build-backend` | The project declares no build backend. | Add `[build-system]` with `requires` and `build-backend`. |
| `declares a dynamic version` or `declares dynamic dependencies` | Deploy needs static packaging metadata. | Set a static `[project].version`; keep `[project].dependencies` a plain list rather than dynamic. |
| `is a git dependency` or `is editable; editable dependencies are not supported` | The project declares an unsupported local dependency form. | Replace it with a local path dependency or install it another way. |
| `Wheel <wheel> does not contain the package <package> named in the project marker` | The built or supplied project wheel packages the wrong import name. | Fix the project packaging configuration, or correct the marker package. |
| `No project wheel for <name> in <dist>` | Train was dispatched before the project was deployed. | Run `neurogen deploy` from the project root. |
| `Project wheel <wheel> is version <version> but pyproject.toml declares <version>` | The wheel in `dist/` is stale. | Rerun `neurogen deploy` so the wheel is rebuilt. |
| `Modal container project identity does not match the job` | The deployed project wheel differs from the dispatching client's wheel. | Rerun `neurogen deploy`, then retry train. Eval warns instead. |
| `carries a local tag, so pip cannot resolve it from its default index` | `torch_version` has a `+tag` but `torch_index_url` is omitted. | Set `[runtime.modal].torch_index_url` for a Modal run or `[image].torch_index_url` for an image export, or use a PyPI-resolvable torch version. |
| `One of 'run-name' or 'run-suffix' must be specified` | `train` got neither `--name` nor `--suffix`. | Pass exactly one of `--name` or `--suffix`. |
| `Provide a run id` | `eval` ran without `--run-id`. | Pass `--run-id`. |
| `Provide an epoch to load checkpoint from` | `eval` ran without `--epoch`. | Pass `--epoch`. |
| `load id/epoch only work together` | `--load-id` or `--load-epoch` was given alone. | Pass both, or neither. |
| `Loss is NaN, training collapsed` | The loss became non-finite during a training step. | See [NaN detection](training.md#nan-detection). The run writes a report, and `--diagnose-nan` adds activation capture. |
| `Unknown hf embedder <name>. Available: [...]` | The embedder reference names an HF key that is not registered. | Use a listed key, or register a local embedder as `local:<name>`. |
| `Empty model reference` or `Empty tokeniser reference` | The `embedder=` or `tokeniser=` value is empty. | Give a `<scheme>:<name>` reference or a bare name. |
| `Unknown model scheme` or `Unknown tokeniser scheme` | The reference uses a scheme outside the valid set. | Use `hf`, `local`, or `tf` for a model, and `hf`, `local`, or `builtin` for a tokeniser. |
| `Model reference <ref> is missing a name after scheme` | The reference has a scheme and nothing after the colon. | Add the model or tokeniser name after the colon. |
| `Unexpected ':' in model name` or `Unexpected ':' in tokeniser name` | The reference holds more than one colon. | Keep one `<scheme>:<name>` separator. |
| `neurogen image export requires an [image] section in the machine settings document` | The resolved settings document has no `[image]` table, so the image inputs are unresolved. | Add `[image]` with `base_image` and `python_version` to `config.toml`, or point `--settings` at a document that carries the section. |
| `output root <path> is not empty; pass --force to replace it` | The selected image directory already holds files. | Pass `--force`, or use a different tag or output parent. |
| `--output must not be the project root <path>; choose a directory below it` | `--output` names the project root. | Pass a child directory such as `dist/images`. |
| `--output must name a directory below the working directory, not <path>` | `--output` is the working directory, an ancestor of it, or a path with no basename. | Pass a child directory with a name. |
| `the image must install the client version: framework wheel <wheel> is neurogen <version> but this client is <version>` | An explicit or checkout framework wheel was built by a different `neurogen` version than the running client. | Rebuild the wheel from the installed checkout, or install the matching `neurogen` client. |
| `requirements entry <entry> is a local path; image builds need index requirements such as 'polars==1.38.1'` | A requirements source carries a local path, an editable install, a direct reference, or a git revision without a full commit SHA. | Pin the entry to an index version. Local dependency wheels are built from `pyproject.toml` and installed separately. |
| `image env and label keys must not carry credentials; rename or drop: [...]` | A `[image.env]` or `[image.labels]` name ends in `_TOKEN`, `_SECRET`, `_PASSWORD`, or `_KEY`, or starts with `AWS_`, and carries a value. | Move the credential to the environment or a provider secret, and keep only non-secret names in the image. |
| `image env key '<name>' must not contain URL userinfo` | An env value, label value, requirements entry, torch index URL, or base image embeds a `scheme://user:password@host` URL. | Remove the userinfo from the URL and supply the credential through the container environment. |
| `image env key '<name>' is fixed by the image format and cannot be overridden with '<value>'` | `[image.env]` or `--env` changes `NEUROGEN_IMAGE_FORMAT` or `NEUROGEN_FRAMEWORK_VERSION`. | Drop the entry; the plan sets both keys from the image format version and the framework version. |

Code: src/neurogen/config/loader.py, src/neurogen/apps/train.py,
src/neurogen/apps/eval.py, src/neurogen/apps/image.py,
src/neurogen/image/plan.py, src/neurogen/image/resolve.py,
src/neurogen/image/context.py, src/neurogen/training/strategies/base.py,
src/neurogen/data/preprocess/model_ref.py, src/neurogen/data/tokenisers/ref.py,
src/neurogen/data/preprocess/embed.py
