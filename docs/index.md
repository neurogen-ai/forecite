# neurogen

A CLI-driven ML pipeline that forecasts outcomes from text corpora over time.
Built as a hands-on environment for experimenting with NLP forecasting and deep
learning engineering.

## What it does

The pipeline takes text data, preprocesses and embeds it, tracks it across time
windows, then trains and evaluates models to predict future outcomes.
Experiments are tracked with MLflow; builtin jobs can be dispatched to Modal's
serverless GPUs.

## How a run works

1. Pick an experiment module with `--experiment`, or set it in the project
   `config.toml`. Builtin modules live in `src/neurogen/experiments/`, and
   project modules live under `<package>/experiments/`. A module declares the
   full object graph for a run: model, datasets, samplers, DataLoader, loss,
   strategy, tracker, and artifact processor, all validated by Pydantic. See
   [docs/experiments.md](experiments.md).
2. The CLI (`src/neurogen/cli.py`) resolves the experiment and dispatches to a
   Typer subcommand:
   - `preprocess` - run ordered `--op` steps over the raw data: filter rows,
     transform columns, then tokenise, embed, or byte-encode. Builtin and
     project ops resolve through one registry, `--list-ops` prints them with
     their config arguments, and staged intermediates are cached by default
   - `describe` - dataset statistics and a random row sample
   - `engineer` - feature engineering pipeline
   - `eval` - config-driven evaluation over sliding windows, JSON export
   - `train` - build everything from the experiment module and hand off to the
     generic Engine, with optional early stopping
   - `tune` - grid sweeps over experiment config values
   - `cache` - list, build, and remove dataset IPC caches
   - `image` - write a portable Docker build context
3. The Engine (`src/neurogen/training/engine.py`) runs the epoch/batch loop,
   calling into trackers, artifact processors, and callbacks.

Curated public names are exported from `neurogen.api` and, lazily, from
`neurogen`. Everything else, including the training internals and the model
files, is internal and may move in a minor release.

## First run

1. Install with a PyTorch extra. See the
   [install section](https://github.com/neurogen-ai/forecite/blob/main/README.md#install).
2. Scaffold a project with `neurogen init demo`.
3. Enter it with `cd demo`.
4. Train the generated example with
   `neurogen train -e builtin_example --name demo --no-gpu`.

The generated `config.toml` holds the MLflow settings under `[env]`. It sets
`tracking_uri` to `sqlite:///mlflow.db` and `artifact_uri` to `mlflow://`.
The run's params and metrics go to that tracking URI, and its artifacts and
checkpoints go to the destination selected by `artifact_uri`: the MLflow store
for `mlflow://`, or S3-compatible object storage for
`s3://<bucket>[/<prefix>]`. A machine settings document supplied with the root
`--settings` option replaces the project `config.toml`; it accepts a local
path, `file://`, `http(s)://`, `s3://`, or `mlflow://<run_id>/<artifact_path>`.

## Your own data

Run `preprocess` before training. It writes the processed dataset to the
source location. A tokenise or embed op adds the matching column. Point the
experiment module at that dataset name. See
[preprocess](apps.md#preprocess) for the flags and the step specs.

## Glossary

| Term | Meaning |
| --- | --- |
| experiment | The named object graph one run builds, either a builtin `neurogen:<name>` or a project module. |
| experiment module | A module that provides `build(runtime, env)`, returns an `Experiment`, and may import its `experiment_name` from the instance config. |
| instance config | The config module an experiment imports for machine-local values such as batch size, learning rate, and the MLflow experiment name. |
| strategy | The object that runs the training and validation steps for one model, loss, and optimizer. |
| tracker | The object that buffers step outputs and computes an epoch's metrics. |
| Engine | The class that owns the epoch and batch loop and drives the strategy, tracker, and artifact processors. |
| runtime | The backend that executes a job, either in the local process or in a Modal container. |
| source | A backend-specific handler (local, Modal, or S3) that resolves dataset input and ETL output paths. Artifact transport belongs to the artifact processors. |
| staged dataset | A dataset written to the source location and ready for a run. |
| IPC cache | Per-column Arrow IPC files that a dataset reuses instead of rescanning the source. |
| checkpoint | The model, optimizer, scheduler, and RNG state saved at an epoch boundary. |
| artifact processor | Persists checkpoints and named small artifacts to the destination selected by `[env].artifact_uri`. |
| MLflow run | One tracked execution, with a run id, holding params, metrics, and artifacts. |
| reference run | Another run in the same MLflow experiment that supplies an early-stopping baseline. |
| eval window | A date range of the validation split that eval scores as one pass. |
| partition | One slice of a dataset, written as its own file and processed in order. |

## Layout

- `src/neurogen/apps/` - Typer CLI apps (train, eval, preprocess, describe, engineer, tune, cache, init, deploy, image)
- `src/neurogen/builders/` - factory helpers for progress bars and run components
- `src/neurogen/config/` - Pydantic schemas, env/runtime config, loader, and the shipped default experiment configs
- `src/neurogen/data/`
  - `datasets/` - custom PyTorch datasets and the Arrow IPC cache
  - `sources/` - pluggable data sources (local filesystem, Modal volume, S3 staging)
  - `samplers/` - binned and portion-based samplers
  - `preprocess/` - the op protocol and registry, AST-only project op
    discovery, filter and text ops, tokenise/embed/byte-encoding ops, the
    staging run cache, and the pipeline driver
  - `pipeline/`, `formaters/` - describe/engineer jobs and value formatting
- `src/neurogen/experiments/` - the builtin experiments reachable as `neurogen:<name>`
- `src/neurogen/models/` - model implementations
- `src/neurogen/training/` - the Engine plus losses, optimizers, schedulers, strategies, metric trackers, and artifact processors
- `src/neurogen/runtime/` - local vs Modal execution backends
- `src/neurogen/project.py` - project discovery, `config.toml` resolution, importable roots
- `src/neurogen/utils/` - logging, parquet export, component scanning
- `tests/` - test suite

## Tech stack

- Python 3.12-3.13, PyTorch
- MLflow for experiment tracking, Modal for serverless GPU jobs
- Polars for loading (predicate pushdown) and multi-worker serving
- Pydantic for config validation
- Typer + Rich for the CLI

## Docs

**Using neurogen**

- [experiments.md](experiments.md) - writing experiment modules: the contract, `Experiment` dataclass, and worked examples
- [apps.md](apps.md) - every CLI app, flag, and default
- [data-pipeline.md](data-pipeline.md) - sources, preprocessing, datasets, samplers, formaters
- [training.md](training.md) - the Engine loop, strategies, losses, optimizers/schedulers, trackers
- [early-stopping.md](early-stopping.md) - reference baselines, modes, and stop recording
- [modal-runtime.md](modal-runtime.md) - Modal settings, dispatch, and volumes
- [image-deployment.md](image-deployment.md) - build, push, and run the built image on a provider, with a Vast example
- [MLflow-Cloud.md](MLflow-Cloud.md) - running a self-hosted MLflow stack for Modal training

**Design notes**

- [naming-conventions.md](design/naming-conventions.md) - dataset, batch, and strategy names
- [compute-dtype.md](design/compute-dtype.md) - compute dtype policy
- [tracking-stores.md](design/tracking-stores.md) - tracking store boundaries and feed rules
- [lazy-import-boundary.md](design/lazy-import-boundary.md) - which imports stay out of the CLI startup path
- [documentation.md](design/documentation.md) - how these docs are written: one home per fact, the README and CHANGELOG rules

## Project history

- [README.md](../README.md) - install and quick start
- [CHANGELOG.md](../CHANGELOG.md) - user-visible release summaries, newest first
- [plans/releases/0.14.0.md](../plans/releases/0.14.0.md) - open 0.14.0 release record
- [plans/releases/archive/0.13.2.md](../plans/releases/archive/0.13.2.md) - latest archived release record
- [plans/releases/archive/0.13.1.md](../plans/releases/archive/0.13.1.md) - previous release record
- [plans/releases/archive/](../plans/releases/archive/) - release records for 0.1.0 through 0.13.2
- [plans/legacy/legacy-changelog.md](../plans/legacy/legacy-changelog.md) - history before 0.1
- [plans/features/](../plans/features/) - open feature plans
