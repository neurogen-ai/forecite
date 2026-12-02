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

1. Pick an experiment module with `--experiment` (or set it in the project
   `config.toml`). Experiment modules live in `src/neurogen/experiments/`
   (builtin) or in a project package under `<package>/experiments/`, and
   declare the full object graph for a run: model, datasets, samplers,
   DataLoader, loss, strategy, tracker, and checkpoint processor, all validated
   by Pydantic. See [docs/experiments.md](experiments.md).
2. The CLI (`src/neurogen/cli.py`) resolves the experiment and dispatches to a
   Typer subcommand:
   - `preprocess` - clean, tokenise, embed, byte-encode the raw data
   - `describe` - dataset statistics and a random row sample
   - `engineer` - feature engineering pipeline
   - `eval` - config-driven evaluation over sliding windows, JSON export
   - `train` - build everything from the experiment module and hand off to the
     generic Engine, with optional early stopping
   - `tune` - grid sweeps over experiment config values
   - `cache` - list, build, and remove dataset IPC caches
3. The Engine (`src/neurogen/training/engine.py`) runs the epoch/batch loop,
   calling into trackers, checkpointing backends, and callbacks.

Curated public names are exported from `neurogen.api` and, lazily, from
`neurogen`. Everything else, including the training internals and the model
files, is internal and may move in a minor release.

## Layout

- `src/neurogen/apps/` - Typer CLI apps (train, eval, preprocess, describe, engineer, tune, cache, init, deploy)
- `src/neurogen/builders/` - factory helpers for progress bars and run components
- `src/neurogen/config/` - Pydantic schemas, env/runtime config, loader, and the shipped default experiment configs
- `src/neurogen/data/`
  - `datasets/` - custom PyTorch datasets and the Arrow IPC cache
  - `sources/` - pluggable data sources (local filesystem, Modal volume)
  - `samplers/` - binned and portion-based samplers
  - `preprocess/` - cleaning, tokenisation, embedding steps
  - `pipeline/`, `formaters/` - describe/engineer jobs and value formatting
- `src/neurogen/experiments/` - the builtin experiments reachable as `neurogen:<name>`
- `src/neurogen/models/` - model implementations
- `src/neurogen/training/` - the Engine plus losses, optimizers, schedulers, strategies, metric trackers, and checkpointing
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

- [apps.md](apps.md) - the CLI apps: init, preprocess, describe, engineer, tune, eval, train, cache, deploy
- [training.md](training.md) - the Engine loop, strategies, losses, optimizers/schedulers, trackers
- [early-stopping.md](early-stopping.md) - reference baselines, modes, and stop recording
- [modal-runtime.md](modal-runtime.md) - Modal settings, dispatch, and volumes
- [data-pipeline.md](data-pipeline.md) - sources, preprocessing, datasets, samplers, formaters
- [experiments.md](experiments.md) - writing experiment modules: contract, `Experiment` dataclass, worked examples
- [MLflow-Cloud.md](MLflow-Cloud.md) - running a self-hosted MLflow stack for Modal training
- [naming-conventions.md](design/naming-conventions.md) - dataset, batch, and strategy names

## Further reading

- [`README.md`](../README.md) - install and quick start
- [`ROADMAP.md`](../ROADMAP.md) - the post-0.1 line
- [`CHANGELOG.md`](../CHANGELOG.md) - releases, starting at 0.1.0
- [`plans/releases/archive/0.1.0.md`](../plans/releases/archive/0.1.0.md) - the 0.1.0 release plan
