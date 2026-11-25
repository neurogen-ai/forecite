# Forecite

Welcome to forecite, a CLI-based machine learning framework for
forecasting outcomes from text corpora. It began life as a citation-impact
predictor, but nothing in the pipeline is specific to academic papers:
embed a text dataset, track it across time windows, train, and evaluate.
I built this as a hands-on environment to experiment with NLP forecasting,
while extending my practical knowledge of
Python, software engineering, and deep learning.

The core training loop and data pre-processing are driven entirely by the
CLI and integrate directly with MLflow to track experiments and compare
iterations efficiently. Since v2.0 it is a hybrid local/cloud system:
each experiment is a single self-contained Python module that instantiates its
own models, datasets, samplers, plain torch DataLoaders, strategy, tracker, and
checkpoint processor, and every app runs either locally or on Modal GPUs with
one `--runtime` flag.

# 1. Tech stack and key features
## 1.1 Key features

**Modular experiment architecture.** Self-contained experiment modules under `src/config/experiments/` declare the full object graph for a run. The CLI selects the experiment and delegates the epoch and batch loop to a generic Engine.

**Local or cloud execution.** One `Runtime` interface dispatches every job. Train and evaluate locally, or spawn headless GPU jobs on Modal (`--runtime modal`) against volume-backed data. Checkpoints and metrics land in the same MLflow runs either way.

**Data pipeline.** A pre-processing CLI and custom PyTorch Datasets and DataLoaders form the ETL pipeline. Preprocess supports ordered clean, tokenise, embed, and byte-encoding steps.

**Dataset cache.** Columnar datasets write Arrow IPC caches keyed by their config, so repeated runs skip the rebuild. The `cache` command lists, builds, and removes them.

**Early stopping.** `train` watches one or more metrics and stops when a reference baseline stops improving, with per-metric thresholds, patience, and baseline modes.

## 1.2 Tech stack

* **Core.** Python 3.13 and PyTorch.
* **MLOps.** MLflow for tracking, Modal for deployment, scikit-learn for metrics.
* **Data.** Polars for predicate-pushdown loading and multi-worker serving.
* **Validation.** Pydantic for typed config schemas.
* **Tooling.** Typer for the CLI and Rich for logging.

# 2. Roadmap

The full version-by-version breakdown lives in [ROADMAP.md](ROADMAP.md), and
shipped releases are itemised in [CHANGELOG.md](CHANGELOG.md). In brief:

* **Shipped (v0.2 to v2.6.0):** the project grew from a pre-processing and
  dataloader prototype through the v1.x experiment-architecture and
  runtime-abstraction releases into the current hybrid system. v2.0 brought
  training and evaluation on Modal GPUs, v2.1 rebuilt preprocessing on ordered
  step specs, v2.3 added the retrieval-forecast model and vector store dataset,
  v2.4 expanded query search, v2.5 sped up the CLI and moved instance values
  into per-experiment config files, and v2.6 added early stopping, the dataset
  IPC cache, byte encoding, and describe sampling.
* **Active next** (per [`plans/releases/README.md`](plans/releases/README.md)):
  2.7 production hardening, 2.8 distributed training, and 2.9 remote progress
  tracking are drafted or not yet started.

# 3. Project structure
```text
forecite/
├── config/
│   └── config.toml             # experiment name + [env] machine settings
├── plans/                      # implementation plans
├── production/
│   ├── service.py              # modal inference image
│   └── models/                 # config, architecture, and weights for production models
│       └── examp-model/
│           ├── model/
│           │   ├── arch.py     # architecture and config schema
│           │   └── config.py   # hyperparameter config
│           ├── tokeniser/      # tokeniser (transformers)
│           └── weights/        # model checkpoint (.pt)
├── src/
│   ├── main.py                 # root Typer app: --experiment/-e selection
│   ├── apps/                   # typer CLI argument parsing (train, eval, preprocess, describe, engineer, tune, cache)
│   ├── builders/               # app-side chrome (progress bars)
│   ├── config/
│   │   ├── experiments/        # one self-contained experiment module per experiment
│   │   ├── loader.py           # experiment module resolution/loading
│   │   ├── runtime.py          # RunContext (device/dtype/compile)
│   │   └── env.py              # Env dataclass loaded from config.toml
│   ├── runtime/                # execution backends for local/Modal jobs
│   │   ├── base.py             # Runtime + TextEmbedder protocols
│   │   ├── local.py            # LocalRuntime
│   │   ├── modal_runtime.py    # volumes, GPU embedder, remote job dispatch
│   │   └── factory.py          # build_runtime()
│   ├── data/
│   │   ├── datasets/           # PyTorch datasets
│   │   ├── formaters/          # per-row value transforms
│   │   ├── samplers/           # samplers for PyTorch Datasets
│   │   ├── sources/            # DataSource protocol + local/modal backends
│   │   ├── preprocess/         # clean/tokenise and stage dataset selections
│   │   └── pipeline/           # runtime-agnostic describe/engineer jobs
│   ├── models/                 # PyTorch modules with Pydantic config schemas
│   └── training/
│       ├── engine.py           # owns the epoch/batch loop
│       ├── strategies/         # train/val step logic + configure_optimizers
│       ├── optimizers/         # optimizer specs
│       ├── schedulers.py       # LR scheduler specs
│       ├── losses/             # loss functions
│       ├── tracking/           # metric tracking, calculation, and MLflow logging
│       ├── checkpointing/      # local/MLflow/S3 checkpoint processors
│       └── callbacks/          # early stopping
├── utils/
│   ├── registry.py             # @component marker decorator
│   └── build_helper.py         # regenerates package __init__.py auto blocks
└── forecite                       # CLI entry point (pyproject.toml script)
```

# 4. Quick start
* Clone the repository and install the package with a torch extra. Torch is
**not** a core dependency. It arrives via one of the mutually exclusive
`cpu` / `cuda126` / `cuda130` extras, which `pyproject.toml` wires to the
matching PyTorch wheel indexes for uv. The `forecite` command is
created automatically from the console-script entry point.

**CUDA (NVIDIA GPU):**
```bash
git clone https://github.com/Felix-Noble/forecite.git
cd forecite
uv sync --extra cuda126   # CUDA 12.6 wheels; use --extra cuda130 for CUDA 13.0
uv run forecite train -s smoke --gpu
```

**CPU-only:**
```bash
git clone https://github.com/Felix-Noble/forecite.git
cd forecite
uv sync --extra cpu
uv run forecite train -s smoke --no-gpu
```

**pip equivalents.** pip ignores `[tool.uv.sources]`, so point it at the
PyTorch index explicitly:
```bash
# CUDA 12.6
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install '.[cuda126]'
# CPU
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install '.[cpu]'
```

> For development, `uv sync --extra cpu`, or your GPU extra of choice,
> installs the project editable. Add the `dev` dependency group for pytest
> with `uv sync --extra cpu --group dev`.

* Configure `config/config.toml` with your machine settings:
```toml
experiment = "graph_embed_class"

[env]
tracking_uri = "http://127.0.0.1:5000"
artifact_loc = "/path/to/experiment-tracking/artifacts"

[source]
default = "local"

[source.local]
base_dir = "/path/to/staged/data"

[runtime]
default = "local"
```

* Run the MLflow tracking server. MLflow is installed with the package, so
the project venv already has it:
```bash
mlflow server
```

* Start a training run on CPU using the experiment selected in `config.toml`:
```bash
forecite train -s smoke --no-gpu
```

* Or select an experiment explicitly on the CLI:
```bash
forecite --experiment graph_embed_class train -s smoke --no-gpu
```

* Evaluate a checkpoint over sliding one-year windows. Exports land on the
  eval run as `exports/<year>` MLflow artifacts:
```bash
forecite eval -id <run-id> -e <epoch> -s 1990-01-01 -i 1 --dry-run --no-gpu
```

* Resume any run from its MLflow checkpoint, including runs trained on Modal:
```bash
forecite train -s resume --load-id <run-id> --load-epoch <n> --no-gpu
```

### On Modal

Install the optional extra alongside a torch extra, then fill in the
`[runtime.modal]` section of `config/config.toml`: project, volumes, GPUs,
and timeout. See `config/config.example.toml`. Then preprocess, train, and
evaluate on Modal GPUs with one flag:
```bash
# one-time: authenticate Modal locally
modal token new

pip install '.[modal]'   # or: uv sync --extra cuda126 --extra modal

# deploy the Modal app. Preprocess, describe, and engineer dispatch to the
# deployed app by name; train/eval spawn ephemeral jobs.
modal deploy src/runtime/modal_runtime.py

forecite preprocess --runtime modal --source-backend modal   # stage data onto the Modal volume
forecite --experiment graph_embed_class train -s smoke --runtime modal
forecite eval -id <modal-run-id> -e <epoch> -s 1990-01-01 -i 1 --dry-run --runtime modal
```
The modal runtime only supports the modal *source* backend, so preprocess
must pass `--source-backend modal`, or `--source-volume <name>`, unless
`[source].default` in `config.toml` is already `"modal"`.
Re-deploy after changing `src/` or `config/`. The deploy bakes the current
source tree and config into the container image, and preprocess, describe, and
engineer dispatch to the deployed app by name (`forecite-data`).
Train jobs are spawned fire-and-forget: the CLI prints the MLflow run id and
Modal FunctionCall id and returns immediately. Block until done with
`modal FunctionCall.from_id(<id>).get()`, or watch the run in the MLflow UI.
Checkpoints stream into the same run either way, so cross-runtime resume needs
no extra steps.
