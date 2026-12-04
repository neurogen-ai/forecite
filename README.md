# neurogen

`neurogen` trains and evaluates models that forecast outcomes from text over
time. You embed a text dataset, split it into time windows, train a model, and
evaluate it on each window. MLflow tracks every run. Each app runs on your
machine, or on Modal GPUs with `--runtime modal`.

It started as a citation-impact predictor. Nothing in the pipeline is specific
to academic papers.

## Install

PyTorch is not a core dependency. Pick one extra, `cpu`, `cuda126`, or
`cuda130`, and the extra resolves the matching PyTorch build.

```console
pip install "neurogen[cpu]"
```

With [uv](https://docs.astral.sh/uv/):

```console
uv add "neurogen[cpu]"            # or [cuda126] / [cuda130]
```

`pip` ignores `[tool.uv.sources]`, so install PyTorch from its index first:

```console
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "neurogen[cpu]"
```

For CUDA 12.6, use `whl/cu126` and the `cuda126` extra. For CUDA 13.0, use
`whl/cu130` and `cuda130`. Python 3.12 and 3.13 are supported.

## Quick start

```console
neurogen init demo
cd demo
neurogen train -e builtin_example --name demo --no-gpu
```

`init` writes a project named `demo` with a sample dataset and two
classification examples: `builtin_example` imports only builtin components plus
its config, and `local_example` uses the copied `My*` model, dataset, and
strategy modules. It refuses to overwrite files unless you pass `--force`. It
runs no `git init` and no `pip install`. Pass `--no-examples` for a bare
package, or `--no-gitignore` to leave `.gitignore` alone. The scaffold does not
create a `tokenisers/` directory; add one when you write a custom tokeniser.

## Projects

A project is a directory with a `neurogen.toml` marker, or a `[tool.neurogen]`
table in `pyproject.toml`. The CLI walks up from the working directory to find
it, adds the project root to `sys.path`, and imports experiments by their full
module path. `--project PATH` skips discovery.

```text
demo/
├── neurogen.toml      # project marker
├── pyproject.toml     # dependencies and [tool.neurogen]
├── config.toml        # machine settings
├── data/example/      # generated sample data
└── demo/              # the importable package
```

Dependencies in `pyproject.toml` are yours to install. Packages already in the
environment are importable, because the CLI runs in that environment.

## Experiments

`--experiment` (`-e`) accepts four forms:

| Value | Resolves to |
|---|---|
| `name` | `<package>.experiments.name` in the project |
| `pkg.mod.name` | that dotted module |
| `neurogen:name` | a builtin experiment, such as `neurogen:rhlm` |
| `path/to/file.py` | the file, loaded by path |

A project experiment lives in `<package>/experiments/<name>.py`. It provides
`experiment_name` and `build(runtime, env)`. The name may be assigned in the
experiment or imported from its config; the generated examples keep it in the
config so runs can be redirected without editing code. `build` returns the
run's full object graph: model, datasets, loaders, strategy, tracker, and
checkpoint processor. The contract is in [docs/experiments.md][experiments-doc].

Instance settings, such as batch size, learning rate, and the MLflow experiment
name, live in `<package>/config/<name>.py`. The generated examples import them
as `<package>.config.<name>`. `--config` overrides that module for one run,
including the MLflow experiment namespace. It accepts a local path, `file://`,
`http(s)://`, `s3://`, `mlflow://<run_id>/<artifact_path>`, or `-` for standard
input. `--config-file` is removed in 0.9.0 with no alias. HTTP sources can use
`NEUROGEN_CONFIG_AUTH_HEADER` and `NEUROGEN_CONFIG_AUTH_VALUE`; S3 and MLflow
use their native credential chains. See [docs/apps.md][apps-doc].

Builtins run with no project:

```console
neurogen -e neurogen:rhlm train -s smoke --no-gpu
```

## Writing components

Models, datasets, strategies, and tokenisers are ordinary modules under the
package. An experiment imports them directly:

| Kind | Project location | Builtin location |
|---|---|---|
| Models | `<package>/models/` | `neurogen.models` |
| Datasets | `<package>/datasets/` | `neurogen.data.datasets` |
| Strategies | `<package>/strategies/` | `neurogen.training.strategies` |
| Tokenisers | `<package>/tokenisers/` | `neurogen.data.tokenisers` |

There is no plugin registry and no editable install. The generated
`my_text_scalar_dataset.py`, `my_transformer_class.py`, and
`my_classification_strategy.py` files in the local example carry docstrings
that give the input and output shapes and dtypes. Read them before writing your
own.

Builtin components include `TextSequenceDataset`, `TextScalarDataset`,
`TextSequenceStrategy`, `ClassificationStrategy`, and
`BinaryCrossEntropyLoss`. [docs/experiments.md][experiments-doc]
shows how they fit together.

## Machine settings

`config.toml` sits at the project root, next to the marker. The table lists the
keys that matter most. The generated value is what `init` writes, when it writes
one. The full list is in [config/config.example.toml][config-example].

| Key | Meaning | Generated value |
|---|---|---|
| `experiment` | Experiment to use when `--experiment` is omitted | none |
| `[env].tracking_uri` | MLflow store: a SQLite path or an HTTP server URL | `sqlite:///mlflow.db` |
| `[env].artifact_loc` | Where MLflow writes artifacts and checkpoints | `./artifacts` |
| `[source].default` | Dataset backend when `--source-backend` is omitted: `local` or `modal` | `local` |
| `[source.local].base_dir` | Directory that local dataset names resolve under | `./data` |
| `[source.modal].volume` | Modal volume for dataset names. Must match `[runtime.modal].staged_volume` | none |
| `[runtime].default` | Execution backend: `local` or `modal` | `local` |
| `[runtime.modal]` | Modal app name, torch build, GPUs, volumes, timeout, secrets, and tracking override | app name, torch pin, and torch index |
| `[models.<name>]` | Local embedder with `config`, `code`, `weights`, and `tokenizer` paths, used as `local:<name>` | none |

Without a project, the library defaults apply: `sqlite:///mlflow.db` for
tracking, `/tmp/artifacts` for artifacts, and no Modal section. A Modal run
therefore needs a project. The Modal keys are in
[docs/modal-runtime.md][modal-doc].
Projects from before 0.1 may keep the file at `config/config.toml`.

For a hosted MLflow server, follow
[docs/MLflow-Cloud.md][mlflow-cloud].

## CLI apps

Root options such as `--experiment` and `--project` go before the subcommand:

```console
neurogen -e builtin_example train --name run-1 --no-gpu
```

| App | Purpose |
|---|---|
| `init` | Scaffold a project |
| `preprocess` | Clean, tokenise, embed, and byte-encode raw data |
| `describe` | Profile a dataset: dtypes, per-column statistics, and a row sample |
| `engineer` | Compute derived features, such as column lengths and years to first citation |
| `train` | Train an experiment, with `torch.compile`, resume, and early stopping |
| `eval` | Evaluate a run over sliding time windows, or once over the validation split |
| `tune` | Run a grid sweep from the project's sweep spec |
| `cache` | List, build, and remove the shared dataset cache |
| `deploy` | Build the framework and project wheels and deploy the project Modal app |

Every flag and default is in [docs/apps.md][apps-doc].
Run `neurogen <app> --help` for the flags in your installed version.

## Sweeps

`neurogen tune` runs one train job for each combination in a grid. The grid is
a `SWEEPS` mapping in `<package>/config/tune.py`, keyed by experiment name. The
generated file sweeps `builtin_example` over `BATCH_SIZE` and `LR`:

```python
SWEEPS = {
    "builtin_example": {
        "BATCH_SIZE": [2, 4],
        "LR": [1e-3, 1e-4],
    },
}
```

A value is either one dict of lists, which gives one cartesian product, or a
list of such dicts, whose products are concatenated.

Check the grid before launching anything:

```console
neurogen -e builtin_example tune --dry-run
```

The dry run prints four runs for this example. Drop `--dry-run` to launch them
in sequence under one parent MLflow run. Add `--samples N` to repeat each
combination with seeds `base + 1` to `base + N`. A sweep needs a project,
because its grid and base config belong to the project.

## Deploy to Modal

Install the Modal extra and sign in once:

```console
pip install "neurogen[modal]"    # or: uv add "neurogen[modal]"
modal token new
```

Then deploy from the project root:

```console
neurogen deploy
```

`deploy` auto-detects the project from `neurogen.toml` or the `[tool.neurogen]`
table in `pyproject.toml`, or uses the root `--project PATH` option. It builds
the framework wheel from the running checkout together with the project wheel,
then deploys both as one Modal image and one Modal app. Deploying outside a
project fails; there is no builtin-only deploy and no `--with-project` flag.

The project `pyproject.toml` is the deploy manifest. It must declare a static
`[project].name`, static `[project].version`, a non-dynamic
`[project].dependencies` list (it may be absent), and a
`[build-system].build-backend`. Only the base
dependencies are installed: `uv.lock`, optional extras, and dependency groups
are not read. Local dependencies written as PEP 508 file references or
`[tool.uv.sources]` path entries are built recursively into wheels; editable and
git dependencies are rejected.

Deploy outputs the project and local dependency wheels to
`<project>/dist/`, which `neurogen init` adds to `.gitignore`. Pass
`--project-wheel PATH` to stage a prebuilt project wheel instead; it is
validated and copied into `dist/`. Pass `--wheel PATH` only for a prebuilt
framework wheel; a project wheel belongs on `--project-wheel`. The `build`
frontend is a core dependency, so no separate install is needed. `--env`,
`--tag`, and `--strategy` are forwarded to the Modal CLI.

The image installs, in order: base, pinned torch from
`[runtime.modal].torch_version` and `torch_index_url`, external project
dependencies, the framework wheel, local dependency wheels, and the project
wheel. Project source is not copied, and the project `config.toml` is not baked
in; per-run config still travels through `--config`.

The Modal app name resolves from `[runtime.modal].app_name`, then the project
distribution name, then `neurogen`. `neurogen init` writes the project name as
the default. The framework version, project name, project version, and project
wheel digest travel in every training/eval job. Train refuses a mismatch and
names the redeploy command; eval warns, continues, and records the actual and
expected identities on the run.

Once deployed, `--runtime modal` sends `preprocess`, `describe`, and `engineer`
to the deployed app, and they wait for the result. `train` and `eval` start
ephemeral jobs. `train` returns at once and prints the MLflow run id and the Modal
FunctionCall id. To wait for the job, use:

```python
import modal

modal.FunctionCall.from_id("<function-call-id>").get()
```

The image contains the framework and the project. Redeploy after changing
either `neurogen` or project code. Missing package data fails when the dataset
or experiment is imported, not silently at image build time. A generic Docker
or OCI image artifact is planned for 0.11.0.

## Documentation

- [docs/index.md][docs]:
  the documentation index and a first-run walkthrough.
- [docs/apps.md][apps-doc]:
  every CLI app, flag, and default.
- [docs/experiments.md][experiments-doc]:
  the experiment contract and worked examples.
- [docs/data-pipeline.md][data-doc]:
  sources, preprocessing, datasets, and samplers.
- [docs/training.md][training-doc]:
  the training loop, numerics, NaN diagnostics, and resume.
- [docs/early-stopping.md][early-stop-doc]:
  stop rules, modes, and reference runs.
- [docs/design/documentation.md][docs-design-doc]:
  how these docs are written.
- [ROADMAP.md][roadmap]:
  the post-0.1 plan.
- [CHANGELOG.md][changelog]:
  every release, newest first.
- [plans/releases/archive/0.10.0.md][release-0.10.0]:
  the 0.10.0 release record.
- [plans/releases/archive/][release-archive]:
  release records for 0.1.0 through 0.10.0.
- [plans/legacy/legacy-changelog.md][legacy-changelog]:
  history before 0.1.

<!--
  Link variables.

  Markdown has no real variables or URL interpolation, so these reference
  definitions are the closest equivalent: each URL is written once and
  reused by name above. Absolute URLs are required because PyPI renders this
  file standalone and cannot resolve relative paths.

  To move the project, edit the repository base URL; each definition below
  spells out its full path because Markdown cannot append to a base URL.
-->

[experiments-doc]: https://github.com/neurogen-ai/forecite/blob/main/docs/experiments.md
[config-example]: https://github.com/neurogen-ai/forecite/blob/main/config/config.example.toml
[modal-doc]: https://github.com/neurogen-ai/forecite/blob/main/docs/modal-runtime.md
[mlflow-cloud]: https://github.com/neurogen-ai/forecite/blob/main/docs/MLflow-Cloud.md
[apps-doc]: https://github.com/neurogen-ai/forecite/blob/main/docs/apps.md
[docs]: https://github.com/neurogen-ai/forecite/blob/main/docs/index.md
[data-doc]: https://github.com/neurogen-ai/forecite/blob/main/docs/data-pipeline.md
[training-doc]: https://github.com/neurogen-ai/forecite/blob/main/docs/training.md
[early-stop-doc]: https://github.com/neurogen-ai/forecite/blob/main/docs/early-stopping.md
[docs-design-doc]: https://github.com/neurogen-ai/forecite/blob/main/docs/design/documentation.md
[roadmap]: https://github.com/neurogen-ai/forecite/blob/main/ROADMAP.md
[changelog]: https://github.com/neurogen-ai/forecite/blob/main/CHANGELOG.md
[release-0.10.0]: https://github.com/neurogen-ai/forecite/blob/main/plans/releases/archive/0.10.0.md
[release-archive]: https://github.com/neurogen-ai/forecite/tree/main/plans/releases/archive/
[legacy-changelog]: https://github.com/neurogen-ai/forecite/blob/main/plans/legacy/legacy-changelog.md
