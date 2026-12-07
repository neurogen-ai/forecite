# Experiments

An experiment module is one self-contained Python file. It declares the full
object graph for a run: datasets, model, loss, optimizer, scheduler, strategy,
tracker, DataLoaders, and artifact processor. There is no hidden
global config. Everything a run needs is built in one place, so `train`, `eval`,
and MLflow all see the same setup.

Code: src/neurogen/experiments/

## Contract

A valid experiment module must provide two module-level names (enforced by
`neurogen.config.loader.load_experiment`):

- `experiment_name: str` - the MLflow experiment name. The experiment may assign
  it directly or import it from its instance config, usually with
  `from <package>.config.<stem> import *`. Keeping it in the config lets
  `--config` redirect the MLflow experiment without editing code.
- `build(runtime, env) -> Experiment` - constructs and returns
  the object graph

It may optionally declare a third:

- `seed: int | None` - run seed; absent or `None` leaves the run unseeded.
  When declared, the loader seeds the torch and numpy globals before calling
  `build()`. `build()` must copy the declared value onto the built
  `Experiment`'s `seed` field, so the loader can verify the wiring.

The file name (without `.py`) is what you pass to `--experiment` or set as
`experiment` in the project `config.toml`. Resolution order is the CLI flag,
then `config.toml`, then an error that lists the available experiments.

Code: src/neurogen/config/loader.py

## The Experiment dataclass

Every field is declared on the dataclass:

| Field | Purpose |
| --- | --- |
| `experiment_name` | MLflow experiment name |
| `seed` | run seed applied to the torch and numpy globals before `build()`; `None` = unseeded |
| `model` | `nn.Module`; must expose `.compile(mode=...)` for the `train --compile` flag |
| `strategy` | owns the training step: loss, optimizer, scheduler, grad accumulation |
| `tracker` | computes/logs epoch metrics |
| `train_loader`, `val_loader` | plain torch DataLoaders over your datasets |
| `checkpoints` | `ArtifactProcessor` (MLflow alone, or a composite of S3 and MLflow) |
| `epochs` | absolute final epoch; the loop runs from `start_epoch` through `epochs` inclusive |
| `eval_interval`, `checkpoint_interval` | cadence against the absolute epoch number |

Runtime concerns stay out of the module where possible. `build()` receives:

- `RunContext` - `device`, `compile_mode`, `fullgraph`, plus a transitional `dtype`
  fallback for experiments not yet on `NumericsConfig`
- `Env` - tracking URI, artifact URI (`mlflow://` or
  `s3://<bucket>[/<prefix>]`), and source config

Dataset resolution also arrives through `env.source`. Call
`resolve_dataset_source(loc, env, max_workers=..., retries=...,
disk_reserve=...)` from `neurogen.data.sources`. A bare name follows
`[source].default`; use `local:<name>`, `modal:<name>`, or
`modal://<volume>/<name>` to select a backend explicitly, and
`s3://<bucket>[/<prefix>]` to stage the remote prefix. The dataset *loc* stays
in the experiment config. Per-run staging tuning (`max_workers`, `retries`,
`disk_reserve`) is a run parameter there too, logged with the run; it is not a
machine setting.

Only the selected source section is read. An experiment whose loc is `s3://...`
does not care whether `[source.local].base_dir` exists, and a `modal:` loc does
not need `[source.s3]` transport settings. Resolution errors name the selected
backend, config section, and resolved path so a bad loc is easy to spot.

Code: src/neurogen/config/experiment.py, src/neurogen/config/env.py

## Writing an experiment

Start from a builtin such as `rhae`, `rhae_gen_base`, or `rhlm`. The usual
shape:

1. **Module docstring** stating inputs, target, and any assumptions about the
   staged data (column names, tokeniser pad id).
2. **Constants** for source name, columns, hyperparameters, and the
   `NumericsConfig`.
3. **Datasets.** Build train/val configs that split by disjoint time windows
   (`t_start`/`t_end`) or by disjoint filter expressions. Pass the config file's
   `SUBSAMPLE` through as `subsample=SUBSAMPLE` to scope the slice.
4. **Model** via its `.config(...)` constructor, then instantiate with
   `runtime.device` and the declared dtype (`NUMERICS.torch_dtype`).
5. **Loss + tracker**, matched to task type (e.g.
   `BinaryCrossEntropyLoss` + `BinaryClassificationTracker`). A
   `TextSequenceStrategy` recomputes its text metrics from the logits, so its
   loss is not tied to a particular reduction or ignore id.
6. **Strategy.** `ClassificationStrategy` (or regression variants) wrapping a
   `StrategyConfig`: model, loss, tracker, `AdamWSpec`, scheduler spec, CUDA
   stream context (use `nullcontext()` on CPU), accumulation steps,
   `examples_per_epoch=len(train_dataset)`, and `numerics=NUMERICS`.
7. **DataLoaders.** Plain `torch.utils.data.DataLoader`s.
8. **Artifact processor stack.** Build it explicitly in `build()`. Use
   `MLflowArtifactProcessor` alone when `env.artifact_uri` is `mlflow://`, or a
   `CompositeArtifactProcessor` of `S3ArtifactProcessor` and
   `MLflowArtifactProcessor` when it is `s3://`. The S3 endpoint, region, and
   path style come from `[source.s3]`. There is no TOML backend selector.
9. Return the `Experiment`.

Code: src/neurogen/experiments/

### Example skeleton

`NumericsConfig` precision and reduction fields default to `None`, which leaves
torch's own default in place. Set a concrete value only when the run needs a
non-default numeric contract. Autocast is off by default and, when enabled,
targets `autocast_dtype` independently of the compute `dtype`.

```python
# Instance config: <package>/config/my_experiment.py
experiment_name = "My-experiment-v1"
dataset_loc = "my-dataset"  # bare name follows [source].default; also local:, modal:, or s3://

# Experiment module: <package>/experiments/my_experiment.py
from <package>.config.my_experiment import *

from neurogen.data.sources import resolve_dataset_source
from neurogen.training.checkpointing import (
    CompositeArtifactProcessor,
    MLflowArtifactProcessor,
    S3ArtifactProcessor,
)

NUMERICS = NumericsConfig(
    dtype="bf16",
    # matmul_fp32_precision="tf32",
    # allow_bf16_reduced_precision_reduction=False,
)

def _checkpoints(env, experiment_name):
    mlflow = MLflowArtifactProcessor(
        tracking_uri=env.tracking_uri,
        experiment_name=experiment_name,
        max_object_bytes=512 * 1024**2,
    )
    if env.artifact_uri == "mlflow://":
        return mlflow
    s3 = env.source["s3"]
    return CompositeArtifactProcessor(processors=(
        S3ArtifactProcessor(
            artifact_uri=env.artifact_uri,
            endpoint_url=s3["endpoint_url"],
            region=s3.get("region", "auto"),
            path_style=s3.get("path_style", True),
            local_cache_bytes=20 * 1024**3,
        ),
        mlflow,
    ))

def build(runtime, env):
    device, dtype = runtime.device, NUMERICS.torch_dtype
    subsample = SUBSAMPLE

    source = resolve_dataset_source(dataset_loc, env)
    train_ds = TextScalarDataset(config=train_config, source=source)  # config: train split
    val_ds = TextScalarDataset(config=val_config, source=source)      # config: val split

    model = MyModel(config=MyModel.config(...), device=device, dtype=dtype)
    loss_fn = BinaryCrossEntropyLoss(config=None)
    tracker = BinaryClassificationTracker(device=device, dtype=dtype)

    stream_context = (
        torch.cuda.stream(torch.cuda.Stream())
        if device.type == "cuda" else nullcontext()
    )
    strategy = ClassificationStrategy(config=StrategyConfig(
        model=model, loss_fn=loss_fn, tracker=tracker,
        optimizer_spec=AdamWSpec(lr=1e-3, weight_decay=1e-3),
        scheduler_spec=WarmupCosineSpec(milestones=(0,), ...),
        stream=stream_context, device=device,
        accumulation_examples=1,
        examples_per_epoch=len(train_ds),
        numerics=NUMERICS,
    ))

    return Experiment(
        experiment_name=experiment_name, model=model, strategy=strategy,
        tracker=tracker,
        train_loader=DataLoader(train_ds, ...),
        val_loader=DataLoader(val_ds, ...),
        checkpoints=_checkpoints(env, experiment_name),
        epochs=8, eval_interval=1, checkpoint_interval=2,
    )
```

The stack is explicit. The experiment chooses the order and whether MLflow is
present; machine settings choose the endpoint and credentials. A composite
write fans out to every processor that accepts the object. A read tries them
in order and logs which one served it. `MLflowArtifactProcessor` accepts a
checkpoint only at or below `max_object_bytes`, 512 MiB in this example, and
always accepts small named artifacts. A run whose checkpoint is larger than
that limit needs the S3 processor. See
[training.md#artifact-processors](training.md#artifact-processors).

## Existing examples

The builtin examples live in the package and are reachable as
`neurogen:<name>`. Each builds a `TextSequenceDataset` over the staged text and
a `TextSequenceStrategy`, so they run with no project once a source is staged.

- `rhae` - recurrent hierarchical autoencoder (`RHAE`) experiment.
- `rhae_gen_base` - the generative-base variant (`RHAEGenBase`).
- `rhlm` - text language-model experiment (`RH_LM`) over tokenised text.

Each builtin experiment pairs with a shipped default config in the packaged
experiment configs. A project experiment's instance
config lives at `<project_root>/<package>/config/<stem>.py` and is imported as
`<package>.config.<stem>`. `neurogen init` scaffolds two classification
examples. `builtin_example` imports every component from `neurogen`; its only
project import is `config/builtin_example.py`. `local_example` uses project
copies in `datasets/my_text_scalar_dataset.py`,
`models/my_transformer_class.py`, and
`strategies/my_classification_strategy.py`. Those copies are real
implementations with the `My` prefix, not subclasses of the builtins. Both
read the generated `data/example/data.parquet` (`tokens` plus a float `targets`
column) and train with a classification strategy. Copy that layout for a
custom experiment. `--config` overrides the base config for one run. It accepts
a local path, `file://`, `http(s)://`, `s3://`, `mlflow://<run_id>/<artifact_path>`,
or `-` for standard input; `--config-file` is removed with no alias. See
[apps.md](apps.md#experiment-and-config).

Code: src/neurogen/experiments/, src/neurogen/config/experiment_configs/,
src/neurogen/apps/init.py

Sweep plans are project-owned too. `<project_root>/<package>/config/tune.py`
declares `SWEEPS` keyed by experiment stem, and `neurogen init` scaffolds
one with an example `builtin_example` sweep over `BATCH_SIZE` and
`LR`. See [apps.md](apps.md#tune) for the grid forms.

`rhae` and `rhlm` both declare `experiment_name = "rhlm-embedding"` in their
config files, so their runs land in one MLflow experiment namespace. Renaming
it would move existing runs. Pick a distinct `experiment_name` in your own
config module; the experiment imports it from there.

## Eval and experiment files

When you train, the artifact processor stack keeps a copy of the experiment
module as the `experiment.py` artifact. `eval --run-id ...` downloads that file
and loads it with `load_experiment_from_path`, rebuilding the exact
configuration used at training time. Train also records the run's artifact URI
in `config_override.py`. Eval uses `--artifact-uri` when supplied, otherwise the
recorded URI, and fails when neither exists. It never silently defaults to
MLflow. Consequence: eval runs the frozen experiment snapshot against the
current framework. The S3 read stack still falls back to MLflow for artifact
objects written before 0.12.0, so storage from older runs remains readable.
That fallback is storage compatibility only: a historical or custom experiment
that imports retired processor classes or reads `Env.artifact_loc` must be
migrated to `ArtifactProcessor` and `artifact_uri`, or evaluated with the
framework version it was written for. No compatibility alias or deprecated
`Env.artifact_loc` is provided. After changing an experiment module
mid-project, new fields read by old files must keep working, or old runs need
their original framework version.

Code: src/neurogen/config/loader.py, src/neurogen/training/pipeline/eval.py

## Checklist for a new experiment

- [ ] File in the experiments package, unique stem, provides `experiment_name` and `build()`
- [ ] Train/val windows don't overlap; val window matches how you plan to use eval
- [ ] `SUBSAMPLE` passed into dataset configs
- [ ] Pad token id / embedding dims match the preprocessed source
- [ ] Tracker matches loss and task type
- [ ] Artifact processor stack built explicitly, with the S3 identity from `[source.s3]`
- [ ] `examples_per_epoch` set from the actual train dataset length
