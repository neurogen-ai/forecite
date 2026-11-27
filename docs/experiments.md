# Experiments

An experiment module is a single self-contained Python file in
`src/config/experiments/` that declares the full object graph for a run:
datasets, model, loss, optimizer, scheduler, strategy, tracker, DataLoaders,
and checkpoint processor. There is no hidden global config; everything a run
needs is built in one place, so `train`, `eval`, and MLflow all see the same
setup.

## Contract

A valid experiment module must define two module-level names (enforced by
`config.loader.load_experiment`):

- `experiment_name: str` - the MLflow experiment name
- `build(runtime, env) -> Experiment` - constructs and returns
  the object graph

It may optionally declare a third:

- `seed: int | None` - run seed; absent or `None` leaves the run unseeded.
  When declared, the loader seeds the torch and numpy globals before calling
  `build()`, and `build()` must copy the declared value onto the built
  `Experiment`'s `seed` field so the loader can verify the wiring.

The file name (without `.py`) is what you pass to `--experiment` or set as
`experiment` in `config/config.toml`. Resolution order: CLI flag > config.toml >
error listing available experiments.

## The Experiment dataclass

Defined in `config/experiment.py`:

| Field | Purpose |
| --- | --- |
| `experiment_name` | MLflow experiment name |
| `seed` | run seed applied to the torch and numpy globals before `build()`; `None` = unseeded |
| `model` | `nn.Module`; must expose `.compile(mode=...)` for the `train --compile` flag |
| `strategy` | owns the training step: loss, optimizer, scheduler, grad accumulation |
| `tracker` | computes/logs epoch metrics |
| `train_loader`, `val_loader` | plain torch DataLoaders over your datasets |
| `checkpoints` | `CheckpointProcessor` (MLflow store, local, or S3) |
| `epochs`, `eval_interval`, `checkpoint_interval` | loop cadence |

Runtime concerns stay out of the module where possible. `build()` receives:

- `RunContext` - `device`, `compile_mode`, `fullgraph`, plus a transitional `dtype`
  fallback for experiments not yet on `NumericsConfig`
- `Env` - tracking URI, artifact location, and source config

Dataset location is machine-level and arrives through `env.source`. Call
`build_default_source_backend(env).get_source(name)` to resolve a staged
dataset by name; the dataset *name* itself stays in the experiment file.

## Writing an experiment

Start from `transformer_class.py` or `graph_embed_class.py`. The usual shape:

1. **Module docstring** stating inputs, target, and any assumptions about the
   staged data (column names, tokeniser pad id).
2. **Constants** for source name, columns, hyperparameters, and the
   `NumericsConfig`.
3. **Datasets.** Build train/val configs with disjoint time windows
   (`t_start`/`t_end` on `publication_date`). Pass the config file's
   `SUBSAMPLE` through as `subsample=SUBSAMPLE` to scope the slice.
4. **Model** via its `.config(...)` constructor, then instantiate with
   `runtime.device` and the declared dtype (`NUMERICS.torch_dtype`).
5. **Loss + tracker**, matched to task type (e.g.
   `BinaryCrossEntropyLoss` + `BinaryClassificationTracker`).
6. **Strategy.** `ClassificationStrategy` (or regression variants) wrapping a
   `StrategyConfig`: model, loss, tracker, `AdamWSpec`, scheduler spec, CUDA
   stream context (use `nullcontext()` on CPU), accumulation steps,
   `examples_per_epoch=len(train_dataset)`, and `numerics=NUMERICS`.
7. **DataLoaders.** Plain `torch.utils.data.DataLoader`s.
8. **Checkpoint processor.** Typically
   `MlflowCheckpointProcessor(artifact_loc=env.artifact_loc,
   tracking_uri=env.tracking_uri, experiment_name=experiment_name)`.
9. Return the `Experiment`.

### Example skeleton

`NumericsConfig` precision and reduction fields default to `None`, which leaves
torch's own default in place; set a concrete value only when the run needs a
non-default numeric contract. Autocast is off by default and, when enabled,
targets `autocast_dtype` independently of the compute `dtype`.

```python
experiment_name: str = "My-experiment-v1"

NUMERICS = NumericsConfig(
    dtype="bf16",
    # matmul_fp32_precision="tf32",
    # allow_bf16_reduced_precision_reduction=False,
)

def build(runtime, env):
    device, dtype = runtime.device, NUMERICS.torch_dtype
    subsample = SUBSAMPLE

    source = build_default_source_backend(env).get_source(_SOURCE_NAME)
    train_ds = TextTokenDataset(config=train_config, source=source)  # t_end 1990
    val_ds = TextTokenDataset(config=val_config, source=source)      # 1990-1991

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
        accumulation_steps=1,
        examples_per_epoch=len(train_ds),
        numerics=NUMERICS,
    ))

    return Experiment(
        experiment_name=experiment_name, model=model, strategy=strategy,
        tracker=tracker,
        train_loader=DataLoader(train_ds, ...),
        val_loader=DataLoader(val_ds, ...),
        checkpoints=MlflowCheckpointProcessor(
            artifact_loc=env.artifact_loc,
            tracking_uri=env.tracking_uri,
            experiment_name=experiment_name,
        ),
        epochs=8, eval_interval=1, checkpoint_interval=2,
    )
```

## Existing examples

- `transformer_class.py` - binary classifier ("cited at least once") over
  tokenised title/abstract text using `TextTokenDataset` and `TransformerClass`.
- `graph_embed_class.py` - same target over embedded text plus citation-graph
  neighbours, using `GraphDataset` + `GraphFormater` and `EmbedGraphClass`.
  Shows class weights (`weights=torch.tensor([1.07, 0.93])`), filters on list
  columns, and meta/category columns.

## Eval and experiment files

When you train, the app saves the experiment module itself to the checkpoint
store (see `_experiment_file_path` in `apps/train.py`). `eval --run-id ...`
downloads that file and loads it with `load_experiment_from_path`, rebuilding
the exact configuration used at training time. Consequence: after changing an
experiment module mid-project, old runs still evaluate correctly against their
original config, but new fields read by old files must keep working. Keep
modules backward compatible or accept that eval of old runs uses their frozen
copy.

## Checklist for a new experiment

- [ ] File in `src/config/experiments/`, unique stem, defines `experiment_name` and `build()`
- [ ] Train/val windows don't overlap; val window matches how you plan to use eval
- [ ] `SUBSAMPLE` passed into dataset configs
- [ ] Pad token id / embedding dims match the preprocessed source
- [ ] Tracker matches loss and task type
- [ ] `examples_per_epoch` set from the actual train dataset length
