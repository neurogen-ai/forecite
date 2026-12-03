# Changelog

Releases, newest first. Each entry summarises a release. The full record,
with the rationale and the order of work, is linked at the end of the entry.
Pre-0.1 history is in
[`plans/legacy/legacy-changelog.md`](plans/legacy/legacy-changelog.md).

## 0.7.0

Text metrics from an owned CE, UTF-8-aligned truncation, and a durable
checkpoint order.

- **Independent perplexity**: `{prefix}_perplexity` comes from a mean-reduced
  cross entropy computed in the strategy, not from the optimisation loss.
  <details>
  <summary>Details</summary>

  `_MetricCrossEntropy` recomputes cross entropy from the same logits, with each
  reduction fixed in its own method: `mean` for perplexity and `sum` for the
  bits-per-byte numerator. Its ignore id is the tokenizer pad id, so the
  optimisation loss may use any reduction or ignore id. The metric follows the
  target mask, and its tracker weight stays the target-token count.

  </details>

- **Bits-per-byte metric**: text runs log `{prefix}_bits_per_byte` for train and
  val, next to perplexity and token accuracy.
  <details>
  <summary>Details</summary>

  The value is a metric-only, sum-reduced cross entropy over text tokens,
  divided by their UTF-8 byte count. The dataset builds the byte table once,
  from its tokenizer, and puts each example's `n_bytes` on the batch after
  truncation and offset selection. Special ids (BOS, EOS, PAD) are excluded from
  both the numerator and the denominator. A token with zero bytes is masked out,
  so it cannot inflate the ratio. The builtin `single_byte_level` tokenizer uses
  a fast path, because each of its ids is exactly one byte.

  </details>

- **UTF-8-aligned truncation**: `TextSequenceDatasetConfig.byte_align` moves
  truncation edges to character boundaries, so a window does not split a
  multi-byte character.
  <details>
  <summary>Details</summary>

  The option takes `off`, `left`, `right`, or `both`. The default is `off`. A
  byte starts a character unless it matches `0x80` to `0xBF`. The mask is computed
  on the raw bytes before BOS and EOS are added. One chosen end sets both the
  input and the offset target, so they stay aligned. Alignment needs a single
  byte-encoded `x` column, and the config validator and the dataset constructor
  both check it. If a character is longer than `max_len`, the window falls back
  to the plain window, so no sample is all padding.

  ```python
  TextSequenceDatasetConfig(byte_align="both")
  ```

  </details>

- **Checkpoint before eval**: an interval checkpoint is written before the eval
  pass, so a run that stops on that epoch keeps its checkpoint.
  <details>
  <summary>Details</summary>

  The epoch order is now: train, scheduler step, checkpoint on the interval,
  train metrics, eval and val metrics, then the early-stop check. A resume from
  the stopping epoch starts at the next epoch. A crash during eval cannot lose
  the interval checkpoint.

  ```console
  neurogen -e classification_example train --name run-2 --load-id <run-id> --load-epoch 5
  ```

  </details>

- **Separate train and val phases**: train and val metrics are reported and
  logged in their own phases, with a tracker clear between them.
  <details>
  <summary>Details</summary>

  Each `mlflow.log_metrics` call now carries one phase's keys. Early stopping and
  the `top.*` tags still see the merged metrics. Train and val are two calls at
  the same `step=epoch`, so a dashboard that expects one call per step sees two.

  </details>

- **Documentation pass**: the README, reference pages, and changelog were
  reorganised around the first run and per-topic lookup, and some pages were
  corrected.
  <details>
  <summary>Details</summary>

  New pages and sections: a Modal runtime guide, a separate early-stopping page,
  troubleshooting tables in the apps and early-stopping pages, and a glossary and
  first-run path in `docs/index.md`. The rules behind the layout are in
  [docs/design/documentation.md](docs/design/documentation.md).

  Corrections: the data pipeline documents tokenise output as
  `pl.List(pl.UInt16)`, the type the code has written since 0.1.0. The apps
  reference documents the compile default and the empty-value behaviour of its
  flags. The text metric section describes the strategy-owned CE instead of a
  loss contract.

  </details>

### Breaking changes

- A `TextSequenceDatasetConfig` with `byte_align` other than `off` and more than
  one `x` column raises. The `off` path is unchanged.
- Train and val metrics arrive in two `log_metrics` calls per epoch, at the same
  step.

### Known limits

- `byte_align` applies only to byte-encoded (`pl.Binary`) columns. A token-id
  column carries no byte boundaries.
- `right` alignment can move the window start below the drawn offset, down to
  `min_len`. The offset target still fits in the source.
- The bits-per-byte table decodes the whole vocabulary at dataset construction,
  which costs time on large tokenizers. A dataset without `tokenizer_name` has
  no byte table, so the strategy skips the metric for its batches.
- Perplexity is recomputed from the logits rather than read from the
  optimisation loss, so it costs one extra CE pass per batch. It covers the
  target mask, including BOS/EOS; bits-per-byte excludes specials.

Record: [plans/releases/archive/0.7.0.md](plans/releases/archive/0.7.0.md)

## 0.6.0

Project-owned sweep specs and an early-stop rewrite.

- **Sweep specs in the project**: `neurogen tune` reads its grid from
  `<package>/config/tune.py`. The builtin spec is gone.
  <details>
  <summary>Details</summary>

  A sweep needs a project, and it raises when the experiment has only inline
  config. The grid is a `SWEEPS` mapping keyed by experiment name.

  `default_base_config` and `DEFAULT_SPEC_PATH` are removed. `validate_sweep` and
  `render_config` now require `base_config`. Check a grid without launching it:

  ```console
  neurogen -e classification_example tune --dry-run
  ```

  </details>

- **Example sweep from init**: `neurogen init --examples` writes a sweep over
  `BATCH_SIZE` and `LR`, which expands to four combinations.
  <details>
  <summary>Details</summary>

  The bare `--no-examples` variant writes an empty spec. The file sits under the
  generated `.gitignore` rule for `<package>/config/*.py`. A fresh clone gets it
  back by re-running `neurogen init`.

  </details>

- **Epoch-bounded early stopping**: the epoch-bounded modes judge each epoch
  against the reference baseline in force at that epoch.
  <details>
  <summary>Details</summary>

  A reference run that improves at a later step no longer fails the whole
  history and stops the run. The modes are `all_to_epoch`, `all_at_epoch`,
  `align_to_best`, and `align_to_best_at_epoch`. A missing baseline counts as a
  pass. `all_any_epoch` judges against the latest reference baseline instead.

  ```console
  neurogen -e classification_example train --early-stop val_loss:p=5,t=0.05 --early-stop-mode all_to_epoch
  ```

  </details>

- **Early-stop baseline changes**: a change in the reference runs or their
  history is logged at INFO, whether or not the run stops.
  <details>
  <summary>Details</summary>

  `reason=baseline_moved` appears only when the rule revised a past epoch in
  that refresh. Otherwise the stop reason is `threshold`.

  </details>

- **Early-stop failure handling**: a failed reference refresh keeps the previous
  view, and missing reference sources warn once.
  <details>
  <summary>Details</summary>

  A failed refresh never stops a run by itself. When a resumed run starts, its
  own logged history is merged in, so epochs before the resume point are judged
  again. A source that recovers and then goes missing warns again. Only a run that
  never completed a refresh treats its reference data as unavailable.

  </details>

- **Per-epoch early-stop log**: each epoch logs one INFO line per active rule.
  <details>
  <summary>Details</summary>

  The line gives the current value, the relative threshold, the reference value,
  the pass or fail verdict, and the trailing failure count out of patience. The
  logged threshold is the absolute cutoff used for the comparison. NaN and
  infinite reference points are ignored in every mode.

  </details>

- **`torch.compile` logging**: the train pipeline logs the compile mode and
  `fullgraph` at INFO, instead of printing them.
  <details>
  <summary>Details</summary>

  The eval pipeline logs the same message before it compiles on CUDA. Before
  0.6.0 it compiled without a message.

  </details>

- **Expanded README**: the README documents every machine-settings key, the CLI
  apps, and the Sweeps section.
  <details>
  <summary>Details</summary>

  Repository links are absolute, so PyPI can render the README on its own.

  </details>

Record: [plans/releases/archive/0.6.0.md](plans/releases/archive/0.6.0.md)

## 0.5.0

Classification examples in `neurogen init`.

- **Two classification examples**: `init` writes `classification_example` and
  `custom_import_example`, replacing the text-generation example.
  <details>
  <summary>Details</summary>

  `classification_example` imports only builtin components. `custom_import_example`
  imports its strategy, model, and dataset from local modules under the project
  package. Run either one:

  ```console
  neurogen -e custom_import_example train --name demo --no-gpu
  ```

  </details>

- **Generated sample data**: `data/example/data.parquet` holds `id`, `tokens`,
  and a binary `targets` column.
  <details>
  <summary>Details</summary>

  Both examples split the rows by id. Rows where `id % 5` is not 0 go to train,
  and the rest go to val. The two splits have separate dataset names, so their IPC
  caches do not evict each other. Targets are binary because
  `ClassificationStrategy` expects a classification target.

  </details>

- **Example docs**: the README quickstart, the experiments guide, and the
  changelog describe both examples and the `.gitignore` contract.
  <details>
  <summary>Details</summary>

  The init record is
  [plans/releases/init-classification-examples.md](plans/releases/init-classification-examples.md),
  which records the naming alternatives and the data decisions.

  </details>

- **Examples flag**: `neurogen init --no-examples` writes the package and marker
  without example code or data.
  <details>
  <summary>Details</summary>

  The package directories still get their `__init__.py` files, so the bare
  package imports. The flag defaults to on.

  ```console
  neurogen init demo --no-examples
  ```

  </details>

- **`.gitignore` merge**: `init` appends its defaults to an existing `.gitignore`
  instead of overwriting it.
  <details>
  <summary>Details</summary>

  The defaults go in a block between `# --- neurogen defaults ... ---` lines.
  Init asks before it appends, unless `--force` is set. A re-run replaces only
  that block. `--no-gitignore` skips the file.

  ```console
  neurogen init demo --no-gitignore
  ```

  </details>

- **Scalar target column**: `TextScalarDataset` reads the target column named in
  its config.
  <details>
  <summary>Details</summary>

  The dataset used to select a literal `y` column. A dataset whose target was
  named `targets` failed at cache build. The fix keeps the `y` cache stem.

  </details>

- **Batch collation**: `collate_token_batches` collates a `TokenBatch` whose
  optional fields are `None` for every item.
  <details>
  <summary>Details</summary>

  `default_collate` cannot collate such fields. The function is re-exported from
  `neurogen.data.datasets`.

  </details>

- **Tutorial modules**: the generated local modules carry docstrings for their
  inputs, outputs, and dtypes. `TinyScalarDataset`, `TinyModel`, and
  `TinyClassificationStrategy` are the examples, and they now work with `eval`.
  <details>
  <summary>Details</summary>

  `TinyScalarDataset` keeps the inherited constructor, so `with_config` and
  `with_window` copies work. Before this fix, `eval -e custom_import_example
  --start-date ...` raised a `TypeError`. The dataset now takes `MAX_LEN` and
  `PAD_TOKEN_ID` from the config module, so editing the config changes behaviour.

  </details>

Record: [plans/releases/archive/0.5.0.md](plans/releases/archive/0.5.0.md)

## 0.4.0

A classification dataset, per-item cache fixes, and a dateless eval pass.

- **`TextScalarDataset`**: a classification dataset that reads its target from a
  dedicated `y` column.
  <details>
  <summary>Details</summary>

  `TextSequenceDataset` derives its target from the input, so it cannot serve a
  classifier. The target passes through a per-row `formatter`. The default is
  `cast_scalar_target`. For binary labels, use `ThresholdTargetFormater`:

  ```python
  ThresholdTargetFormater(theta=0.5)
  ```

  Formatters must be picklable, because the dataset is sent to DataLoader workers
  and to Modal.

  </details>

- **Smaller sequence dataset**: `weights`, `return_date`, and `theta` are gone
  from `TextSequenceDataset`.
  <details>
  <summary>Details</summary>

  None of the three was read by the sequence path. Experiments that set them
  must drop them. The threshold now lives in `ThresholdTargetFormater`, which
  `TextScalarDataset` takes. The dataset also no longer claims to be a classifier.
  Its target is the input shifted by `offset`.

  </details>

- **Cache keys**: `max_len` and `offset` no longer change the dataset cache.
  <details>
  <summary>Details</summary>

  Both are applied in `__getitem__`, so changing them does not rebuild the frame.
  `truncate_method="drop"` still records `drop_max_len`, because it filters rows
  during the build. `TextScalarDataset` excludes the same per-item fields.

  </details>

- **Single-pass eval**: `neurogen eval` runs once over the validation split when
  `--start-date` is omitted.
  <details>
  <summary>Details</summary>

  The pass logs under `exports/full`. The window flags need a start date:
  `--interval` and `--end-date` are rejected without `--start-date`. The run
  params log an absent date and interval as empty strings, because MLflow params
  cannot hold `None`.

  ```console
  neurogen -e classification_example eval
  neurogen -e classification_example eval --start-date 2020-01-01 --interval 1
  ```

  </details>

- **Showcase at eval start**: a strategy's `showcase` hook runs once, before the
  validation loop.
  <details>
  <summary>Details</summary>

  The hook signature is `showcase(*, dataset, epoch=None)`. It runs before the
  loop, so the artifact is written even if the validation loop fails.

  </details>

- **Checkpoint size in logs**: each checkpoint save logs its file size.
  <details>
  <summary>Details</summary>

  The S3 processor's `get_filesize` raises `NotImplementedError` for now. A
  remote object has no local file to stat.

  </details>

- **Naming conventions**: datasets, batches, and strategies follow one pattern.
  <details>
  <summary>Details</summary>

  The rule is `{input}_{output}` for datasets and batches, and a task name for
  strategies. See [docs/design/naming-conventions.md](docs/design/naming-conventions.md).

  </details>

Record: [plans/releases/archive/0.4.0.md](plans/releases/archive/0.4.0.md)

## 0.3.0

Right-context offset targets and tail token metrics.

- **Offset targets read right context**: the target window starts `offset`
  tokens after the input window, so it uses real tokens instead of padding.
  <details>
  <summary>Details</summary>

  The target is `y[j] = x[ind + offset + j]`. Before 0.3.0 the target came from
  the already padded input, so the last `offset` positions were pad whenever a
  window reached the end of its source. A source that runs out still pads, so
  short rows behave as before.

  `Strategy` and `BaseStrategy` gain a `bind_dataset` hook. `Engine` calls it on
  each train and eval pass, and `TextSequenceStrategy` reads the offset from the
  dataset through it.

  </details>

- **Random start reserves room**: the random truncation start leaves room for
  the shifted target.
  <details>
  <summary>Details</summary>

  The start is drawn from `[min_len, length - max_len - offset]`. If the interval
  is empty, the start is `min_len`. The draw is still a pure function of the seed,
  epoch, and index, so resume stays deterministic.

  </details>

- **`min_length` renamed to `min_len`**: the knob matches `max_len`, and its
  default is now 2.
  <details>
  <summary>Details</summary>

  The shortest kept row is BOS plus one token. Rows with no target beyond the
  first token no longer add noise to training or the new tail metrics.
  `TextSequenceDatasetConfig.min_length` is now `min_len`, so update configs that
  set the old name.

  ```python
  TextSequenceDatasetConfig(min_len=2)
  ```

  </details>

- **Tail token metrics**: text training logs two accuracies for the end of each
  row.
  <details>
  <summary>Details</summary>

  `<split>_last-token-accuracy` scores the final real target. Padding gaps are
  skipped. `<split>_offset-tokens-accuracy` scores the last `offset` predicted
  tokens, and it is logged only when the offset is positive.

  </details>

- **Project config modules**: `init` writes a `config/` package for instance
  settings.
  <details>
  <summary>Details</summary>

  In 0.3.0, `init` wrote `config/example.py`, and the example experiment imported
  it with `from <package>.config.example import *`. From 0.5.0, each example has a
  config module named after it, so `--config-file` can override one module for one
  run.

  </details>

- **Version from metadata**: `neurogen.__version__` reads the installed
  distribution.
  <details>
  <summary>Details</summary>

  Importing an uninstalled checkout raises an `ImportError`. Before 0.3.0 the
  package fell back to a second version literal.

  </details>

Record: [plans/releases/archive/0.3.0.md](plans/releases/archive/0.3.0.md)

## 0.2.0

Deterministic resume. A resumed run continues the original random streams
instead of restarting from the experiment seed.

- **Resume restores RNG state**: checkpoints store the random state, and a
  resume restores it before training continues.
  <details>
  <summary>Details</summary>

  The state covers the torch CPU and CUDA streams, Python `random`, and numpy.
  It goes in a new optional `Checkpoint.rng` field. Checkpoints without the field
  still load, and a resume from one restarts sampling from the base seed with a
  warning. A CUDA state is restored only when the device count matches. Resume
  with `--load-id` and `--load-epoch`:

  ```console
  neurogen -e classification_example train --name run-2 --load-id <run-id> --load-epoch 3
  ```

  </details>

- **Loader RNG isolation**: each DataLoader gets its own `torch.Generator`.
  <details>
  <summary>Details</summary>

  A DataLoader draws its base seed from the global torch RNG when it builds a
  worker iterator. A resume builds a new iterator, so the draw would shift the
  sampler stream by one step. The dedicated generator keeps the global stream
  unchanged.

  </details>

- **Random truncation by epoch**: with `truncate_method="random"`, the offset
  depends on the seed, the epoch, and the sample index.
  <details>
  <summary>Details</summary>

  The engine calls `set_epoch` before each epoch, and persistent workers read the
  shared epoch value. Worker RNG state is not captured. The offset uses a stable
  hash, so it does not change across platforms or Python versions.

  `trunc_seed` carries over to the copies that `with_bounds` and `with_config`
  return.

  </details>

- **Resume logging**: a resume logs the run id, the checkpoint epoch, the start
  epoch, the seed, and whether the checkpoint carried RNG state.
  <details>
  <summary>Details</summary>

  Use these lines to confirm which run and epoch a resume started from.

  </details>

Record: [plans/releases/archive/0.2.0.md](plans/releases/archive/0.2.0.md)

## 0.1.0

The first public release, on PyPI as `neurogen`.

- **One package and one script**: `pip install neurogen` installs one top-level
  package and the `neurogen` console script.
  <details>
  <summary>Details</summary>

  The distribution name and the import name are both `neurogen`. `python -m
  neurogen` runs the same CLI.

  ```console
  pip install neurogen
  python -m neurogen --help
  ```

  </details>

- **Light CLI import**: `import neurogen` and `import neurogen.cli` do not load
  torch, transformers, MLflow, seaborn, or sklearn.
  <details>
  <summary>Details</summary>

  A machine without torch can still build and dispatch a Modal run.

  </details>

- **Builtins from the package**: models, datasets, strategies, tokenisers,
  losses, and experiments load from the installed package.
  <details>
  <summary>Details</summary>

  The builtin experiments run with no project.

  ```console
  neurogen -e neurogen:rhlm train -s smoke --no-gpu
  ```

  </details>

- **Project scaffold**: `neurogen init [NAME]` creates an importable project.
  <details>
  <summary>Details</summary>

  The project has a `neurogen.toml` marker, a package, an example experiment,
  and config defaults. `init` runs no `git init` and no `pip install`.

  ```console
  neurogen init demo
  ```

  </details>

- **Direct imports and experiment forms**: local runs import components by Python
  path, with no plugin registry and no editable install.
  <details>
  <summary>Details</summary>

  `--project PATH` selects a project. `-e` accepts `name`, `pkg.mod.name`,
  `neurogen:name`, or `path/to/file.py`.

  </details>

- **Modal deploy**: `neurogen deploy` builds a builtin-only image from a local
  wheel.
  <details>
  <summary>Details</summary>

  The deploy command calls the Modal CLI. A user project is not packaged into the
  image in 0.1.0.

  ```console
  neurogen deploy --wheel PATH
  ```

  </details>

- **Python support**: 3.12 and 3.13, with `requires-python = ">=3.12,<3.14"`.
  <details>
  <summary>Details</summary>

  The constraint is set in `pyproject.toml`. Python 3.14 is not supported yet.

  </details>

- **CI and publishing**: Forgejo Actions runs the test suite on both Python
  versions and publishes `v*` tags to PyPI.
  <details>
  <summary>Details</summary>

  CI also smokes an installed wheel from a clean venv, and it guards the version
  against the last release on every pull request and main push. Publishing uses
  twine.

  </details>

Record: [plans/releases/archive/0.1.0.md](plans/releases/archive/0.1.0.md)
