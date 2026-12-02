# Changelog

Releases, newest first. The pre-0.1 history, from the citation-forecast era
through v2.6.0, is in [`plans/legacy/legacy-changelog.md`](plans/legacy/legacy-changelog.md).

## 0.7.0

Bits-per-byte text metrics, UTF-8-aligned truncation, and a durable checkpoint
order.

- `TextSequenceStrategy` logs `{prefix}_bits_per_byte` for train and val from a
  sum-reduced cross entropy over text tokens, divided by the batch's UTF-8 byte
  count. Special ids (BOS/EOS/PAD) are excluded from both the numerator and the
  denominator, and a zero-byte token cannot inflate the ratio. The byte table
  is built once from the tokenizer, with a fast path for the builtin byte-level
  layout.
- Text metrics reject an unreadable loss at construction: the loss must be
  mean-reduced and its `ignore_index` must equal the tokenizer pad id.
- `TextSequenceDatasetConfig.byte_align` (`off`/`left`/`right`/`both`, default
  `off`) aligns the per-item truncation window to UTF-8 character boundaries.
  The start and continuation mask is computed on the raw byte row before
  BOS/EOS injection. Alignment needs a single byte-encoded `x` column; both the
  config validator and the dataset constructor enforce it.
- The Engine checkpoints an interval epoch after the scheduler step and before
  the eval pass, so a stopping epoch keeps its checkpoint and a resume starts
  at the next epoch.
- Train and val metrics are reported and logged in their own phases, with a
  tracker clear between them; early stopping and `top.*` still see the union.

## 0.6.0

Project-owned sweep specs and an early-stop rewrite.

- `neurogen tune` reads its sweep spec from the project at
  `<project>/<package>/config/tune.py`, not the builtin
  `neurogen/config/tune.py`, which is removed. A sweep resolves the
  experiment's module-level instance config from the project and raises on
  inline config. `default_base_config` and `DEFAULT_SPEC_PATH` are gone;
  `validate_sweep` and `render_config` require `base_config`.
- `neurogen init` scaffolds `<package>/config/tune.py`. The `--examples`
  variant carries an example `classification_example` sweep over `BATCH_SIZE`
  and `LR`; the bare variant is empty. The example expands to four
  combinations and can be checked with `neurogen -e classification_example
  tune --dry-run`. The file is machine-local under the generated `.gitignore`
  rule for `<package>/config/*.py`, so a fresh clone recreates it by re-running
  `init`.
- Early stopping re-judges the observed history against a per-refresh
  `_ReferenceView` snapshot that reads each `(run, metric)` history once and
  resolves selector selections once. The epoch-bounded modes judge every
  epoch against its own baseline, so a reference that improves at a later step
  no longer retroactively fails earlier epochs, and a missing re-sampled
  baseline counts as passing.
- The stopper traces baseline changes at INFO from the raw reference
  snapshots, whether or not the run stops, and derives `baseline_moved` only
  when the firing rule revised a past epoch. The live counter and its log
  field are removed.
- A failed reference refresh keeps the previous view and every cached
  baseline in all modes. On resume, the stopper reads the current run's own
  logged history once and merges unseen epochs so pre-resume epochs are
  re-judged.
- Missing reference sources warn once and can warn again after recovery.
- Each epoch logs one INFO line per active rule with the current value, the
  relative threshold, the reference value, the pass or fail verdict, and the
  trailing failure count out of patience. The logged threshold is the absolute
  cutoff used for the comparison.
- Non-finite reference points (NaN and +/-inf) are ignored in every mode.
- The train pipeline logs the `torch.compile` mode and `fullgraph` at INFO
  instead of printing; the eval pipeline logs the same before compiling on
  CUDA.
- README expands the machine-settings reference and adds CLI apps and Sweeps
  sections, with absolute links so PyPI can render it standalone.

## 0.5.0

Classification examples in `neurogen init`.

- `neurogen init` now scaffolds two classification examples over a generated
  `data/example` parquet: `classification_example` uses builtin components
  only, and `custom_import_example` imports its strategy, model, and dataset
  from local modules. The former text-generation `example` is gone.
- The generated data is a single `data/example/data.parquet` (`id`, a
  pre-tokenised `tokens` list, and a float binary `targets`), split train/val
  by row id with distinct dataset names (`example_train`/`example_val`) so the
  IPC caches no longer evict each other.
- `neurogen init --examples/--no-examples` (default on) gates the example code
  and data; `--no-examples` still writes the package directories with their
  `__init__.py` files. `--no-gitignore` skips `.gitignore`.
- An existing `.gitignore` is never overwritten: the neurogen defaults are
  appended in a marked block after confirmation, or unconditionally with
  `--force`, and a re-run replaces only that block. The block ignores
  `<package>/config/*.py` while keeping `<package>/config/__init__.py`, with a
  comment warning that a fresh clone therefore has no instance configs or
  sample data until `init` is re-run.
- The generated local `TinyScalarDataset` keeps the inherited
  `TextScalarDataset` constructor so `with_config`/`with_window` copies work,
  and takes `max_len`/`pad_token_id` from the example config instead of
  hardcoding them. `TinyScalarDataset`, `TinyModel`, and
  `TinyClassificationStrategy` carry tutorial docstrings for their inputs,
  outputs, and dtypes.
- Fix: `TextScalarDataset` selected a literal `y` column instead of
  `config.y`, breaking any dataset whose target column has another name.
- Added `collate_token_batches`, because `default_collate` cannot collate the
  `TokenBatch` optional fields when they are `None` for every item.

## 0.4.0

A classification dataset, per-item cache fixes, and a dateless eval pass.

- `TextScalarDataset` is the classification sibling of `TextSequenceDataset`:
  it concatenates the requested token columns into `x` and reads a dedicated
  `y` column, passed through a per-row `formatter` supplied at construction
  (`cast_scalar_target` by default, `ThresholdTargetFormater` for binary
  labels). It returns a `TokenBatch` for `ClassificationStrategy`, and
  `offset`/`theta`/`weights` are absent.
- `TextSequenceDataset` drops `theta`, `weights`, and `return_date`, which
  were stored but never read, and its docstrings now describe sequence-target
  training rather than classification.
- The dataset IPC cache manifest excludes `max_len` and `offset`, which are
  applied in `__getitem__`, so a truncation-only change no longer rebuilds the
  cache. `truncate_method="drop"` still records `drop_max_len` because it
  filters rows during the build.
- `neurogen eval` runs a single pass over the whole validation split when
  `--start-date` is omitted, reusing the experiment's `val_loader` and logging
  `exports/full`; `--interval`/`--end-date` now require `--start-date`.
- `Engine.eval_epoch` calls `strategy.showcase` once at the start of the pass,
  before the validation loop, and the hook's convention is documented in
  `docs/training.md`.
- Checkpoint processors expose `get_filesize` and the local/MLflow save logs
  include the file size; `S3CheckpointProcessor.get_filesize` is a documented
  stub.
- Added `docs/design/naming-conventions.md` for dataset, batch, and strategy
  names.

## 0.3.0

Right-context offset targets and tail token metrics. The offset target now
borrows the tokens to the right of the input window instead of padding its
tail, and the text-sequence strategy scores the last token and the offset
region.

- `TextSequenceDataset` selects the target from the source before truncating
  `x`, so `y[j] = x[ind + offset + j]` reads real context to the right of the
  window. A source that runs out, or a `truncate=False` copy, still pads or
  shortens the target.
- The batch no longer carries the offset. `Strategy` and `BaseStrategy` gain a
  `bind_dataset` hook, and `Engine` calls it before each train and eval pass so
  `TextSequenceStrategy` can read `dataset.offset`. Padded-tail inference
  remains a fallback.
- `random_truncation_offset` draws the start from
  `[min_len, length - max_len - offset]`, reserving room for the shifted
  target; it returns the floor `min_len` when the interval is empty.
- `TextSequenceStrategy` logs `<split>_last-token-accuracy`, and
  `<split>_offset-tokens-accuracy` when the offset is positive.
- `TextSequenceDatasetConfig.min_length` is renamed to `min_len` and defaults
  to `2`; `apply_min_length` becomes `apply_min_len`.
- `neurogen init` scaffolds a `config/` package with `config/example.py`, and
  `resolve_experiment` resolves a project experiment's config as
  `<package>.config.<stem>`.
- `neurogen.__version__` comes from the installed distribution metadata only.
  Importing an uninstalled checkout raises a clear `ImportError` instead of
  falling back to a second version literal.

## 0.2.0

Deterministic resume. A resumed run continues the original random streams
instead of restarting from the experiment seed.

- Checkpoints carry the main-process RNG state (torch CPU and CUDA, python
  `random`, numpy) in a new optional `Checkpoint.rng` field, captured at save
  time and restored before `Engine.fit`, so sampler order and dropout continue
  where the run left off.
- `Checkpoint.rng` defaults to `None`, so checkpoints written before the field
  existed still load. Such a resume restarts sampling from the base seed and
  logs a warning.
- Each DataLoader gets a dedicated `torch.Generator`, so the multiprocessing
  `_base_seed` draw stays out of the global RNG and a resume does not shift the
  sampler stream by one draw.
- `TextSequenceDataset` derives the `truncate_method="random"` offset from
  `(trunc_seed, epoch, sample index)` instead of a per-worker global draw. The
  engine calls `Dataset.set_epoch` before each epoch and shares the epoch with
  persistent workers through a `multiprocessing.Value`, so worker RNG state is
  not captured.
- `trunc_seed` propagates to the copies returned by `with_bounds` and
  `with_config`.
- A resume logs the run id, checkpoint epoch, start epoch, seed, and whether
  the checkpoint carried RNG state.

## 0.1.0

First public release, published to PyPI as `neurogen`.

- The distribution and the import name are both `neurogen`. `pip install
  neurogen` installs exactly one top-level package and the `neurogen` console
  script; `python -m neurogen` runs the same CLI.
- `import neurogen` and `import neurogen.cli` do not import torch,
  transformers, mlflow, seaborn, or sklearn, so the CLI stays fast and a
  machine without torch can still build and dispatch a Modal runtime.
- Builtin models, datasets, strategies, tokenisers, losses, and experiments
  are available out of the box and load from the installed package.
- `neurogen init [NAME]` generates a real importable project with a
  `neurogen.toml` marker, a package, an example experiment, and config
  defaults. It runs no `git init` and no `pip install`.
- Local runs reach builtin and user components by direct Python import: no
  plugin registry and no editable install. `--project PATH` selects a project;
  experiments resolve as `name`, `pkg.mod.name`, `neurogen:name`, or a
  `path/to/file.py`.
- `neurogen deploy` builds a builtin-only Modal image from a locally built
  wheel and shells out to the Modal CLI. Packaging a user project into the
  image is not part of 0.1.
- Python support is 3.12 and 3.13, at `requires-python = ">=3.12,<3.14"`.
- Forgejo Actions CI runs the suite on both supported interpreters, smokes an
  installed wheel from a clean venv, guards the version against the last
  release on every pull request and main push, and publishes a `v*` tag to
  PyPI with twine.
