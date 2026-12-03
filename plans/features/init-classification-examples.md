# Init classification examples

Status: superseded by `plans/releases/0.8.0.md`. The `Tiny*` local
subclasses described here were removed; the canonical examples now copy real
implementations with the `My` prefix and use the `builtin_example` and
`local_example` stems. This record stays as the v0.5 implementation history.

## Goal

Make the project `init` scaffolds use the classification path the framework
now supports (`TextScalarDataset` + `ClassificationStrategy`) instead of the
text-generation example, and ship two examples that demonstrate the two import
stories: builtin-only and local-import.

## Decisions

### Two examples

- `classification_example` - every component (`TextScalarDataset`,
  `TransformerClass`, `ClassificationStrategy`, `BinaryCrossEntropyLoss`,
  `BinaryClassificationTracker`) is imported from `neurogen`.
- `custom_import_example` - the same task wired from the local
  `TinyClassificationStrategy`, `TinyModel`, and `TinyScalarDataset` modules
  under the project package.

Names. `classification_example` names the task and the `_example` suffix marks
it as a demo. `text_classification_example` was rejected as needless length for
a CLI stem; `classifier_example` names the actor rather than the task.
`custom_import_example` reads as "custom-import example" and mirrors the
builtin/local split. `import_custom_example` was rejected because "import
custom" is a verb phrase; `custom_model_example` was rejected because the file
also imports a local dataset, strategy, and config.

### Generated data

`init` writes a single `data/example/data.parquet`: `id` (int), `tokens`
(pre-tokenised `list[int]`), and `targets` (float, binary `0.0`/`1.0` for
classification). Both examples read it through `TextScalarDataset` and split
train/val by row id (`id % 5 != 0` / `== 0`) rather than shipping two files.
The two splits carry distinct dataset names (`example_train`/`example_val`)
so they keep separate IPC caches. `TinyScalarDataset` does not override
`__init__`, so the base `with_config`/`with_window` copies keep working; a
`for_split` classmethod builds the train or val config. Targets are binary,
not continuous `[0, 1]`: continuous targets are a regression task and do not
fit `ClassificationStrategy`.

### Example gate and `.gitignore`

- `--examples/--no-examples` (default on) gates the example code and data.
  `--no-examples` still creates the package directories with their
  `__init__.py` files so the package imports.
- `--gitignore/--no-gitignore` (default on) gates the file.
- An existing `.gitignore` is never overwritten. The neurogen defaults are
  appended inside `# --- neurogen defaults ... ---` delimiters after
  confirmation, or unconditionally with `--force`; a re-run replaces only that
  block.
- The block ignores `<package>/config/*.py` and keeps
  `<package>/config/__init__.py`, so instance configs stay machine-local while
  the package stays importable. Users who want to track their configs can drop
  the two lines.

### Data-layer fixes (required)

- `TextScalarDataset` selected a literal `y` column instead of `config.y`, so
  a `targets` column failed at cache-build time. It now selects `config.y` and
  keeps the `y` cache stem.
- `default_collate` cannot collate a `TokenBatch` field that is `None` for
  every item. Added `collate_token_batches`, used by both examples.
