# Naming conventions: datasets, batches, and strategies

Settled alongside the `TextScalarDataset` addition. Applies to every new
dataset, batch type, and strategy. The goal is that a name states where the
inputs come from and what the model must produce, and that the dataset, its
config, its batch, and its strategy line up.

## The pattern

```
{input}_{output}_dataset          TextSequenceDataset, TextScalarDataset
{input}_{output}_dataset_config   TextSequenceDatasetConfig, ...
{input}_{output}_batch            TextSequenceBatch, TextScalarBatch
{Task}Strategy                    TextSequenceStrategy, ClassificationStrategy
```

- **`input`** describes how the model receives the example: `text` (token ids
  or bytes), `embedding` (a precomputed dense vector), `embedded` (a
  precomputed embedded sequence), `graph` (a citation-graph neighbourhood).
- **`output`** describes what the model must produce: `sequence` (a target
  token sequence), `scalar` (a per-example class/regression target column).
  Output tokens are named for the shape of the supervision, not for the loss.
- **Batch types** use the same `{input}_{output}` stem as the dataset that
  yields them, so a batch is traceable to its producer.
- **Strategies** are named for the **task** (the loss and step logic), which
  may differ from the output token. `ClassificationStrategy` is the task name
  for a scalar target; the dataset and batch still say `scalar`. A strategy
  does not name its input, because it owns loss/step logic that is independent
  of how `x` was encoded. `TextSequenceStrategy` predates this rule and still
  carries its input; renaming it is optional churn.

The axis is deliberately **output**, not target modality. "Sequence" and
"scalar" both describe what the model predicts, so the pair stays parallel.
Avoid names that mix axes (e.g. `text_label` next to `text_sequence`), because
the next dataset will not know which convention to follow.

## Current map

| Dataset | Config | Batch | Strategy |
|---|---|---|---|
| `TextSequenceDataset` | `TextSequenceDatasetConfig` | `TextSequenceBatch` | `TextSequenceStrategy` |
| `TextScalarDataset` | `TextScalarDatasetConfig` | `TokenBatch` (see below) | `ClassificationStrategy` |
| *(embedding-input scalar)* | n/a | `EmbeddingBatch` | `ClassificationStrategy` |
| *(pre-embedded sequence)* | n/a | `EmbeddedSequenceBatch` | n/a |
| *(graph scalar)* | n/a | `CitationGraphDatasetOutput` | n/a |

Known gaps to close when those paths are touched:

- `TokenBatch` names the input, not the output. It should become
  `TextScalarBatch`. Consumers include `ClassificationStrategy`,
  `BinaryCrossEntropyLoss`, `transformer_class.py`, `rhlm_class.py`, and
  `engine.py`; renaming a batch type does not invalidate the IPC cache.
- `CitationGraphDatasetOutput` is the only `...Output` batch; it should be
  `GraphScalarBatch`.
- `EmbeddedSequenceBatch`/`EmbeddingBatch` should share one `embedding`/`embedded`
  stem.

## Config vs constructor

This split is part of the convention, because the cache manifest is derived
from the config.

- **Config fields** shape the cached frame: column selection (`x`, `y`,
  `id_col`, `meta_cols`), filters and time windows, row-dropping policies
  (`min_len`, `truncate_method="drop"`), and `subsample`. A new config field
  invalidates the cache by default.
- **Per-item, post-cache values** go in the constructor, not the config:
  per-row callables such as the target `formatter`. They run inside
  `__getitem__` and never shape the frame.
- Constructor callables must be picklable (module-level functions or frozen
  dataclasses), because datasets are served through persistent DataLoader
  workers and Modal dispatch. Put reusable ones under `data/formaters/`.
- Post-cache config fields (those applied only in `__getitem__`, e.g.
  `max_len`, `offset`, `n_targets`, `pad`, `truncate`, `add_special_tokens`,
  `tokenizer_name`) are added to the dataset's `CACHE_EXCLUDE` so changing them
  reuses the cache. The one trap: `truncate_method="drop"` applies `max_len`
  during the build, so the effective limit is recorded separately as
  `drop_max_len` rather than relying on the excluded field.

## Project example names

`neurogen init --examples` writes two classification experiments:

- `builtin_example` uses only builtin components plus its config module.
- `local_example` uses project copies under `<package>/datasets/`,
  `<package>/models/`, and `<package>/strategies/`.

Project copies carry the `My` prefix so they cannot shadow the builtin names
they were copied from. The module name is snake_case and the class name keeps
the builtin stem:

| Builtin | Project copy |
|---|---|
| `TextScalarDataset` | `my_text_scalar_dataset.py` / `MyTextScalarDataset` |
| `TransformerClass` | `my_transformer_class.py` / `MyTransformerClass` |
| `ClassificationStrategy` | `my_classification_strategy.py` / `MyClassificationStrategy` |
| `LowercaseOp` | `<package>/preprocess/my_lowercase.py` / `MyLowercase` |

The copies are full implementations, not subclasses of the builtins. The
prefix marks them as project code the user is expected to edit. Config module
names match the experiment stem: `config/builtin_example.py` and
`config/local_example.py`.

Project preprocess ops follow the same rule one directory over. The module stem
is the op name given to `@preprocess_op(...)`, so `my_lowercase.py` registers
`my_lowercase` beside the builtin `lowercase` (`LowercaseOp`), and the class
drops the builtin `Op` suffix and keeps the `My` prefix: `MyLowercase`, with
its `MyLowercaseConfig`. An op name starts with a lowercase letter and
continues with letters, digits, `_`, or `-`. Project ops are discovered from
source, so the name in the decorator, not the module path, is what the
pipeline resolves.

The scaffold does not create `<package>/tokenisers/`. Custom tokenisers live
there when a project adds one; a new project does not start with an empty
package directory.
