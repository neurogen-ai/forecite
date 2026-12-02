# Data pipeline

`data/` covers everything between raw parquet files and model-ready batches:
sources (where data lives), the preprocess and engineer pipelines (batch ETL),
datasets and samplers (per-example serving), and formaters (per-row value
transforms).

Code: src/neurogen/data/

## Sources

Two protocols define the interface:

- `DataSource` - a handle that resolves to a path readable by the current
  process. Local files resolve to `base_dir / name`; Modal volumes resolve to
  `/modal/<volume>/<name>` inside a container.
- `SourceBackend` - a named factory for data sources, built from a config dict.

Backends register themselves via `@register_source_backend("local" | "modal")`.
The CLI selects one with `--source-backend`; see [apps.md](apps.md) for the
flags. Adding a backend means implementing both classes and registering them.

Code: src/neurogen/data/sources/base.py, src/neurogen/data/sources/registry.py,
src/neurogen/data/sources/local.py, src/neurogen/data/sources/modal.py

## Preprocess pipeline

The pipeline is described by an ordered tuple of step specs:

- `CleanStep` - one text column, with flags for lowercasing, quality-marker
  nulling, language policy, length trim, and terminal-period requirement
- `DropNaStep` - drop rows null in any of the given columns
- `TokeniseStep` - tokeniser key + columns
- `EmbedStep` - embedder reference + constructor kwargs + columns

Each spec is a frozen kw-only dataclass with a `tag` literal for
serialisation (`step_to_dict` / `step_from_dict` dispatch on the tag). The
CLI parses ordered `--op` flags into this tuple. See [apps.md](apps.md) for the
flag surface.

`PreprocessJob` is a frozen, serialisable description of a job: global filter
and partition parameters plus the `steps` tuple. It carries no runtime state;
`Runtime.run_preprocess` decides whether to run it locally or dispatch it to a
remote container (the Modal runtime pickles whole jobs via `fn.remote(job)`, so
step specs need only be picklable, but dict serialisation is kept for metadata
and tests).

`run_preprocess_pipeline` scans all parquet files under the origin source,
applies global filters up front:

- license filter (`is_license_safe`, off by default; `--filt-license` enables
  it and then reads the column)
- publication date window (`start_date` inclusive, `end_date` exclusive)
- field id, language, and document type whitelists

Optionally, it numbers the rows first (`--assign-id`, off by default; ids are
the row number offset by the row count the destination already holds, which
keeps one id space for the destination across every run that feeds it). With
numbering on, the anti-join against rows already in the destination is
skipped, because assigned ids no longer identify the rows they came from. A
run then appends without de-duplicating them, and any `id` column the source
carried is overwritten with its values dropped; both cases log a warning. It
then assigns rows to partitions (`--partitions` or `--rows-per-part`;
defaults to one partition per input file), and processes each partition in
sequence, applying
license scrubbing first (when
`replace_non_permissive_cols` is non-empty, those columns are nulled where
`is_license_safe` is false; this reads the column even with the filter off),
then each pipeline step in order via its registered handler (`HANDLERS`),
sinking to `part_<i>.parquet` with zstd compression. Step handlers:

- **CleanStep** - see below.
- **DropNaStep** - `lf.drop_nulls(subset=cols)`.
- **EmbedStep** - embed columns are wrapped in BOS/EOS tokens, concatenated,
  and encoded via `map_batches`. Output column: `<cols>_embedding` as a
  fixed-width Float32 array.
- **TokeniseStep** - `<col>_tokens` as `pl.List(pl.UInt16)`, nulls become empty
  lists.

A `metadata.json` of all job params (including the serialised steps) is written
alongside the parts. `--dry-run` slices 500 rows and prints the result. It still
writes `metadata.json`.

Code: src/neurogen/data/preprocess/steps.py,
src/neurogen/data/preprocess/pipeline.py,
src/neurogen/apps/preprocess_ops.py

### CleanStep semantics

Applied to a single column, in order: lowercase (optional) → quality markers →
language handling → length trim → terminal period. Rows whose text contains any
`EXCLUDE_QUALITY` substring (boilerplate like "log in", "uses cookies", "an
abstract is not available") are nulled unless `drop_quality=False`. Rows
containing a non-English marker from `EXCLUDE_LANG` (CJK function words,
accented characters) follow `lang_policy`: `mark` sets `language` to
`"unknown"` without dropping (default), `drop` removes them, `off` ignores
them.

Length trim (`LengthTrim`) rules:

- `min_chars` is a hard minimum: rows with `len_chars < min_chars` are dropped.
- When `max_sigma` is set, mean/std of character length are computed once per
  column per partition (one streaming collect) and rows with
  `len > mean + max_sigma * std` are dropped.
- There is deliberately **no lower statistical bound**: short rows are governed
  solely by `min_chars`.

Tokenise/embed/dropna steps map directly: `--op "tokenise:<cols>,tokeniser=whitespace"`,
`--op "embed:<cols>,embedder=hf:modernbert-base"`, `--op "dropna:<cols>"`.
The `tokeniser=` and `embedder=` references are validated when the CLI parses
the ops, so a malformed scheme or an unknown `builtin:` tokeniser name fails
before the pipeline starts (no progress bar).

`--op "tokenise:<cols>"` writes one `pl.List(pl.UInt16)` column per source
column, named `<col>_tokens` by default; `--op "embed:<cols>"` writes
`<col>_embedding`. Pass `suffix=` inside the op to change the extension,
e.g. `--op "tokenise:title,suffix=_tok"` writes `title_tok`. Constructor
kwargs for every tokenise/embed op come from `--tokeniser-kwargs` /
`--embedder-kwargs` (comma-separated `key=value`, JSON-decoded values,
merged across repeated flags). Tokeniser kwargs bypass the tokeniser disk
cache so they always take effect; the Hugging Face hub cache still avoids a
re-download.

`--op "byte-encoding:<cols>"` writes one `pl.Binary` column per source column,
named `<col>_bytes` by default (override with `suffix=`, e.g.
`--op "byte-encoding:title,suffix=_raw"`). String columns are cast straight to their raw UTF-8
bytes (Polars' `str.encode` only does hex/base64, so `cast(pl.Binary)` is the
native path); every other scalar dtype is cast through `pl.String` to its
canonical text bytes. Binary input is passed through unchanged. Nulls are
preserved (not filled), and an existing `<col>_bytes` target is replaced.
Nested dtypes have no native string cast and raise a Polars error.

Code: src/neurogen/data/preprocess/clean.py,
src/neurogen/data/preprocess/tokenise.py, src/neurogen/data/preprocess/embed.py

### Embedders

Embedders implement the `TextEmbedder` protocol: `output_shape` plus
`encode(texts) -> list[Any]`, registered under a string key with
`@register_embedder`. `output_shape` is the shape of one row's value,
excluding the batch dimension: `(H,)` for a plain vector, `(k, H)` for a
stack of vectors. `_run_embed` builds a matching (possibly nested) fixed-size
polars `Array` dtype from it.

An embedder is selected with a reference of the form `<scheme>:<name>`. A bare
name defaults to the `hf` scheme, so existing keys keep working. The schemes
are:

- `hf:name` - a HuggingFace embedder resolved through `EMBEDDERS` (metadata)
  and `_EMBEDDERS` (class). BOS/EOS wrapping is taken from the metadata.
- `local:name` - a model registered in the local model registry; the
  constructed object must satisfy `TextEmbedder`.
- `tf:name` - accepted by the parser; the loader is not implemented yet.

The local registry is populated from the `[models]` table in the project
`config.toml`. Each entry names a model and its four paths:

```toml
[models.rhlm-example]
config = "example_local_embedder/config.json"
code = "example_local_embedder/model.py"
weights = "example_local_embedder/weights.pt"
tokenizer = "example_local_embedder/tokenizer"
```

Relative paths resolve against the repo root; absolute paths are used as-is.
`LocalRuntime` registers the table on construction, so `local:rhlm-example`
resolves with no CLI flag. Entries can also be added from Python with
`register_model`. A malformed table (unknown or missing keys, non-string path,
or a name containing `: / \\ " '`) fails loudly at registration with the
offending entry named.

Malformed references fail at CLI parse time with a message naming the input,
the expected `<scheme>:<name>` format and the valid schemes. Registered local
model names may not contain `:`, `/`, `\\`, `"` or `'`.

Currently registered HF keys (defined in `EMBEDDERS`):

- `modernbert-base` - answerdotai/ModernBERT-base, 768-dim
- `modernbert-embed-base` - nomic-ai/modernbert-embed-base, 768-dim

Both use `HuggingFaceEmbedder`: lazy loading, mean pooling, configurable dtype
(bfloat16 default), device, batch size, optional torch.compile. Empty texts are
replaced with the unk token before encoding. The registry also carries each
key's BOS/EOS tokens so the pipeline can wrap inputs consistently.

On the modal runtime, `runtime.get_embedder` may return the Modal GPU-backed
implementation instead; the pipeline code is identical either way.

Code: src/neurogen/data/preprocess/embed.py,
src/neurogen/data/preprocess/embed_huggingface.py,
src/neurogen/data/preprocess/embed_modal.py,
src/neurogen/data/preprocess/model_ref.py,
src/neurogen/data/preprocess/models.py, config/config.example.toml

### Tokeniser

Wraps a HuggingFace `AutoTokenizer` (`use_fast=False`). On first use it
downloads and saves the tokeniser locally; subsequent partitions reuse the
loaded instance. Adds BOS/EOS special tokens, no truncation or padding.

Code: src/neurogen/data/preprocess/tokenise.py

## Engineer pipeline

Same job-object pattern as preprocess (`EngineerJob` -> `run_engineer_pipeline`,
dispatched by `Runtime.run_engineer`). Reads the origin dataset, splits into 64
partitions by default, and computes:

- **Column lengths** - `<col>_len` for each `len_cols` entry (string or list
  columns only).
- **Years to first citation** - two paths:
  - from the paper's own `counts_by_year` array: `counts_by_year_delta` (years
    minus publication year) and its first element;
  - from the citation graph: explode `referenced_works`, invert to get citing
    dates per cited id, join back, then derive `cited_by_delta_years_first`
    and `cited_by_delta_days_first`.

The years-to-first path requires `publication_date` as a date type and
list-typed `referenced_works` and `counts_by_year_years`. Older staged datasets
that store these as string/binary columns fail here and need re-staging.

The file also contains `run_dbscan_on_chunk`, which clusters per-paper citation
distributions with DBSCAN (eps=15, weighted by counts) to find citation-count
clusters, centroids, member sizes, and noise ratio. It is not called by the
main pipeline loop yet.

Output is zstd parquet parts plus `metadata.json` recording the job parameters
and the runtime that produced the dataset (`local` or `modal`).

Code: src/neurogen/data/pipeline/engineer.py

## Describe

`DescribeJob` backs the `describe` CLI app: time-window filtering on a chosen
column, optional Polars filter expression, per-column statistics with optional
bucket boundaries. Dispatched through `Runtime.run_describe`.

Code: src/neurogen/data/pipeline/describe.py, src/neurogen/apps/describe.py

## Datasets

Datasets are PyTorch `Dataset`s configured by Pydantic models and instantiated
through the `@component` factory pattern. Two text datasets ship:

- **TextSequenceDataset** - concatenates the
  requested token columns (for example `x = ["title", "abstract_tokens"]`)
  into a padded, truncated token sequence and returns a `TextSequenceBatch`
  per example whose target is the input window shifted by `offset`
  (`offset=0` is a plain autoencoder). Pair it with `TextSequenceStrategy`.
- **TextScalarDataset** - the classification
  sibling: the same token columns, but the target comes from a dedicated `y`
  column and is formatted by a per-row `formatter` supplied to the
  constructor (default: a `(1,)` float tensor; `ThresholdTargetFormater` for
  binary labels). Returns a `TokenBatch` for `ClassificationStrategy`.

Neither builds a citation-graph neighbourhood, so they suit Transformer-style
sequence and classification models.

Their configs carry the knobs a run needs:

- columns: `x` (token columns), `id_col`, `meta_cols`, `filter`
- padding and truncation: `max_len`, `pad_token_id`, `pad`, `truncate`,
  `truncate_method`, `min_len`, `byte_align`, `add_special_tokens`,
  `tokenizer_name`
- temporal windowing: `time_col`, `t_start`, `t_end`
- sampling: `subsample`
- outputs: `return_id`; `TextSequenceDataset` adds `offset` and does not take
  `y` (its target is the offset view of the input). `TextScalarDataset` adds
  `y`, uses the constructor `formatter` instead of a `theta` config field, and
  does not take `offset`.

`byte_align` (`off`, `left`, `right`, `both`; default `off`) aligns the
per-item truncation window to UTF-8 character boundaries, so a multi-byte
character is not cut in half. `left` rounds the start up to the next character,
`right` pulls the end back to the current character's lead byte and shifts the
start left to keep the window full, and `both` may return a shorter window and
pad the tail. The start and continuation mask is computed on the raw bytes
before BOS/EOS injection, so special ids are boundaries rather than
continuations. Only a byte-encoded (`pl.Binary`) column can be aligned, and only
one source column, because the cached column concatenates `x` and a boundary
between columns is not a character edge. Alignment reworks the window at read
time and does not change the cached frame.

`with_window(t_start=..., t_end=...)` returns a copy over the same source with
updated time bounds. Eval's sliding windows require that method through the
`WindowedDataset` protocol, so any dataset exposing it with the same
keyword-only semantics can be evaluated.

Columnar datasets share one IPC cache module. Each dataset writes one Arrow IPC
file per column under `<cache_root>/hot/<name>/` (streamed with `sink_ipc`),
reuses them when the recorded manifest matches and `auto_remove=False`, and
otherwise rebuilds them.

Code: src/neurogen/data/datasets/types.py,
src/neurogen/data/datasets/text_sequence_dataset.py,
src/neurogen/data/datasets/text_scalar_dataset.py,
src/neurogen/data/datasets/ipc_cache.py

## Samplers

- **AutoBinnedSampler** - a `WeightedRandomSampler` that bins the target column
  (from `df_y` or an attribute), computes inverse-frequency bin weights, and
  samples uniformly across bins. For heavily skewed citation targets. Runs the
  target through the dataset's `_format_y` first, so it matches what the loss
  will see.
- **PortionSampler** - draws a fixed number of random indices without weights;
  cheap subsampling.

Code: src/neurogen/data/samplers/auto_binned_sampler.py,
src/neurogen/data/samplers/portion_sampler.py

## Formaters

A `Formater` is a per-row callable that transforms already-selected values into
model tensors. It deliberately does not choose columns; datasets own column
selection, formaters own value formatting.

- **GraphFormater** - tensor conversion, x truncation, graph_x pad/truncate to
  `top_k`, class-weight lookup.
- **CitationGraphFormater** - flattening and padding to `max_len` /
  `graph_max_len` with the pad token id, plus mask construction.

Formaters are frozen dataclasses, so they compose cleanly with the Pydantic
dataset configs.

Code: src/neurogen/data/formaters/base.py, src/neurogen/data/formaters/graph.py,
src/neurogen/data/formaters/citation_graph.py
