# Data pipeline

`data/` covers everything between raw parquet files and model-ready batches.
It holds four layers:

- sources, where the data lives
- the preprocess and engineer pipelines, which are batch ETL
- datasets and samplers, which serve per example
- formaters, which transform values per row

Code: src/neurogen/data/

## Sources

`SourceHandler` is the abstract dataset source type. Each backend implements
`resolve()` for input paths and `resolve_output()` for ETL output paths. Config
is validated only when the selected handler is built, or when its path method
is called:

- `LocalSourceHandler` resolves `base_dir / name` and checks the dataset
  directory for an input. `resolve_output()` returns the path without requiring
  it to exist yet.
- `ModalSourceHandler` resolves `/modal/<volume>/<name>` and checks that the
  runtime mounted the volume. `resolve_output()` checks the mount but not the
  dataset directory. The handler does not mount anything; Modal attaches
  volumes when the image and function are built.
- `S3SourceHandler` lists and stages `s3://<bucket>/<prefix>` into a local
  directory for input. `resolve_output()` raises `NotImplementedError` because
  S3 dataset upload is not implemented. Artifact and checkpoint uploads use
  the artifact processors instead.

`SourceResolver` parses one loc and builds only the selected handler. Loading
the environment does not validate every `[source.*]` section, so an `s3://`
dataset never fails because `[source.local].base_dir` is missing or empty.
Handlers compare by type, `loc`, `name`, `dataset`, and validated config, so a
handler restored from a Modal pickle equals a freshly constructed one. Resolved
staging paths and clients do not participate in the comparison.
The data-pipeline apps still accept `--source-backend`; see
[apps.md](apps.md) for the flags.

Code: src/neurogen/data/sources/base.py, src/neurogen/data/sources/resolver.py,
src/neurogen/data/sources/local.py, src/neurogen/data/sources/modal.py,
src/neurogen/data/sources/s3.py

## Dataset locations

`resolve_dataset_source(loc, env, ...)` decides the backend from the dataset
`loc`. An explicit scheme wins; a bare name follows `[source].default`:

| `loc` | Backend |
| --- | --- |
| `s3://<bucket>[/<prefix>]` | S3-compatible object storage, staged into a local directory |
| `local:<name>` | the local backend, under `[source.local].base_dir` |
| `modal:<name>` | the Modal backend, under `[source.modal].volume` |
| `modal://<volume>/<name>` | the Modal backend with an explicit volume |
| `<name>` | the backend named by `[source].default` |

Any other value with a `scheme://` form raises instead of resolving as a
dataset name. The selected handler validates only its own section. Passing
`dataset="train"` or `dataset="val"` lets the S3 handler use a matching split
directory below the staged prefix when that directory holds parquet files at
any depth. The flat-prefix fallback requires parquet files directly at the
staged root; parquet files that exist only in nested directories do not make
the prefix flat. When neither form matches, resolution fails and names the
available splits.

`[source.s3]` carries the machine transport identity. The bucket and prefix come
from the dataset `loc`; none of these keys names a secret.

```toml
[source.s3]
endpoint_url = "https://<account>.r2.cloudflarestorage.com"
region = "auto"
path_style = true
staging_dir = "/workspace/data-staging"
```

Credentials come from the standard AWS environment and instance chain.
Cloudflare R2 is addressed as `s3://` with that endpoint and region, not as a
separate `r2://` scheme.

Staging tuning is per run, not machine settings. `resolve_dataset_source`
takes `max_workers` (default 4), `retries` (default 3), and `disk_reserve`
(default `10 GiB`), and the experiment passes its configured values when it
constructs the source. `disk_reserve` is parsed to bytes at the constructor
boundary.

### S3 dataset staging

A stage lists every `*.parquet` object under the prefix, sorts the keys
deterministically, and downloads missing or changed objects into the configured
staging directory. An object whose recorded size and ETag still match is
skipped. Downloads write a temporary file and rename it into place, then
validate the byte count and, for a single-part ETag, the MD5 digest. A size or
ETag mismatch fails that object and aborts the stage.

The staging `manifest.json` records the bucket, prefix, stage start and
completion times, and for each object its key, size, ETag, last-modified time,
local staged path, complete marker, and per-object start and completion times.
A failed stage leaves the previous complete files and manifest intact.

Before downloading, a preflight compares the pending byte count plus
`disk_reserve` with the available space and fails with both numbers and the
reserve in the message.

The default staging root is `<CACHE_ROOT>/remote/<bucket>/<prefix>/`. Setting
`[source.s3].staging_dir` replaces `<CACHE_ROOT>/remote` and keeps the bucket and
prefix path below it. The dataset IPC cache stays under
`<CACHE_ROOT>/hot/<name>/`.

For a Modal job, the container environment rewrites an absent or host-path
`staging_dir` to `/modal/<staged_volume>/remote`. That keeps staged data on the
mounted staged volume instead of an ephemeral container path or the checkpoint
volume. An explicitly configured `/modal/...` staging path is preserved.

`source_stamp` in `neurogen.data.datasets.ipc_cache` uses the manifest size and
ETag rather than the staged file `mtime_ns`. Re-downloading unchanged bytes
therefore hits the existing IPC cache, while a changed ETag or size misses it.

`cache list` reports the remote source, staged size, and object count.
`cache build` stages the source before writing the IPC cache. `cache remove`
deletes the named cache's staging files and IPC cache, keeps staging that a
remaining cache still references, and never deletes remote objects. See
[apps.md#cache](apps.md#cache).

### Uploading data to S3

`neurogen` writes artifacts and checkpoints to S3, but it does not write
datasets. No app uploads a dataset, and `cache remove` never deletes remote
objects. Upload the parquet files with a separate tool before pointing a
dataset `loc` at the prefix.

`rclone` suits a large dataset. It uploads many files in parallel, retries a
failed file, skips files that already arrived, and adjusts the provider-specific
behaviour from the remote's `provider` setting. Configure a remote with
`rclone config` as shown in
[MLflow-Cloud.md](MLflow-Cloud.md#option-b-rclone-sync-recommended-for-automation),
then copy the parts:

```bash
rclone copy ./parts r2:bucket/datasets/<name> \
  --transfers 8 --checkers 16 \
  --s3-chunk-size 64M --s3-upload-concurrency 8 \
  --progress
```

`--s3-chunk-size` sets the multipart part size. S3-compatible stores require at
least 5 MiB for every part except the last, and 64 MiB is a safe default for R2
and MinIO.

The AWS CLI reaches the same endpoint:

```bash
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
aws s3 cp ./parts s3://bucket/datasets/<name>/ --recursive \
  --endpoint-url https://<account>.r2.cloudflarestorage.com \
  --region auto
```

The endpoint and `--region auto` match the `[source.s3]` values, and both tools
use the same AWS credential chain. Add `--checksum-algorithm CRC32` if the AWS
CLI reports a checksum error, because some S3-compatible stores reject its newer
default.

An upload is not atomic. A stage lists every `*.parquet` object under
the prefix when the run starts, so an interrupted or concurrent upload can be
staged and read as a complete dataset. Upload into a temporary prefix and copy
to the final prefix after the last part lands, or keep the dataset `loc` off the
live prefix until the upload finishes.

Re-uploading a part with different bytes changes its size or ETag. The next
stage downloads it again, and the dataset IPC cache misses on the changed
`source_stamp`.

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
and partition parameters plus the `steps` tuple. It carries no runtime state.
`Runtime.run_preprocess` decides whether to run it locally or dispatch it to a
remote container. The Modal runtime pickles whole jobs through `fn.remote(job)`,
so step specs need only be picklable. Dict serialisation is kept for metadata
and tests.

`run_preprocess_pipeline` scans every parquet file under the origin source and
sinks the result to partitioned zstd parquet.

Global filters run up front, before any partition is processed:

- license filter: `--filt-license` drops rows where `is_license_safe` is false.
  The column is read only when the filter is on.
- publication date window: `start_date` is inclusive and `end_date` is
  exclusive.
- field id, language, and document type whitelists.

Row numbering is off by default. `--assign-id` writes the row number into `id`,
offset by the row count the destination already holds. One id space therefore
spans every run that feeds the destination.

Numbering changes how existing rows are handled. The anti-join against rows
already in the destination is skipped, because assigned ids no longer identify
the rows they came from. The run appends without de-duplicating them, so
re-applying the same source duplicates those rows. An `id` column the source
carried is overwritten and its values are dropped. Both cases log a warning.

Partitions come from `--partitions` or `--rows-per-part`. With neither set, each
input file becomes one partition. Each partition is then processed in sequence:

1. License scrubbing. When `replace_non_permissive_cols` is non-empty, those
   columns are nulled where `is_license_safe` is false. The column is read even
   with the filter off.
2. Each pipeline step, in order, through its registered handler.
3. A sink to `part_<i>.parquet` with zstd compression.

Each step handler owns one transformation of the partition:

- **CleanStep** - see below.
- **DropNaStep** - `lf.drop_nulls(subset=cols)`.
- **EmbedStep** - embed columns are wrapped in BOS/EOS tokens, concatenated,
  and encoded via `map_batches`. The output column is `<cols>_embedding`, a
  fixed-width Float32 array.
- **TokeniseStep** - one `<col>_tokens` column of `pl.List(pl.UInt16)`, with
  nulls as empty lists.

A `metadata.json` of all job params (including the serialised steps) is written
alongside the parts. `--dry-run` slices 500 rows and prints the result. It still
writes `metadata.json`.

See [apps.md#preprocess](apps.md#preprocess) for the `--op` flag syntax.

Code: src/neurogen/data/preprocess/steps.py,
src/neurogen/data/preprocess/pipeline.py,
src/neurogen/apps/preprocess_ops.py

### CleanStep semantics

CleanStep transforms a single text column. The stages run in order: lowercase
(optional), quality markers, language handling, length trim, then terminal
period. Rows whose text contains any `EXCLUDE_QUALITY` substring are nulled
unless `drop_quality=False`. The list covers boilerplate such as "log in",
"uses cookies", and "an abstract is not available".

Rows containing a non-English marker from `EXCLUDE_LANG` follow `lang_policy`.
The markers are CJK function words and accented characters. `mark` sets
`language` to `"unknown"` without dropping, and it is the default. `drop`
removes the rows. `off` ignores the markers.

Length trim (`LengthTrim`) has three rules:

- `min_chars` is a hard minimum. Rows with `len_chars < min_chars` are dropped.
- With `max_sigma` set, the mean and standard deviation of character length are
  computed once per column per partition. Rows with `len > mean + max_sigma *
  std` are dropped.
- There is no lower statistical bound. Short rows are governed only by
  `min_chars`.

The `tokeniser=` and `embedder=` references are validated when the CLI parses
the ops. A malformed scheme or an unknown `builtin:` tokeniser name fails
before the pipeline starts, with no progress bar.

Code: src/neurogen/data/preprocess/clean.py,
src/neurogen/data/preprocess/tokenise.py, src/neurogen/data/preprocess/embed.py

### Tokenise, embed, and byte-encoding steps

Each step writes one derived column per source column, named `<col><suffix>`.
The defaults are `_tokens` for tokenise, `_embedding` for embed, and `_bytes`
for byte-encoding.

TokeniseStep produces `pl.List(pl.UInt16)` columns. Nulls become empty lists.
Constructor kwargs apply to every tokenise op in the run. Tokeniser kwargs
bypass the tokeniser disk cache, so they always take effect. The Hugging Face
hub cache still avoids a re-download.

EmbedStep produces one column per source column, using a fixed-width array
dtype built from the embedder's `output_shape`. Constructor kwargs apply to
every embed op in the run.

Byte-encoding produces one `pl.Binary` column per source column. String columns
are cast straight to their raw UTF-8 bytes, because Polars' `str.encode` only
does hex or base64 and `cast(pl.Binary)` is the native path. Every other scalar
dtype is cast through `pl.String` to its canonical text bytes. Binary input is
passed through unchanged. Nulls are preserved, not filled. An existing
`<col>_bytes` target is replaced. Nested dtypes have no native string cast and
raise a Polars error.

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

Relative paths resolve against the project root; absolute paths are used as-is.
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

- **TextSequenceDataset** - concatenates the requested token columns into a
  padded, truncated token sequence. For example, `x = ["title",
  "abstract_tokens"]` names two columns. Each example returns a
  `TextSequenceBatch` whose target is the input window shifted by `offset`, so
  `offset=0` is a plain autoencoder. Pair it with `TextSequenceStrategy`.
- **TextScalarDataset** - the classification sibling. It takes the same token
  columns, but the target comes from a dedicated `y` column. A per-row
  `formatter` supplied to the constructor formats it. The default is a `(1,)`
  float tensor. `ThresholdTargetFormater(thresholds=[...])` takes the inner
  boundaries between adjacent classes, so the class count is
  `len(thresholds) + 1`, and emits a `(1,)` `torch.long` class index. Binary
  classification is one boundary, for example `thresholds=[0.5]`. The dataset
  also takes a `thresholds=` convenience that builds the formatter. Each
  example returns a `TokenBatch` for `ClassificationStrategy`.

Neither builds a citation-graph neighbourhood, so they suit Transformer-style
sequence and classification models.

Their configs carry the knobs a run needs:

- columns: `x` (token columns), `id_col`, `meta_cols`, `filter`
- padding and truncation: `max_len`, `pad_token_id`, `pad`, `truncate`,
  `truncate_method`, `min_len`, `byte_align`, `add_special_tokens`,
  `tokenizer_name`
- temporal windowing: `time_col`, `t_start`, `t_end`
- sampling: `subsample`
- outputs: `return_id`; `TextSequenceDataset` adds `offset` and `n_targets`
  and does not take `y` (its target is the offset view of the input).
  `TextScalarDataset` adds `y`, takes the label transform from the constructor
  as a `formatter` or a `thresholds=` list, and does not take `offset`.

`offset` shifts the target window relative to the start of `x`. `n_targets`
(`None` by default) keeps only the final `n_targets` positions of that offset
target, so an explicit value returns a shorter `y`. `None` stores `max_len` as
the effective target length and leaves `y` unchanged. The trim runs on the
unpadded target after regular truncation, then `y` pads to the target length,
and the dataset recomputes `target_mask` and `n_bytes` from the final target.

`byte_align` (`off`, `left`, `right`, `both`; default `off`) aligns the
per-item truncation window to UTF-8 character boundaries, so a multi-byte
character is not cut in half.

- `left` rounds the start up to the next character.
- `right` pulls the end back to the current character's lead byte, then shifts
  the start left to keep the window full.
- `both` may return a shorter window and pad the tail. The start and continuation mask is computed on the raw bytes
before BOS/EOS injection, so special ids are boundaries rather than
continuations. Only a byte-encoded (`pl.Binary`) column can be aligned, and only
one source column can be named. The cached column concatenates `x`, and a
boundary between columns is not a character edge. Alignment reworks the window at read
time and does not change the cached frame.

`with_window(t_start=..., t_end=...)` returns a copy over the same source with
updated time bounds. Eval's sliding windows require that method through the
`WindowedDataset` protocol, so any dataset exposing it with the same
keyword-only semantics can be evaluated.

Columnar datasets share one IPC cache module. Each dataset writes one Arrow IPC
file per column under `<cache_root>/hot/<name>/` (streamed with `sink_ipc`),
reuses them when the recorded cache fingerprint matches and `auto_remove=False`,
and otherwise rebuilds them. The fingerprint covers the dataset class, its
cache-shaping config, and the source identity. `manifest.json` also records the
requesting experiment for `cache list` and `cache remove`, but the experiment
name is not part of the fingerprint: different experiment files share a cache
when their dataset class, config, and source identity match.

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
model tensors. It does not choose columns, because datasets own column
selection and formaters own value formatting.

- **GraphFormater** - tensor conversion, x truncation, graph_x pad/truncate to
  `top_k`, class-weight lookup.
- **CitationGraphFormater** - flattening and padding to `max_len` /
  `graph_max_len` with the pad token id, plus mask construction.

Formaters are frozen dataclasses, so they compose cleanly with the Pydantic
dataset configs.

Code: src/neurogen/data/formaters/base.py, src/neurogen/data/formaters/graph.py,
src/neurogen/data/formaters/citation_graph.py
