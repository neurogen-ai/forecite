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

`PreprocessJob` is a frozen, serialisable description of a run: the origin and
destination sources, an ordered tuple of `OpStep` specs, partition and
compression settings, the row-numbering and dry-run flags, the staging-cache
switches, and the CLI params dict. It carries no runtime state.
`Runtime.run_preprocess` decides whether to run it locally or dispatch it to a
remote container. The Modal runtime pickles whole jobs through `fn.remote(job)`,
so a job only has to be picklable; `neurogen_version` records the dispatching
client and the container refuses a mismatch. Dict serialisation (`to_dict` /
`from_dict`) is kept for metadata and tests.

`run_preprocess_pipeline` scans every parquet file under the origin source and
sinks the result to partitioned zstd parquet.

### Op steps

An `OpStep` is a frozen kw-only dataclass: a `tag` literal of `"op"`, the `op`
name as registered, the `module` and `cls` that implement it, and `config`, the
validated op config as a JSON-compatible dict. `step_to_dict` and
`step_from_dict` serialise it. `step_from_dict` also upgrades job dicts written
before the op protocol: the legacy `drop_na`, `tokenise`, `embed`, and
`byte_encoding` tags map to the equivalent builtin op name, module, class, and
config fields. Any other tag, and any unknown field, is rejected.

`StepContext` is the context handed to every op: the runtime, the partition
index, a logger, and the per-run embedder cache behind `get_embedder`. It is
non-frozen on purpose, because it holds mutable runtime objects.

### Op protocol, registry, and lazy loading

An op is a class satisfying the `PreprocessOp` protocol: a pydantic `config`
model, an `__init__(config)`, a `process(lf, ctx)` returning a new `LazyFrame`,
and a `scope` of `"dataset"` or `"partition"`. `@preprocess_op(name)`
registers a class under that name and checks all of it up front: the name must
match `^[a-z][a-z0-9_-]*$`, `config` must be a `BaseModel` subclass, the
constructor must take one config argument, `process` must take `(lf, ctx)`, and
`scope` must be one of the two values (default `"partition"`).

An `OpRef` is the import-free record of an op: its `name`, `module`, `cls`,
`origin` (`builtin` or `project`), and, for project ops, the `source` path.
`OpRegistry` indexes refs by name, lists them sorted, resolves a name, and
imports a class on demand through `load_class`. A duplicate name fails at
registry construction, naming both refs; an unknown name fails at resolution,
naming the available ops and any close matches.

`load_op(step)` is what instantiates an op at run time: it imports the step's
module, checks that the class carries the decorator name the step claims,
validates `step.config` against the class's config model, and constructs the op.
Discovery never imports an op module. The CLI imports each op class once while
parsing its `--op` spec, to read the config model for validation. An
unimportable module, a missing class, a name mismatch, or an invalid config
raises `ValueError` naming the op and its module.

`--list-ops` renders the same registry as tables grouped by origin and scope,
importing the op classes only for that listing.

### Project discovery

`discover_project_ops` resolves `<project root>/<package>/preprocess/*.py`,
skips modules whose name starts with `_`, and parses each file with `ast` only.
No project module is imported during discovery, so a project op module that is
heavyweight or broken at import time cannot break the scan. Every top-level
class carrying a `@preprocess_op("<name>")` decorator becomes a `project` ref
whose module is `<package>.preprocess.<stem>`. The decorator is matched as a
bare name or an attribute (such as `ops.preprocess_op`), and its name must be a
single positional string literal; anything else, and any read, decode, or parse
error, fails with the offending file path.

`build_op_registry(project)` merges `BUILTIN_OPS` with the discovered refs, and
`project=None` yields a builtin-only registry. A project op reusing a builtin
name is a duplicate and fails at registry construction.

### Dataset and partition scopes

Ops run at one of two scopes, in a strict order: every dataset-scope op must
come before the first partition-scope op. The CLI rejects a dataset-scope op
after a partition-scope op while parsing `--op`, and the pipeline rejects the
same ordering again while loading a serialised job, so a job dict cannot smuggle
one in.

Dataset-scope ops run once over the whole scanned dataset, before any
partitioning: the comparison filters, the word and language filters,
`require-terminal-period`, `lowercase`, and `trim`. Partition-scope ops run once
per partition: `dropna`, `tokenise`, `embed`, and `byte-encoding`. The row index
and partition columns are added only after the dataset-scope ops, so those ops
see the complete dataset, and both columns get collision-safe names
(`__preprocess_idx`, `__preprocess_part`) so a source column called `idx` or
`part` survives.

The job carries no global filter parameters, and the license column is never
read. `--start-date` and `--end-date` remain as conveniences: they build
`filter-ge` and `filter-lt` ops on `--time-col` with `value_type=datetime` and
prepend them, in that order, ahead of the user's ops. The start bound is
inclusive and the end bound exclusive.

Row numbering is off by default. `--assign-id` writes the row number into `id`,
offset by the row count the destination already holds. One id space therefore
spans every run that feeds the destination.

Numbering changes how existing rows are handled. The anti-join against rows
already in the destination is skipped, because assigned ids no longer identify
the rows they came from. The run appends without de-duplicating them, so
re-applying the same source duplicates those rows. An `id` column the source
carried is overwritten and its values are dropped. Both cases log a warning.
Numbering runs per partition after every op, so filtering never leaves gaps.

Partitions come from `--partitions` or `--rows-per-part`, which the CLI refuses
to accept together. `--partitions` fixes the partition count and
`--rows-per-part` fixes the rows per partition, in both cases by ceiling division;
with neither set, each input file becomes one partition. The count is finally
clamped to `ceil(n_rows / rows_per_part)`, so no partition is created beyond the
last row.

Each partition is then processed in sequence:

1. Every partition-scope op, in order, through the op class the registry loaded.
2. `--assign-id`, when set.
3. A sink to `<uuid>.parquet` with zstd compression at the job's compression
   level.

Output file names are fresh UUIDs, not positional indexes, so repeated or
concurrent runs into one destination do not collide. Each part's row count is
read back from the written file and logged with the run total and the
destination total.

### Optional staging cache

`--cache/--no-cache` (default on) controls a temporary staging cache between the
two scopes. With it on, the frame left after the dataset-scope ops and the
partition column is written as a partitioned parquet directory at
`<FORECITE_CACHE_DIR or ./.temp>/preprocess/<uuid>/`, with statistics, zstd at
the job's compression level, and a row group size of `rows_per_part` clamped to
1,000,000. Each partition gets its own file under
`<partition-key>=<part>/`, and the partition key is not stored in that file.
The sink streams rows into the partition files, so the whole frame is never
sorted or materialised. Each partition pass then scans only its own file,
instead of re-evaluating the whole dataset plan once per partition.
`--no-cache` filters the lazy plan per partition and writes nothing.

The cache is per-run state, not a dataset cache: it is never reused across runs.
`--clear-temp` (default on) removes the run directory in a `finally` block, so
it is deleted after a failed run too, and the log line reports the path and the
bytes freed. With `--no-cache` there is nothing to clean up.

`--dry-run` slices 500 rows after the dataset-scope ops, skips the staging
cache, prints the first partition's collected frame, and stops. It still writes
`metadata.json`.

`metadata.json` records the job's `params` (the CLI parameters, stringified)
plus the runtime name, `local` or `modal`. When the job contains an embed step
it also records that step's `embedder` and `embedder_kwargs`.

### Builtin ops

`BUILTIN_OPS` holds the shipped ops. Config field names are used verbatim on the
CLI; there is no `col` alias.

| op | scope | config fields |
| --- | --- | --- |
| `filter-eq` | dataset | `cols` (exactly one), `val` |
| `filter-in` | dataset | `cols` (exactly one), `vals` |
| `filter-ge` | dataset | `cols` (exactly one), `val`, `value_type` |
| `filter-lt` | dataset | `cols` (exactly one), `val`, `value_type` |
| `filter-language` | dataset | `cols` (exactly one) |
| `filter-html-error` | dataset | `cols` (exactly one) |
| `filter-content` | dataset | `cols` (exactly one) |
| `mark-language` | dataset | `cols` (exactly one), `language_col` |
| `lowercase` | dataset | `cols` |
| `trim` | dataset | `cols`, `min_chars`, `max_sigma` |
| `require-terminal-period` | dataset | `cols` |
| `dropna` | partition | `cols` |
| `tokenise` | partition | `cols`, `tokeniser`, `suffix`, `tokeniser_kwargs` |
| `embed` | partition | `cols`, `embedder`, `embedder_kwargs`, `suffix` |
| `byte-encoding` | partition | `cols`, `suffix` |

On the CLI an op is `--op "<op>:<key>=<value>[,...]"`, one token per config
field, and `--kwargs '<op>:<body>'` carries list and object values. Inline lists
and objects are rejected in `--op`; a bare token is accepted only immediately
after a sequence-valued key, where it adds another element
(`--op "filter-in:cols=lang,vals=en,de"`). A `--kwargs` body is either one JSON
object or comma-separated `key=value` tokens with JSON values. Repeated keys are
rejected, and `--kwargs` must name an op that appears exactly once in the
pipeline.

See [apps.md#preprocess](apps.md#preprocess) for the flag surface.

Code: src/neurogen/data/preprocess/steps.py,
src/neurogen/data/preprocess/ops.py,
src/neurogen/data/preprocess/discovery.py,
src/neurogen/data/preprocess/pipeline.py,
src/neurogen/data/preprocess/cache.py,
src/neurogen/apps/preprocess_ops.py,
src/neurogen/apps/preprocess_listing.py

### Filter ops

The four `filter-*` comparison ops are dataset-scope row filters over exactly
one column; their config models reject zero or several columns at validation
time.
`filter-eq` keeps rows where `col == val`, `filter-in` keeps `col is_in vals`
with at least one value (a scalar `vals` is wrapped into a one-element list),
and `filter-ge` / `filter-lt` keep `col >= val` and `col < val`.

`filter-ge` and `filter-lt` take a `value_type` of `auto` (default), `string`,
`int`, `float`, `bool`, `date`, or `datetime`. `auto` compares against
`pl.lit(val)` in whatever dtype the column already has; a named type builds a
literal of that dtype, and `date` and `datetime` parse ISO strings with
`fromisoformat`. Filter expressions are built only from the declared operator
and literal; column text is never interpreted as an expression.

Every filter drops rows that are null in the filtered column, because a null
comparison does not satisfy the keep predicate.

### Word and language filters

Three pattern-driven ops replace the old single quality-marker list. Each drops
rows whose configured column contains any pattern as a substring:

- `filter-html-error` - scraped chrome, cookie banners, login walls, error pages
- `filter-content` - boilerplate content blocks: keyword lists, abstract
  placeholders, licence text
- `filter-language` - non-English markers from `LANGUAGE_PATTERNS`: foreign
  connectives, Chinese function words, accented characters

`mark-language` is the non-destructive sibling of `filter-language`: it keeps
every row and writes `"unknown"` into `language_col` (default `language`) where
the text matches a language marker. A missing language column is created as
`pl.String`; an existing one keeps its dtype, and unmatched rows keep their
value. There is no `mark`/`drop`/`off` policy switch left - the policy is which
op the pipeline contains.

`require-terminal-period` is a separate dataset-scope filter that keeps rows
where every configured column ends with `"."`.

The pattern lists live in the module and are not configurable from the CLI.

### Lowercase and trim

`lowercase` lowercases every configured column in place with `str.to_lowercase`.

`trim` is a dataset-scope length filter over one or more columns:

- `min_chars` (non-negative) is a hard minimum: rows with
  `len_chars < min_chars` drop.
- `max_sigma` drops rows above `mean + max_sigma * std`. Because `trim` is
  dataset-scope, the statistics are computed per column over the whole dataset,
  once per run. There is no lower statistical bound.

Both bounds apply together, and every configured column is checked, so a row
survives only when all of them pass. Lengths are computed with `str.len_chars`
into collision-safe temporary columns prefixed `__trim_len_`, all length
statistics are gathered with a single collect, and the temporary columns are
always dropped before the frame is returned. Rows null in a trimmed column drop,
because the length predicate is null for them.

### Tokenise, embed, and byte-encoding ops

These three derived-column ops write one output column per source column, named
`<col><suffix>`. The optional `suffix` config field overrides the op's default:
`_tokens` for `tokenise`, `_embedding` for `embed`, and `_bytes` for
`byte-encoding`. All three are partition-scope.

`tokenise` produces `pl.List(pl.UInt32)` columns, and nulls become empty lists.
UInt32 covers tokenizers whose vocabulary exceeds 65535 ids, such as
`gpt-oss-120b`, while still halving the footprint of an Int64 token column.
`tokeniser` is a scheme-prefixed reference, validated when the op config is
built, and `tokeniser_kwargs` is per op. Tokenisers are cached in the process by
`(reference, kwargs)`, so two tokenise ops that differ only in kwargs each get
their own instance. Constructor kwargs bypass the tokeniser disk cache, so they
always take effect; the Hugging Face hub cache still avoids a re-download.
Special tokens are added, with no truncation and no padding.

`embed` produces one fixed-width `Array` column per source column, using a dtype
built from the embedder's `output_shape`. `embedder` is a scheme-prefixed
reference and `embedder_kwargs` is per op; the instance comes from
`StepContext.get_embedder`, whose cache is keyed by `(reference, kwargs)` and is
shared across partitions and across ops that agree on both. Rows null in any
embedded column are dropped before encoding. `hf` embedders wrap their inputs in
the registry's BOS/EOS tokens first; other schemes do not wrap, because they
tokenise inside the embedder.

`byte-encoding` produces one `pl.Binary` column per source column. String
columns are cast straight to their raw UTF-8 bytes, because Polars' `str.encode`
only does hex or base64 and `cast(pl.Binary)` is the native path. Every other
scalar dtype is cast through `pl.String` to its canonical text bytes. Binary
input is passed through unchanged. Nulls are preserved, not filled. An existing
`<col>_bytes` target is replaced. Nested dtypes have no native string cast and
raise a Polars error.

Code: src/neurogen/data/preprocess/filters.py,
src/neurogen/data/preprocess/word_filters.py,
src/neurogen/data/preprocess/lowercase.py,
src/neurogen/data/preprocess/trim.py,
src/neurogen/data/preprocess/dropna.py,
src/neurogen/data/preprocess/tokenise.py,
src/neurogen/data/preprocess/embed.py,
src/neurogen/data/preprocess/byte_encoding.py

### Embedders

Embedders implement the `TextEmbedder` protocol: `output_shape` plus
`encode(texts) -> list[Any]`, registered under a string key with
`@register_embedder`. `output_shape` is the shape of one row's value,
excluding the batch dimension: `(H,)` for a plain vector, `(k, H)` for a
stack of vectors. `EmbedOp` builds a matching (possibly nested) fixed-size
polars `Array` dtype from it.

An embedder is selected with a reference of the form `<scheme>:<name>`. A bare
name defaults to the `hf` scheme, so existing keys keep working. The schemes
are:

- `hf:name` - a HuggingFace embedder resolved through `EMBEDDERS` (metadata)
  and `_EMBEDDERS` (class). BOS/EOS wrapping is taken from the metadata.
- `local:name` - a model registered in the local model registry; the
  constructed object must satisfy `TextEmbedder`.
- `tf:name` - accepted by the parser; the loader is not implemented yet.

`embedder_kwargs` on an embed op is per op, and reaches the constructor through
`StepContext.get_embedder`, so one instance serves every partition and every op
that names the same reference and kwargs.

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

Malformed references fail when the op config is validated, which the CLI does
while parsing `--op`, with a message naming the input, the expected
`<scheme>:<name>` format and the valid schemes. Registered local model names may
not contain `:`, `/`, `\\`, `"` or `'`.

The HF metadata registry `EMBEDDERS` carries two keys:

- `modernbert-base` - answerdotai/ModernBERT-base, 768-dim
- `modernbert-embed-base` - nomic-ai/modernbert-embed-base, 768-dim

`HuggingFaceEmbedder` is the class registered for `modernbert-base`: lazy
loading, mean pooling, configurable dtype (bfloat16 default), device, batch
size, optional torch.compile. Empty texts are replaced with the unk token before
encoding. The metadata registry also carries each key's BOS/EOS tokens so the
pipeline can wrap inputs consistently.

On the modal runtime, `runtime.get_embedder` may return the Modal GPU-backed
implementation instead; the pipeline code is identical either way.

Code: src/neurogen/data/preprocess/embed.py,
src/neurogen/data/preprocess/embed_dtype.py,
src/neurogen/data/preprocess/embed_registry.py,
src/neurogen/data/preprocess/embed_huggingface.py,
src/neurogen/data/preprocess/embed_modal.py,
src/neurogen/data/preprocess/model_ref.py,
src/neurogen/data/preprocess/models.py, config/config.example.toml

### Tokenisers

`TokeniseOp` resolves its reference through `neurogen.data.tokenisers`, using
the same `<scheme>:<name>` form as embedders. A bare name defaults to `hf`,
except a bare name that matches a builtin builder, which canonicalises to
`builtin:<name>`. The schemes are:

- `hf:name` - a Hugging Face id or filesystem path, loaded with
  `AutoTokenizer`.
- `local:name` - the tokeniser artefact of a model registered in the local
  model registry.
- `builtin:name` - a tokeniser assembled from code with no download, for
  example `builtin:single-byte`.

`TokeniseConfig` canonicalises the reference when the op config is built, so an
unknown `builtin:` name fails while the CLI parses `--op`, with no model
download.

Hub tokenisers are downloaded and saved under
`<FORECITE_CACHE_DIR or ./.temp>/tokenisers/<safe reference>` on first use and
reused afterwards; builtin and `local:` tokenisers are never written there.
Constructor kwargs bypass that disk cache so they always take effect, while the
Hugging Face hub cache still avoids a re-download. `load_tokenizer` is the one
entry point, shared with the training strategy.

The builtin `single_byte` layout is exact: ids `0..255` are UTF-8 bytes,
`256`/`257`/`258` are BOS/EOS/PAD, and `259` is `<mask>`, so `VOCAB_SIZE` is
`260`. `<mask>` is an input-corruption token, not padding: a masked position
remains real in the attention mask. CLS is not a tokenizer token in this design;
a model that needs CLS owns a learned vector parameter and appends or pools it
inside `forward`.

`single_byte` ships with `<mask>`, but an HF tokenizer may not. A project using
an HF tokenizer must ensure a mask token exists before model construction: add
one with `tokenizer.add_special_tokens({"mask_token": "<mask>"})`, resize the
model embeddings to the tokenizer vocabulary size, and save the modified
tokenizer if a later process reloads it. The dataset or strategy should validate
the configured `mask_token_id` against the tokenizer and fail with a clear error
when it is missing or mismatched; it must not silently add a token after the
model is built. A custom tokenizer artifact is only required when the added
token must survive a reload or when the base tokenizer cannot accept an added
special token; save it and reference it with `local:<name>` or `hf:<path>`.

Code: src/neurogen/data/preprocess/tokenise.py,
src/neurogen/data/tokenisers/cache.py, src/neurogen/data/tokenisers/ref.py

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
  columns, but the target comes from one or more `y` columns. A string names
  one target column; a list names several columns whose values are
  concatenated into one list-valued target with `pl.concat_list` before the
  cache is written. A per-row `formatter` supplied to the constructor formats
  the cached target. The default `cast_target` returns the raw values as a
  tensor: a scalar stays 0-d, and a list keeps its length and values. After
  collation a scalar target is `(B,)` and a list target is `(B, K)`.
  `ThresholdTargetFormater(thresholds=[...])` takes the inner boundaries
  between adjacent classes, so the class count is `len(thresholds) + 1`, and
  replaces every target value with a `torch.long` class index independently.
  Binary classification is one boundary, for example `thresholds=[0.5]`. The
  dataset also takes a `thresholds=` convenience that builds the formatter.
  Each example returns a `TokenBatch` for `ClassificationStrategy`.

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
  `TextScalarDataset` adds `y` (a column name or list of column names), takes
  the label transform from the constructor as a `formatter` or a
  `thresholds=` list, and does not take `offset`.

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

`TextSequenceDataset` exposes the per-item window build as a small internal
helper layer (`_build_window` returning a `TextWindow` with the raw row, content
window, clean offset target, padding masks, `n_bytes`, id, and a boolean
`content_slice` over real non-special positions). A masking subclass may replace
only `content_slice`; BOS, EOS, and padding are never masked, and the clean
target is read before the content transform.

### Span masking

`neurogen.data.datasets.masking` is a pure, single-view span-masking module,
independent of datasets, models, and Polars. `MaskingConfig` specifies
`n_loci` (number of contiguous masked spans), `width` (span width in tokens),
`mask_token_id`, `seed`, `min_unmasked`, and optional explicit
`pad_token_id`/`bos_token_id`/`eos_token_id`. Both `n_loci` and `width` accept
fixed integers or sampling specs: `uniform(low, high)` inclusive over an
integer range, or `gaussian(mean, sd, min, max)` rounded to an integer and
clamped to at least `1`. `n_loci` is sampled once per view call; `width` is
sampled once per locus. Seeds are derived deterministically with
`mask_seed(seed, epoch, index, view)` without worker global RNG.

`sample_loci`, `sample_view_loci`, `build_span_mask`, `apply_span_mask`, and
`mask_view` return one view's spans or masked tensor at a time. Configured
BOS/EOS/PAD ids are never eligible and do not count toward `min_unmasked`.
Callers can pass `allowed` and `disallowed` position masks to keep spans within
content or coordinate views externally; `disallowed` positions remain visible
and count toward `min_unmasked`. Spans are clipped/dropped deterministically so
every view keeps at least `min_unmasked` content positions unmasked. The module
has no `n_views` or cross-view mode: a multi-view dataset owns the list of view
configs and composes disjoint/asymmetric views by passing earlier masks as
`disallowed`. Masking is post-cache: mask config never enters the IPC cache
manifest, and `max_len`, target, and padding stay unchanged. A masking subclass
reuses the base cache by overriding `TextSequenceDataset._cache_manifest` to
fingerprint the base dataset class and exclude its post-cache mask fields. The
attention mask is not modified; masked positions are input corruption, not
padding.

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
src/neurogen/data/datasets/masking.py,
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

- **cast_target** - default for `TextScalarDataset`; returns raw target values
  as a tensor, with a scalar staying 0-d and a list keeping its shape.
- **ThresholdTargetFormater** - replaces each target value with a long class
  index, independently for every element of a scalar or tensor target.
- **GraphFormater** - tensor conversion, x truncation, graph_x pad/truncate to
  `top_k`, class-weight lookup.
- **CitationGraphFormater** - flattening and padding to `max_len` /
  `graph_max_len` with the pad token id, plus mask construction.

Formaters are module-level functions or frozen dataclasses, so they compose
cleanly with the Pydantic dataset configs.

Code: src/neurogen/data/formaters/base.py, src/neurogen/data/formaters/scalar.py,
src/neurogen/data/formaters/graph.py,
src/neurogen/data/formaters/citation_graph.py
