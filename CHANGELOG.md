# Changelog

Releases, newest first. Each entry summarises the user-visible changes. The
linked record is authoritative for the rationale, internals, tests, and full
migration detail. Pre-0.1 history is in
[`plans/legacy/legacy-changelog.md`](plans/legacy/legacy-changelog.md).

## 0.16.1

Preprocess cache writes are bounded by the partition size, and token columns
support large vocabularies.

- **Bounded cache writes**: `neurogen preprocess` writes one cache parquet file
  per partition with a streaming sink, so `--rows-per-part` bounds cache-write
  memory instead of a global partition sort running first.
- **Partition-local cache reads**: each partition pass scans only its own cache
  file, and the partition key is not stored in that file.
- **Large tokenizers**: `tokenise` writes `pl.List(pl.UInt32)` token columns, so
  ids above 65535 from tokenizers such as `gpt-oss-120b` no longer fail the run.
- **Cache log**: the cache log line reports the run directory, rows, stored
  columns, partition count, and total size.
- **Quieter logs**: the misspelled per-partition `Beggining part` debug line is
  removed.
- **Documentation**: `docs/data-pipeline.md` and `docs/apps.md` describe the
  partitioned cache directory, the streaming write, and UInt32 token columns.

### Known limits

- The cache uses Polars 1.38.1's unstable `PartitionBy` API and creates one
  cache file per partition.
- Token columns use `UInt32`: half the size of `Int64`, but twice the `UInt16`
  columns used before.

Record: [plans/releases/archive/0.16.1.md](plans/releases/archive/0.16.1.md)

## 0.16.0

Optional CUDA and mamba build inputs let image export compile native kernels.

- **CUDA build inputs**: `[image.cuda]` sets `version`, `home`, `architectures`,
  and `max_jobs`; the Dockerfile writes `CUDA_HOME`, `CUDACXX`, `PATH`, and
  `LD_LIBRARY_PATH` before torch, and optionally `TORCH_CUDA_ARCH_LIST` and
  `MAX_JOBS`.
- **Mamba packages**: `[image.mamba]` installs pinned native packages after
  torch, adds `build-essential` and `ninja-build` to the apt layer, and builds
  without isolation by default against the image torch and CUDA.
- **Validation**: mamba rejects a CPU or ROCm torch pin and a `torch` entry in
  an explicit or generated requirements source. A mamba-only table gets the
  default CUDA environment.
- **CLI**: `--cuda-version`, `--cuda-home`, `--cuda-arch`, `--cuda-max-jobs`,
  `--mamba-package`, and `--mamba-no-build-isolation/--mamba-build-isolation`
  override the nested tables.
- **Tags and manifest**: the image tag appends `cuda<version>` and `arch<slug>`.
  The manifest records nullable `cuda` and `mamba` objects with build env key
  names and package pins, never env values.
- **Documentation**: `README.md`, `docs/apps.md`, `docs/image-deployment.md`,
  and `config/config.example.toml` cover the tables, flags, install order,
  torch guards, tag suffix, manifest fields, and Docker smoke test.

### Known limits

- The exporter writes the context only. It does not install a toolkit, build the
  image, import the mamba packages, or run a kernel; those checks stay in a
  Docker smoke test and a GPU runtime. `[image.cuda].version` labels the tag and
  manifest but does not select the toolkit.
- A CUDA devel base image must provide `nvcc`, headers, and runtime libraries.
  Omitted architectures leave the list to torch, and a kernel built for one
  compute capability still fails to load on another.
- The loader path assumes x86_64 or aarch64. A three-component CUDA version needs
  another spelling or an exact `--tag`.
- Mamba validation sees only an explicit torch pin and each requirements entry,
  not the resolved graph, so a transitive or differently named torch source is
  not detected. Base image digests, package hashes, and the GPU driver stay
  operator inputs.
- The manifest schema stays `1` while gaining nullable `cuda` and `mamba`
  objects, so a strict consumer must accept the new keys. `LD_LIBRARY_PATH` stays
  expanded at runtime, so an unset base variable can leave a trailing empty path
  element.

Record: [plans/releases/archive/0.16.0.md](plans/releases/archive/0.16.0.md)

## 0.15.0

Text-sequence masking, a mask token in the builtin tokenizer, shared RoPE
attention, and class weights in the cross-entropy losses.

- **Mask token**: the builtin `single_byte` tokenizer reserves id `259` for
  `<mask>`, so `VOCAB_SIZE` is `260`.
- **Span masking**: `neurogen.data.datasets.masking` samples deterministic,
  single-view spans with fixed, uniform, or Gaussian `n_loci` and `width`,
  protects explicit BOS/EOS/PAD ids and `min_unmasked`, and accepts
  `allowed`/`disallowed` position masks for composing views.
- **Dataset window helpers**: `TextSequenceDataset` exposes a `TextWindow` build
  and a `_cache_manifest` seam, so a masked subclass replaces only content
  positions and reuses the base IPC cache.
- **Shared attention**: `neurogen.models.attention` provides `RoPE` and
  `RoPEAttention`; `rhae_gen_base` and `transformer_class` use it, and
  `transformer_class` gains RoPE plus `ModelConfig.max_len`.
- **Class weights**: `CrossEntropyLoss(weights=...)` passes the table to the
  kernel, so `SequenceCrossEntropyLoss` weights token classes too. The mean
  reduction is a weighted mean over the weight mass.
- **Documentation**: `docs/data-pipeline.md` and `docs/training.md` cover the
  mask token, span masking, cache reuse, special-token byte accounting, and
  class weights; `docs/apps.md` lists the tokenizer alias and its id layout.

### Breaking changes

- `single_byte` reserves `<mask>` at id `259` and `VOCAB_SIZE` is `260`; resize
  a `259`-vocabulary checkpoint or keep it on the old tokenizer.
- `transformer_class` adds RoPE and renames its attention parameters, so
  existing checkpoints do not load.
- A dataset subclass can no longer mask a configured special token id.

### Known limits

- No JEPA dataset, loss, strategy, or model ships; JEPA stays project work.
- The masking module is single-view, replaces spans with one mask id, and has no
  random-token replacement.
- HF tokenizers need an explicit mask token before the model is built.
- `RoPEAttention` has no causal option and no direct test; `rhae_gen_base`
  builds its causal mask in the block.

Record: [plans/releases/archive/0.15.0.md](plans/releases/archive/0.15.0.md)

## 0.14.0

Preprocess is now built from ordered, scoped ops, and classification gains a
multiclass tracker.

- **Preprocess ops**: one `preprocess_op` protocol and one registry replace the
  per-kind step classes. Project ops are discovered by parsing
  `<package>/preprocess/*.py`, and `neurogen init` scaffolds a working
  `my_lowercase.py` example.
- **Op CLI**: `--op` takes `<op>:<key>=<value>`, `--kwargs` carries structured
  op config, and `--list-ops` prints the registry. The clean and filter flags are
  replaced by op config, and every command uses the new help styling.
- **Scoped pipeline and cache**: builtin ops run at dataset or partition scope.
  `lowercase`, `trim`, filter ops, and language ops replace `clean`;
  `--cache/--no-cache` and `--clear-temp` control the staged run cache.
- **Multiclass tracking**: `MulticlassClassificationTracker` handles `n_classes`
  logits with top-k accuracy, per-class metrics, ROC and PR curves, log loss, and
  a confusion matrix. It replaces `ClassificationTracker`.
- **Target trimming**: `TextSequenceDatasetConfig.n_targets` keeps only the
  final target positions, after regular truncation and before padding.
- **Tune**: a failed child `train` launch is logged and the sweep continues; the
  command exits 1 after every launch has been attempted.
- **Documentation**: `docs/apps.md`, `docs/data-pipeline.md`, and
  `docs/training.md` cover the op registry, scopes, staged cache, and multiclass
  tracker; the README, index, and design notes are updated.

### Breaking changes

- `CleanStep`, the `clean` op, and `clean.py` are removed. Use `lowercase`,
  `trim`, the filter ops, then `dropna`/`tokenise`/`embed`.
- The per-kind step classes and `PipelineStep` are removed in favour of
  `OpStep`. Legacy `drop_na`, `tokenise`, `embed`, and `byte_encoding` job dicts
  still load, but a pre-protocol `clean` dict raises.
- The `--op` grammar changed: every field is `key=value`, `cols=` is the only
  column key, a bare token is valid only after a sequence-valued field, and
  repeated keys, inline lists, and inline objects are rejected.
- `--lowercase`, `--trim-min-chars`, `--trim-max-sigma`,
  `--require-terminal-period`, `--lang-policy`, `--no-drop-quality`, `--field-id`,
  `--lang`, `--type`, `--filt-license`, `--replace-non-permissive-col`,
  `--tokeniser-kwargs`, and `--embedder-kwargs` are removed with no compatibility
  shim.
- The global preprocess filter fields are removed. Date windows now compile to
  `filter-ge` and `filter-lt` on `--time-col`, which defaults to
  `publication_date`.
- A dataset-scope op after a partition-scope op is a parse error in both the CLI
  and the pipeline.
- `ClassificationTracker` is removed. Use `MulticlassClassificationTracker` for
  single-label K-way logits, or `BinaryClassificationTracker` for single-logit
  binary and multilabel input.

### Known limits

- Project ops are discovered only from top-level `<package>/preprocess/*.py`
  files. There is no recursive scan, nested package, runtime registration, or
  `_`-prefixed module, and the decorator name must be a string literal.
- Static discovery does not find ops defined in imported helper modules, and it
  recognises the decorator by its `preprocess_op` name rather than by resolving
  the import.
- Discovery runs per CLI invocation, and `--list-ops` imports every listed op,
  so one broken op fails the listing instead of producing a partial table.
- The staged cache is temporary run state with no reuse, resume, eviction, or
  disk bound. Row groups are capped at 1,000,000 rows.
- `--kwargs` must target an op that appears exactly once and cannot target the
  date-generated filter steps. Two occurrences of one op cannot be configured
  differently, and values are JSON only.
- Inline `--op` values cannot carry lists or objects. That is stricter than the
  op config model.
- `MulticlassClassificationTracker` is single-label only. It rejects binary
  single-logit and multilabel input, stores no probability tensor, and caps
  plotted curves and confusion heatmaps by class count.
- Builtin op scope is fixed: filters and text ops are dataset scope, while
  `dropna`, `tokenise`, `embed`, and `byte-encoding` are partition scope.
- `tune` still launches children sequentially and does not retry a failed
  launch. It only continues the sweep and reports the failure count.

Record: [plans/releases/archive/0.14.0.md](plans/releases/archive/0.14.0.md)

## 0.13.2

Single-byte tokeniser rename and correct UTF-8 decoding.

- **Rename**: the builtin is now `single_byte` with `single-byte` as the
  hyphenated alias, replacing `single_byte_level`.
  `build_single_byte_level_tokenizer` is now `build_single_byte_tokenizer`, and
  `SingleByteTokenizer` is exported. Existing configs that use the old name
  must update.
- **Decoding**: the previous tokeniser only decoded single-byte characters
  correctly. The new decoder translates every token back to its byte value,
  joins the whole byte sequence, and decodes it as UTF-8, so multi-byte
  characters round-trip faithfully. Isolated partial sequences and invalid
  bytes decode to nothing. Token ids `0..255` remain raw byte values, with
  `256`/`257`/`258` as BOS/EOS/PAD. Saved tokenisers still load through
  `AutoTokenizer.from_pretrained`.
- **Tests and docs**: builtin experiment configs, guidance, and tests use the
  new name, with coverage for the rename, decoder edge cases, and UTF-8 byte
  roundtrips.

Record: [plans/releases/archive/0.13.2.md](plans/releases/archive/0.13.2.md)

## 0.13.1

A module-level test suite with full loss coverage.

- **Test architecture**: tests are grouped into module and context suites under
  `tests/`, with table-driven scenario coverage. The suite drops from 115 files
  to 40 without losing behaviour, and runs in about one minute.
- **Loss coverage**: a new behavioural suite covers every shipped loss,
  including reductions, `ignore_index`, empty batches, NaN and inf handling,
  gradients, and the Wasserstein target smoother.
- **Coverage restoration**: the general UTF-8 byte table path and byte-level
  alias detection are tested again.
- **Documentation**: `docs/design/tests.md` defines the tiers, black-box rules,
  table policy, layout, and coverage-preservation rule.

### Known limits

- Shared test builders and MLflow fakes are still duplicated across suites.
  Centralising them under `tests/support/` is the next step.
- The Modal suite skips unless the optional `modal` dependency is installed.
- Sampler, formater, optimizer, model, and several tracker suites remain
  deferred.

Record: [plans/releases/archive/0.13.1.md](plans/releases/archive/0.13.1.md)

## 0.13.0

Portable Docker build contexts and lazy dataset source resolution.

- **Image export**: `neurogen image export` writes a tagged build context and
  manifest, snapshots the project to `/workspace` instead of a project wheel,
  and never builds or pushes an image.
- **Image inputs**: The snapshot applies default and user excludes, requires a
  flat package layout, and scopes generated-artifact excludes to an in-project
  `--output`. `pyproject.toml` supplies requirements; `[image].requirements` or
  `--requirements` replaces them.
- **Image build**: Pip layers use BuildKit cache mounts. The Dockerfile has no
  `ENTRYPOINT`; its default `CMD` blocks. Docs cover base-image digest pinning.
- **Lazy sources**: Only the selected source section is validated. Bare names
  follow `[source].default`; explicit `local:`, `modal:`, `modal://`, and
  `s3://` forms select a backend. S3 stages named train/val splits and falls
  back to parquet files at the staged root, not nested directories; S3 dataset
  upload is not implemented.
- **Transport and logs**: Modal remaps S3 staging onto the staged volume.
  `s3://` settings and configs bootstrap from `[source.s3]` with AWS
  environment overrides. S3 staging and train startup now log their phases.
- **Documentation**: Adds the image deployment page and updates the CLI,
  data-pipeline, Modal, and index references.

### Breaking changes

- `SourceBackend`, `Purpose`, the purpose flags, the source registry, and
  `Runtime.get_source` are removed. Use `SourceResolver` or
  `resolve_dataset_source`, and use `resolve_output()` for ETL destinations.
- Source sections are typed and reject unknown keys. Handler identity is
  `source_identity()`, and `DataSource` is now an alias for `SourceHandler`.
- The `neurogen source` discovery command that existed briefly during this
  window is not in the release.

### Known limits

- Registry login, image push, and instance creation remain manual steps. OCI
  and Docker archive output are not available.
- The image contains experiments but no datasets or checkpoints, and fetching
  an experiment from object storage is deferred.
- An image export requires a project; framework-only images are not available.
- The context needs an external Docker-compatible builder. Import verification
  remains a separate Docker smoke test.
- The generated tag does not encode the project version or base image. Use an
  exact `--tag` when those variants need distinct tags.
- BuildKit is required for the pip cache mounts. It is the default since Docker
  23; older Docker needs `DOCKER_BUILDKIT=1`.
- The builder does not inspect the base image Python, CUDA, or ROCm versions.
  Torch and base-image compatibility remain operator responsibilities.

Record:
[plans/releases/archive/0.13.0.md](plans/releases/archive/0.13.0.md)

## 0.12.1

Dataset IPC caches now survive experiment-file changes when the cached frame is
unchanged.

- **Shared cache fingerprint**: the requesting experiment is recorded as
  manifest metadata but is no longer part of cache validity. The dataset class,
  its cache-shaping settings, the source identity, and local/S3 stamps still
  decide whether a cached frame is reused.
- **Existing caches**: manifests written before 0.12.1 are compatible. A cache
  created by one experiment is reused by another when the remaining
  fingerprint matches.
- **Documentation**: `docs/data-pipeline.md` describes the fingerprint and the
  experiment metadata field.

### Known limits

- A reused cache reports the experiment that created it. `cache list --experiment`
  and `cache remove --experiment` select by that creator, not every experiment
  that has reused the cache.

Record:
[plans/releases/archive/0.12.1.md](plans/releases/archive/0.12.1.md)

## 0.12.0

S3-compatible artifact transport and staged S3 dataset sources.

- **Artifact processors**: `ArtifactProcessor` covers checkpoints and named
  small artifacts. `S3ArtifactProcessor`, `MLflowArtifactProcessor`,
  `MlflowLocalArtifactProcessor`, `LocalArtifactProcessor`, and
  `CompositeArtifactProcessor` implement it; a composite writes to every
  accepting child and reads in order. Training logs the experiment name once,
  so composite stacks avoid a parameter collision.
- **Artifact URI**: `[env].artifact_uri` replaces `[env].artifact_loc` and
  accepts `mlflow://` or `s3://<bucket>[/<prefix>]`. A bare `http(s)://` URI is
  rejected with `--tracking-uri` guidance.
- **Explicit composition**: experiments build their processor stack in
  `build()`. S3 writes `s3://<prefix>/<experiment-id>/<run-id>/<name>`, and
  reads try S3 before the MLflow mirror.
- **MLflow byte limit**: `MLflowArtifactProcessor` accepts small artifacts and
  refuses checkpoints above `max_object_bytes`, 100 MiB by default; builtins
  use 512 MiB. Metrics, plots, and exports stay in the tracker and MLflow.
- **S3 datasets and cache**: a dataset `loc` accepts
  `s3://<bucket>[/<prefix>]`. Staging records size and ETag, skips unchanged
  objects, and keys the IPC cache by that identity; `[source.s3]` supplies
  transport identity. `cache list` reports remote identity and `cache remove`
  never deletes remote objects.
- **Machine settings document**: `--settings` accepts a local path,
  `file://`, `http(s)://`, `s3://`, or `mlflow://<run_id>/<artifact_path>` and
  replaces the project `config.toml`; `--tracking-uri` resolves first.
- **Documentation**: README and docs cover processors, `artifact_uri`,
  settings, S3 staging, and remote cache.

### Breaking changes

- `CheckpointProcessor` and `ExperimentFileStore` were retired in favour of
  `ArtifactProcessor`; custom processors need the new methods and names.
- Checkpoint classes were renamed: `LocalCheckpointProcessor` is now
  `LocalArtifactProcessor`, `MlflowCheckpointProcessor` is now
  `MLflowArtifactProcessor`, `MlflowLocalCheckpointProcessor` is now
  `MlflowLocalArtifactProcessor`, and `S3CheckpointProcessor` is now
  `S3ArtifactProcessor`.
- `[env].artifact_loc` is retired; use `[env].artifact_uri` with `mlflow://` or
  `s3://<bucket>[/<prefix>]`.
- The `--artifact-loc` flag was renamed to `--artifact-uri`.
- Dataset `loc` values may be S3 URLs. Local `base_dir` remains local-only, and
  bare names still resolve locally.
- Eval no longer silently defaults to MLflow. It uses `--artifact-uri`, then the
  artifact URI recorded in the run's config artifact, then fails.
- The MLflow processor refuses checkpoint-sized objects above its byte limit,
  so an experiment that wants MLflow checkpoints must raise
  `max_object_bytes`.

### Known limits

- The whole selected dataset must fit on local disk. Training does not stream
  rows from S3.
- Segment-level caching, index translation, and bounded streaming are deferred
  to 0.15.0.
- S3 dataset staging assumes `*.parquet` objects. Other file formats are out of
  scope.
- Remote write paths for `preprocess` and `engineer` are not part of this
  release.
- S3 checkpoint layout depends on an MLflow experiment id, so a run without an
  MLflow experiment cannot use `S3ArtifactProcessor`.
- The artifact processor stack is explicit in experiment code. There is no
  config-only way to switch backends.
- S3 artifact transport shares `[source.s3]` with dataset staging. A separate
  artifact endpoint for a different R2 account is deferred.
- Dataset staging and artifact transport also share the process-wide AWS
  credential chain. A read-only dataset key and a read/write checkpoint key
  cannot be used in one process. Per-role credentials and endpoints are planned
  in
  [separate-transport-identities.md](plans/features/separate-transport-identities.md).
- Checkpoint retention uses a per-run local cache. It does not delete S3
  objects.
- The generic image, runtime Dockerfile, and Vast deployment are not part of
  this release.

Record: [plans/releases/archive/0.12.0.md](plans/releases/archive/0.12.0.md)

## 0.11.2

Readable epoch throughput metric.

- **Metric rename**: the per-epoch timing metric is now
  `train_examples_per_second` instead of `train_s_per_example`. Its value is
  training sampler examples divided by the timed batch-loop seconds.
- **Zero-duration guard**: no throughput metric is logged when the timed
  interval is zero or the loader has no examples.

### Behavior changes

- Runs before 0.11.2 log `train_s_per_example`; runs from 0.11.2 log
  `train_examples_per_second`. The old values remain in MLflow but are not
  comparable with the new key.
- The timer window, sampler-length example count, epoch step, and asynchronous
  logging behaviour are unchanged.
- There are no configuration or API breaking changes.

Record:
[plans/releases/archive/0.11.2.md](plans/releases/archive/0.11.2.md)

## 0.11.1

Auto batch probe hardening.

- **Expected memory failures**: CUDA OOM, `MemoryError`, and allocation
  failures such as `CUBLAS_STATUS_ALLOC_FAILED` are logged quietly and the
  resolver tries the next smaller divisor.
- **Unexpected probe failures**: other exceptions log their tracebacks, are
  summarised once, and no longer abort batch resolution before a smaller
  candidate is tried.
- **Probe state and memory**: RNG is snapshotted before dataset indexing or
  collation, device memory is cleared before every attempt and after selection,
  and restore failures abort the search instead of leaving dirty state.
- **Headroom and failure reporting**: the first fitting candidate sets the
  upper bound and the next smaller divisor is selected for headroom. If the
  smallest candidate fails, its original exception is re-raised with earlier
  unexpected failures attached as notes.
- **Validation cleanup**: duplicate candidate validation and the unreachable
  post-loop assertion were removed.

### Behavior changes

- Auto mode may select one divisor below the first fitting candidate, reducing
  the resolved batch size and increasing the derived accumulation steps while
  keeping the effective batch exact.
- There are no configuration or API breaking changes.

### Known limits

- The probe still uses only the first `n` examples and clamps a candidate to
  `len(dataset)`.
- Headroom is exactly one divisor step, which can leave usable memory unused.
  The step-down candidate is not re-probed.
- The probe runs eagerly; a compiled run can allocate differently. Compiled
  probing is deferred.

Record:
[plans/releases/archive/0.11.1.md](plans/releases/archive/0.11.1.md)

## 0.11.0

Runtime batch sizing and epoch timing.

- **Auto batch size**: `BATCH_SIZE`, `BATCH_SIZE_TRAIN`, and `BATCH_SIZE_VAL`
  accept `"auto"`. The run probes the largest divisor of
  `ACCUMULATION_EXAMPLES` at or above 16, restoring model and optimizer state
  after each attempt, and resolves train and validation separately.
- **Accumulation target**: `StrategyConfig.accumulation_examples` replaces
  `accumulation_steps`. The strategy derives the step count after the batch
  size is resolved, and an explicit non-divisible batch size logs a warning.
- **Resolved batch tags**: the declared `auto` stays in the params, while
  `resolved.batch_size_train` and `resolved.batch_size_val` record the sizes
  the loaders actually use.
- **Epoch timing**: `train_s_per_example` records batch-loop seconds per
  training sampler example at each epoch step. Device work is synchronised
  before the clock is read.
- **Deploy preflight**: an explicit `--wheel` is validated before the Modal
  token check, so a project wheel passed by mistake fails without auth.
- **Modal dispatch**: project train jobs read the experiment name from the
  carried source, and Modal class handles are normalised before spawning.
- **Documentation and plans**: the training and experiment pages cover auto
  sizing, accumulation examples, and timing. A custom DataLoader plan is added,
  and the planned image and data records move to 0.12.0 through 0.14.0.

### Breaking changes

- `StrategyConfig(accumulation_steps=...)` is removed. Use
  `accumulation_examples` instead.
- Project config constants `ACC_STEPS` and `ACCUMULATION_STEPS` are removed.
  Rename them to `ACCUMULATION_EXAMPLES`.
- Auto batch size with the default `ACCUMULATION_EXAMPLES = 1` fails because
  the target must be at least 16 and have a divisor at or above 16.

### Known limits

- The probe uses only the first `n` examples, so a later batch with a different
  shape can still exceed memory.
- Auto selects only divisors of `ACCUMULATION_EXAMPLES`. A target with no
  divisor at or above 16 fails before training.
- Auto does not tune throughput or reserve headroom. It keeps the largest
  candidate that completes one probe step.
- OOM recovery depends on the backend exception or an `out of memory` message.
  A CPU host `MemoryError` may not leave the process healthy.
- `train_s_per_example` is not total epoch time. It excludes loader startup,
  metric draining, reporting, checkpointing, and eval.
- The timing denominator is the sampler length, not a per-batch sum.
- The generic Docker or OCI image artifact moves to 0.12.0.
- Auto resolution still lives in each experiment `build` function. Moving it
  into a custom DataLoader is a later feature plan.

Record:
[plans/releases/archive/0.11.0.md](plans/releases/archive/0.11.0.md)

## 0.10.0

Project deployments on Modal images.

- **Auto project deployment**: `neurogen deploy` resolves the project from
  `neurogen.toml` or a `[tool.neurogen]` table and deploys neurogen plus the
  project as one image and one Modal app. Deploy outside a project fails, and
  there is no `--with-project` flag.
- **Project wheel**: deploy builds the project wheel or accepts
  `--project-wheel PATH`. Both land at the canonical `<project>/dist/` path,
  and deploy removes only the current project distribution's previous wheels.
  The `build` frontend is a core dependency, so deploy does not need a separate
  install step. `--wheel` remains the framework wheel only; a project wheel
  passed there fails with a message pointing at `--project-wheel`.
- **Project manifest**: `pyproject.toml` is authoritative. A missing manifest,
  build backend, static version, or dynamic dependencies fails before the
  Modal CLI runs. Base `[project].dependencies` are installed when present;
  extras and dependency groups are not.
- **Local dependencies**: PEP 508 `file:` references and
  `[tool.uv.sources]` path entries are built recursively into wheels with
  cycle detection and duplicate-name checks. Editable and git dependencies are
  rejected by name. `neurogen` and `torch` are excluded from the external layer.
- **Image layering**: base, pinned torch, external project dependencies, the
  neurogen wheel, local dependency wheels, then the project wheel. The last two
  install with `--no-deps`. Every input is copied with
  `add_local_file(copy=True)`; no project source tree, `config.toml`, or
  `add_local_dir` copy enters the image.
- **Image config**: `[runtime.modal]` gains `app_name`, `torch_version`, and
  `torch_index_url`. A local-tagged torch version such as `+cu124` without an
  index URL fails with instructions. The resolved Python, torch, CUDA, GPU, and
  app name are logged at deploy time.
- **App identity**: the app name resolves from `[runtime.modal].app_name`, then
  the project distribution name, then `neurogen`. All five dispatch sites use
  the same resolver, and deploy bakes the resolved name into the shim.
- **Deployment identity**: train and eval payloads carry the project name,
  version, and wheel digest. Train refuses a name, version, or digest mismatch
  before the pipeline starts. Eval warns, continues, and tags the actual
  identity plus the expected identity when they differ.
- **Project experiment loading**: the carried experiment artifact executes under
  its real project module name with `__package__` set, so relative imports
  resolve against the installed project package. The bytes still come from the
  artifact.
- **Scaffolding**: `neurogen init` writes `[runtime.modal]` defaults including
  `app_name = "<package>"` and adds `dist/` to its gitignore block.
- **Documentation**: the README, apps, modal-runtime, and custom-code pages
  describe project deployments, the wheel contract, identity checks, and limits.

### Breaking changes

- `neurogen deploy` now requires a project and always deploys it. There is no
  standalone builtin deploy.
- The default Modal app name is the project name, not `forecite-data`.
- The builtin-only dispatch guard is removed. A project job is checked against
  the deployed project identity instead.
- The Modal image carries project code and dependencies. Redeploy after either
  the framework or the project changes.
- The project `pyproject.toml` must declare a static version, static
  dependencies, and a build backend.
- `dist/` becomes a project build-output directory.

### Known limits

- `uv.lock` is not read. Reproducibility depends on the project's declared
  dependency constraints.
- Optional extras and dependency groups are not installed.
- Editable and git project dependencies are unsupported.
- Native project dependencies need a compatible Linux wheel or a working build
  toolchain.
- A project wheel includes only packaged files. Data files and instance configs
  are not included unless the project packaging declares them.
- Eval identity mismatches warn rather than fail, so a stale project can still
  produce an eval run against code that differs from training.
- `neurogen.toml` and `config.toml` remain separate.
- The image builder does not yet produce a generic Docker or OCI artifact. That
  is 0.11.0.

Record:
[plans/releases/archive/0.10.0.md](plans/releases/archive/0.10.0.md)

## 0.9.0

Absolute epoch scheduling.

- **Final epoch**: `Experiment.epochs` is the absolute final epoch, inclusive.
  `Engine.fit` runs `range(start_epoch, experiment.epochs + 1)`, so a resume
  keeps the original target instead of treating `epochs` as epochs remaining.
- **Absolute progress**: the epoch bar is seeded at `start_epoch - 1` and totals
  `experiment.epochs`, so a resumed run reports absolute progress. Checkpoint
  and eval intervals still test the absolute epoch.

Config override expansion and normalisation.

- **One config flag**: `train`, `eval`, and `tune` take `--config`, which
  accepts a local path, `file://`, `http(s)://`, `s3://`,
  `mlflow://<run_id>/<artifact_path>`, or `-` for standard input. `--config-file`
  is removed with no alias.
- **Remote sources**: HTTP GETs follow at most three redirects, drop the auth
  header on an origin change, verify TLS, cap the response at 1 MiB, and retry
  once on a connection error. `s3://` uses the standard object-store client and
  environment; `mlflow://` uses an explicit run id and artifact path.
- **Credentials**: HTTP sources use `NEUROGEN_CONFIG_AUTH_HEADER` and
  `NEUROGEN_CONFIG_AUTH_VALUE` together. S3 and MLflow use their existing
  credential chains. Header values and URL query strings are never logged.
- **Provenance**: `TrainJob` and `EvalJob` carry `config_source` and
  `config_sha256`, and runs are tagged with `config.source`, `config.sha256`,
  and `type=train`, `type=eval`, or `type=tune`. A sweep parent and its
  sub-parents carry the base config provenance; each child carries its rendered
  temporary config.
- **Fetch venue**: the process that builds the job fetches the config. Modal
  clients fetch before `spawn`, so config credentials stay out of the image and
  payload; a generic-image container fetches inside the container.
- **Documentation**: the apps, experiments, and training pages and the README
  describe the source forms, credential variables, redaction, provenance tags,
  and the client-versus-container fetch rule.

### Breaking changes

- `Experiment.epochs` is the absolute final epoch, inclusive. A caller that
  previously set `epochs` to the number of epochs remaining after a resume must
  set it to the final target instead; the old form now stops early.
- The epoch progress bar starts at `start_epoch - 1` and totals the configured
  final epoch rather than the number of epochs this invocation runs.
- `--config-file` is removed. Use `--config` for local paths, URIs, and stdin.
  There is no deprecated alias.

### Known limits

- Config bytes are not pinned. The run records `config.sha256`, but no pre-run
  digest check or signature verification runs.
- Layered or repeatable config sources are out of scope.
- `mlflow://` requires an explicit run id and artifact path; aliases and
  `:latest` resolution are not supported.
- R2 settings come from the standard object-store environment. The
  `[source.s3]` config table is deferred to 0.12.0.

Record: [plans/releases/archive/0.9.0.md](plans/releases/archive/0.9.0.md)

## 0.8.0

Multi-class classification, canonical init examples, and config-owned experiment
names.

- **Multi-class targets**: `ThresholdTargetFormater` takes `thresholds` instead
  of `theta`, and `TextScalarDataset` turns a continuous score into a class
  index.
- **Classification-only loss**: `CrossEntropyLoss` takes `(B, n_classes)` logits
  only. Text token logits shaped `(B, T, n_classes)` use the new
  `SequenceCrossEntropyLoss`, which the builtin text experiments select.
- **Tracker-owned probabilities**: `ClassificationStrategy` stores
  `{prefix}_logits` and lets the tracker derive probabilities and predictions.
  The task-mode field and the `{prefix}_probs` store are gone.
- **Canonical init examples**: `neurogen init --examples` writes
  `builtin_example` and `local_example` by copying the package's classification
  example tree instead of inline string templates, and the scaffold no longer
  creates `tokenisers/`.
- **Config-owned experiment name**: an experiment can import `experiment_name`
  from its config, so `--config-file` can redirect the MLflow namespace without
  editing the experiment module.
- **Documentation**: the experiments, apps, and index pages and the READMEs
  use the `builtin_example` and `local_example` stems, and the experiments and
  apps pages and the READMEs describe the copied `My*` modules. The training
  page covers `SequenceCrossEntropyLoss` and logits-owned tracker
  probabilities, and the data-pipeline page covers `thresholds` producing class
  indices. The 0.1.0 through 0.7.0 changelog entries are now user-facing
  summaries, with the full rationale in the linked release records.

### Breaking changes

- `ThresholdTargetFormater(theta=...)` is replaced by
  `ThresholdTargetFormater(thresholds=[...])`. A binary target is
  `thresholds=[theta]`.
- Thresholded targets change from a float `(1,)` tensor to a `long` `(1,)` class
  index.
- `ClassificationStrategy` no longer applies sigmoid or writes `{prefix}_probs`.
  Custom trackers derive probabilities from `{prefix}_logits`.
- `ClassificationStrategy` drops the task-mode option. The tracker's `n_out`
  owns the binary/multiclass distinction.
- A model, loss, and tracker with mismatched arity now raise at the experiment
  or tracker boundary.
- `CrossEntropyLoss` rejects `(B, T, n_classes)` token logits. Use
  `SequenceCrossEntropyLoss` for text sequences.
- `neurogen.training.tracking.calc_metrics` is removed, with its module. Use the
  tracker's `calc_metrics` method.
- The generated experiment stems are now `builtin_example` and `local_example`.
  `classification_example` and `custom_import_example` are no longer written.

### Known limits

- Boundaries are per dataset instance. Train and validation must use the same
  `thresholds` or their class indices describe different label spaces.
- The boundaries impose an order on the classes, but cross entropy treats the
  indices as unordered. Ordered targets use the regression path.
- Binary classification stays single-logit. A two-logit categorical head uses a
  `ClassificationTracker` with `n_out=2`.
- Multi-label targets are not handled by the threshold formatter.
- The generated example stays binary. The multi-class path is covered by tests.

Record: [plans/releases/archive/0.8.0.md](plans/releases/archive/0.8.0.md)

## 0.7.0

Text metrics from an owned CE, UTF-8-aligned truncation, and a durable
checkpoint order.

- **Independent perplexity**: `{prefix}_perplexity` comes from a strategy-owned
  mean cross entropy over the target mask, not from the optimisation loss.
- **Bits-per-byte metric**: text runs log `{prefix}_bits_per_byte`, a
  sum-reduced cross entropy divided by the target's UTF-8 byte count. The
  dataset carries `n_bytes`, and special ids are excluded.
- **UTF-8-aligned truncation**: `TextSequenceDatasetConfig.byte_align` accepts
  `off`, `left`, `right`, and `both`, and moves truncation edges to character
  boundaries.
- **Checkpoint before eval**: an interval checkpoint is written before the eval
  pass, so a run that stops on that epoch keeps its checkpoint.
- **Separate train and val phases**: each phase logs its own
  `mlflow.log_metrics` call, with a tracker clear between them. Early stopping
  and the `top.*` tags still see the merged metrics.
- **Documentation**: the README, reference pages, and changelog were reorganised
  around the first run and per-topic lookup. New pages cover the Modal runtime
  and early stopping, and the apps and early-stopping pages gained
  troubleshooting tables.

### Breaking changes

- A `TextSequenceDatasetConfig` with `byte_align` other than `off` and more than
  one `x` column raises. The `off` path is unchanged.
- Train and val metrics arrive in two `log_metrics` calls per epoch, at the same
  step.

### Known limits

- `byte_align` applies only to byte-encoded (`pl.Binary`) columns.
- `right` alignment can move the window start below the drawn offset, down to
  `min_len`.
- The bits-per-byte byte table decodes the whole vocabulary at dataset
  construction.
- A dataset without `tokenizer_name` has no byte table, so the strategy skips
  bits-per-byte.
- Perplexity costs one extra CE pass per batch and covers the target mask
  including BOS/EOS. Bits-per-byte excludes specials.

Record: [plans/releases/archive/0.7.0.md](plans/releases/archive/0.7.0.md)

## 0.6.0

Project-owned sweep specs and an early-stop rewrite.

- **Sweep specs in the project**: `neurogen tune` reads its grid from
  `<package>/config/tune.py`. A sweep needs a project, and `SWEEPS` is keyed by
  experiment name.
- **Example sweep from init**: `neurogen init --examples` writes a sweep over
  `BATCH_SIZE` and `LR` with four combinations. `--no-examples` writes an empty
  spec.
- **Epoch-bounded early stopping**: `all_to_epoch`, `all_at_epoch`,
  `align_to_best`, and `align_to_best_at_epoch` judge each epoch against its own
  baseline. A missing baseline passes, and `all_any_epoch` uses the latest
  baseline.
- **Early-stop observability**: baseline changes log `reason=baseline_moved`
  only when a rule revises a past epoch. Each epoch logs one INFO line per rule
  with the value, threshold, reference, verdict, and failure count.
- **Early-stop resilience**: a failed reference refresh keeps the previous view,
  missing sources warn once, and a resumed run merges its own logged history.
- **`torch.compile` logging**: the train and CUDA eval paths log the compile
  mode and `fullgraph` at INFO instead of printing them.
- **Expanded README**: machine settings, CLI apps, and Sweeps are documented,
  with absolute links so PyPI can render the README.

### Breaking changes

- The `neurogen.config.tune` module is removed. A project adds
  `<package>/config/tune.py`.
- `neurogen tune` requires a project and a module-level instance config.
- `default_base_config` and `DEFAULT_SPEC_PATH` are removed.
  `validate_sweep` and `render_config` require `base_config`.
- Early-stop semantics changed. Epoch-bounded modes no longer retroactively fail
  on a later reference improvement, missing re-sampled baselines pass, resumed
  runs re-judge their pre-resume epochs, and only a firing rule that revised
  past epochs produces `baseline_moved`.

### Known limits

- A sweep needs a project. Builtin-only runs cannot be swept.
- The generated `<package>/config/tune.py` is machine-local under the
  `.gitignore` rule. Re-run `neurogen init` after a fresh clone.
- The reference view caches reads within one refresh. Each epoch still reads
  every watched history once.
- Selector selection is re-evaluated every refresh, so the selected run can move
  while sibling runs keep training.
- The no-filter fallback compares against every other run in the experiment and
  warns once at launch.

Record: [plans/releases/archive/0.6.0.md](plans/releases/archive/0.6.0.md)

## 0.5.0

Classification examples in `neurogen init`.

- **Two classification examples**: `init` writes `classification_example`, which
  imports builtins, and `custom_import_example`, which imports local strategy,
  model, and dataset modules. Both replace the text-generation example.
- **Generated sample data**: `data/example/data.parquet` holds `id`, `tokens`,
  and binary `targets`. Both examples split rows by `id % 5` into
  `example_train` and `example_val`.
- **Examples flag**: `neurogen init --no-examples` writes the package and marker
  without example code or data.
- **`.gitignore` merge**: `init` appends its defaults between marker lines, asks
  before appending unless `--force`, and replaces only that block on a re-run.
  `--no-gitignore` skips the file.
- **Data-layer fixes**: `TextScalarDataset` reads its configured target column
  instead of a literal `y`, and `collate_token_batches` handles optional fields
  that are `None` for every item.
- **Tutorial modules**: the generated local modules document inputs, outputs,
  dtypes, and shapes. `TinyScalarDataset` keeps the inherited constructor and
  reads `MAX_LEN` and `PAD_TOKEN_ID` from the config module, so `eval` works.
- **Documentation**: the README quickstart, the experiments guide, and the
  changelog describe both examples and the `.gitignore` contract.

### Breaking changes

- The generated `example` experiment is removed. A fresh `init` writes
  `classification_example` and `custom_import_example`.
- The generated `.gitignore` ignores `<package>/config/*.py`. A fresh clone has
  no instance configs or example parquet until `init` is re-run.

### Known limits

- The generated examples train on a synthetic 16-row parquet, enough to prove
  the wiring but not a real task.
- `classification_example` uses the binary path. The tracker's multi-class
  branch is unexercised in the scaffold.
- `data/example` exists only with `--examples`. A bare project has no `data/`
  directory.
- `plans/releases/init-classification-examples.md` remains the design record for
  the naming alternatives and the data decisions.

Record: [plans/releases/archive/0.5.0.md](plans/releases/archive/0.5.0.md)

## 0.4.0

Scalar text targets, per-item cache fixes, and a dateless eval pass.

- **`TextScalarDataset`**: reads a dedicated `y` column, concatenates token
  columns into `x`, and applies a per-row formatter. `cast_scalar_target` is the
  default, and `ThresholdTargetFormater(theta=...)` thresholds a binary label.
- **Smaller sequence dataset**: `weights`, `return_date`, and `theta` are gone
  from `TextSequenceDataset`. Its target is the input shifted by `offset`.
- **Cache keys**: `max_len` and `offset` no longer key the cache. Both apply in
  `__getitem__`, while `truncate_method="drop"` still records `drop_max_len`.
- **Single-pass eval**: `neurogen eval` runs once over validation when
  `--start-date` is omitted and logs under `exports/full`. `--interval` and
  `--end-date` require `--start-date`.
- **Showcase at eval start**: `showcase(*, dataset, epoch=None)` runs before the
  validation loop, so the artifact survives a failure in the loop.
- **Checkpoint size in logs**: each checkpoint save logs its file size. The S3
  processor's `get_filesize` is a stub.
- **Naming conventions**: datasets and batches use `{input}_{output}`, and
  strategies use a task name. The rule is in
  [docs/design/naming-conventions.md](docs/design/naming-conventions.md).

### Breaking changes

- `weights`, `return_date`, and `theta` are removed from `TextSequenceDataset`
  and its config. A config that still sets one fails at construction.

### Known limits

- `TextScalarDataset` still returns `TokenBatch`. The `TextScalarBatch` rename is
  deferred.
- The dateless eval reuses the experiment's `val_loader`. The windowed path
  keeps a fixed batch size of `16`.
- `S3CheckpointProcessor.get_filesize` is a stub. S3 checkpointing is not
  implemented.

Record: [plans/releases/archive/0.4.0.md](plans/releases/archive/0.4.0.md)

## 0.3.0

Right-context offset targets and tail token metrics.

- **Offset targets read right context**: target position `j` is
  `x[ind + offset + j]`, so the target starts `offset` tokens after the input
  and uses real tokens instead of padding. A source that runs out still pads.
- **Random start reserves room**: the random truncation start is drawn from
  `[min_len, length - max_len - offset]`, falling back to `min_len`. It stays
  deterministic from the seed, epoch, and index.
- **`min_length` renamed to `min_len`**: the knob matches `max_len`, and its
  default is now `2`, so the shortest row is BOS plus one token.
- **Tail token metrics**: text training logs `<split>_last-token-accuracy` for
  the final real target and `<split>_offset-tokens-accuracy` for the last
  `offset` predictions.
- **Project config modules**: `init` writes a `<package>/config/` package. From
  0.5, each example has a config module named after it.
- **Version from metadata**: `neurogen.__version__` reads the installed
  distribution and raises `ImportError` for an uninstalled checkout.

### Breaking changes

- `min_length` is renamed to `min_len`. A config that still sets the old name
  fails at construction.

### Known limits

- The offset-token metric needs the dataset bound. Outside `Engine` it falls
  back to padded-tail inference.
- `min_len` defaults to `2`, which drops single-token and empty rows.

Record: [plans/releases/archive/0.3.0.md](plans/releases/archive/0.3.0.md)

## 0.2.0

Deterministic resume. A resumed run continues the original random streams
instead of restarting from the experiment seed.

- **Resume restores RNG state**: checkpoints store an optional `Checkpoint.rng`
  covering torch CPU and CUDA, Python `random`, and numpy. A resume restores it
  before training, and a checkpoint without it warns and restarts from the base
  seed.
- **Loader RNG isolation**: each DataLoader gets its own `torch.Generator`, so
  the global RNG draw does not shift the sampler stream on resume.
- **Random truncation by epoch**: with `truncate_method="random"`, the offset
  depends on the seed, epoch, and sample index. The engine calls `set_epoch`,
  persistent workers read the shared value, and worker RNG is not captured.
- **Resume logging**: a resume logs the run id, checkpoint epoch, start epoch,
  seed, and whether the checkpoint carried RNG state.
- **Documentation**: `docs/training.md` documents deterministic resume, and
  `docs/apps.md` notes the RNG restore on the train app.

### Known limits

- Worker-side RNG is not captured. Future worker randomness needs its own
  capture or derivation.
- Checkpoints written before the `rng` field still load, but the resume restarts
  from the experiment seed.
- CUDA RNG state does not transfer across a different device count. The resume
  warns and skips the CUDA restore.

Record: [plans/releases/archive/0.2.0.md](plans/releases/archive/0.2.0.md)

## 0.1.0

The first public release, on PyPI as `neurogen`.

- **One package and a light CLI**: `pip install neurogen` installs one
  top-level package and the `neurogen` console script, and `python -m neurogen`
  runs the same CLI. `import neurogen` and `import neurogen.cli` load none of
  torch, transformers, MLflow, seaborn, or sklearn.
- **Builtins from the package**: builtin models, datasets, strategies,
  tokenisers, losses, and experiments run with no project.
- **Project scaffold**: `neurogen init [NAME]` writes an importable project with
  a `neurogen.toml` marker, package, example experiment, and config defaults. It
  runs no `git init` and no `pip install`.
- **Direct imports and experiment forms**: local runs import components by
  Python path. `--project PATH` selects a project, and `-e` accepts `name`,
  `pkg.mod.name`, `neurogen:name`, or `path/to/file.py`.
- **Modal deploy**: `neurogen deploy` builds a builtin-only image from a local
  wheel. A user project is not packaged into the image.
- **Python support**: 3.12 and 3.13, with
  `requires-python = ">=3.12,<3.14"`.
- **CI and publishing**: Forgejo Actions tests both Python versions, smokes an
  installed wheel, guards the version against the last release, and publishes
  `v*` tags with twine.

### Known limits

- Modal deploys a builtin-only image. A user project is not included.
- Python 3.14 is not supported.

Record: [plans/releases/archive/0.1.0.md](plans/releases/archive/0.1.0.md)
