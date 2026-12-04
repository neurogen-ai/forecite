# Modal runtime

The Modal runtime runs a job in a remote GPU container instead of the local
process. The project `config.toml` is the source of every Modal setting, and
`neurogen deploy` packages the project into the deployed image.

## Settings

`[runtime.modal]` in the project `config.toml` holds the modal settings. The
table lists the keys, the default, and which apps read each one.

| Key | Used by | Default | Purpose |
| --- | --- | --- | --- |
| `app_name` | deploy and all dispatch | project distribution name, then `neurogen` | Modal app name |
| `torch_version` | deploy image | `2.6.0+cu124` | Pinned PyTorch version installed before the wheels |
| `torch_index_url` | deploy image | `https://download.pytorch.org/whl/cu124` | Index for the torch pin; omit only for a PyPI-resolvable version |
| `project` | both | `forecite` | Modal project label, printed on dispatch |
| `gpu.default` | all remote GPU workloads | `L4` | Fallback GPU type |
| `gpu.preprocess` | preprocess embedding | `gpu.default` | Override for `ModalEmbeddingGPU` |
| `gpu.train` | train | `gpu.default` | Override for `ModalTrainGPU` |
| `gpu.eval` | eval | `gpu.default` | Override for `ModalEvalGPU` |
| `embedder_batch_size` | data apps | `64` | Batch size for the GPU embedder |
| `python_version` | both | `3.12` | Interpreter of the Modal image |
| `timeout` | train/eval | `86400` | Container timeout in seconds |
| `staged_volume` | both | `openalex-staged` | Volume holding the staged datasets |
| `checkpoint_volume` | train/eval | none | Scratch volume for checkpoints |
| `raw_volume` | none | `openalex-raw` | Declared only; no code path reads it |
| `tracking_uri` | both | none | MLflow override; empty inherits `[env].tracking_uri` |
| `secrets` | both | empty list | Modal secret names attached to the container |

GPU selection is a nested table:

```toml
[runtime.modal.gpu]
default = "L4"
preprocess = "T4"
train = "B200"
eval = "L4"
```

`default` is the fallback for every workload. `preprocess` selects the GPU for
`ModalEmbeddingGPU`; the preprocess pipeline container itself is CPU-only.
Train and eval use separate deployed classes, so their GPUs can differ. A
missing override inherits `default`.

`app_name` resolves from the configured value, then the project distribution
name, then `neurogen`. `neurogen init` writes the package name as the default,
so two projects do not overwrite each other's dispatch target. Deploy and all
five dispatch sites use the same resolver.

`torch_version` and `torch_index_url` are read when the deploy client imports
the runtime. A locally tagged torch build such as `2.6.0+cu124` needs an index
URL because PyPI has no local-tag wheels; omitting the URL for such a version
fails with instructions. The container re-import has no `config.toml` and uses
the runtime defaults, but the deployed image already carries the resolved torch
layer. The resolved app name, Python, torch version and index URL, GPUs,
volumes, and timeout are logged when the runtime is imported.

`checkpoint_volume` is required for remote train and eval. A missing key fails
fast with the name of the key to set.

`secrets` names existing Modal secrets, created with
`modal secret create <name> KEY=VALUE ...`. When a repo-root `.env` exists, the
runtime attaches it as well, so the Cloudflare Access token can live only
there.

`config.env.modal_runtime_config(env)` is the typed accessor. It rejects an
unknown key.

Code: src/neurogen/config/env.py, src/neurogen/runtime/modal_runtime.py

## Deploy the project image

`neurogen deploy` auto-detects a project (`neurogen.toml` or a
`[tool.neurogen]` table in `pyproject.toml`), or uses the root `--project`
option, and deploys the framework and project together as one image and one
Modal app. Deploying outside a project fails. There is no builtin-only deploy
and no `--with-project` flag.

The project `pyproject.toml` is authoritative. Deploy requires a static
`[project].name`, static `[project].version`, a non-dynamic
`[project].dependencies` list (it may be absent), and `[build-system].build-backend`. A missing
`pyproject.toml`, missing backend, dynamic version, or dynamic dependency list
fails before the Modal CLI is invoked. `uv.lock` is not read, and optional
extras and dependency groups are not installed.

The image installs in this order:

```text
debian_slim
  -> pinned torch from [runtime.modal]
  -> external project requirements
  -> neurogen wheel
  -> local dependency wheels with --no-deps
  -> project wheel with --no-deps
  -> image env
```

The framework wheel is built from the running checkout unless `--wheel PATH` is
given. The project wheel is built from the project root unless `--project-wheel
PATH` is given. Both the project wheel and any local dependency wheels are
written to `<project>/dist/`; an explicit project wheel is validated and copied
there. Existing wheels for the project distribution are replaced, while
unrelated wheels are left alone.

Local dependencies are PEP 508 direct references such as
`foo @ file:///path/to/foo`, or `[tool.uv.sources]` path entries. They are built
recursively with cycle detection and duplicate-name checks. Editable and git
dependencies are rejected instead of being staged. A wheel that does not
contain the package named in the project marker fails with both names in the
message.

Each build input is copied with `add_local_file(copy=True)` before pip installs
it. No project source tree is copied and no project `config.toml` is baked in.
The project wheel contains only files declared by the project packaging
configuration, so missing package data fails at dataset or experiment import
time, not silently at image build time. A generic Docker or OCI artifact is
planned for 0.11.0.

Code: src/neurogen/apps/deploy.py, src/neurogen/image/

## Local and Modal dispatch

The pipelines are identical on both runtimes. The runtime owns dispatch, and
the CLI apps never branch on it.

`--runtime modal` selects the Modal backend for any app and overrides
`[runtime].default`. The data apps call a remote function and wait for the
result.

Train and eval create the MLflow run client-side, then spawn a
`ModalTrainGPU` or `ModalEvalGPU` container respectively and return at once.
The caller gets the MLflow run id and a Modal FunctionCall id, and follows the
job with `modal.FunctionCall.from_id(<id>).get()`.

Project experiments run remotely. The client resolves the canonical project
wheel from `<project>/dist/` and carries its name, version, and SHA-256 in the
job payload. If no matching wheel is present, train fails and tells the caller
to run `neurogen deploy`; eval warns and continues.

The container checks the installed project distribution and the baked wheel
digest. Train raises before the pipeline starts when the name, version, or
digest differs, and the error names the redeploy command. Eval logs a warning
and continues. Eval also reads the training run's `project.name`,
`project.version`, and `project.sha256` tags for the expected identity and tags
its own run with the identity it actually ran on, plus
`project.expected_*` values when they differ. A project without a version bump
but with changed code is still stale; the wheel digest is the stronger check.

A project experiment artifact is still loaded from the carried or downloaded
bytes. It executes under its real dotted module name, for example
`demo.experiments.foo`, with `__package__` set to `demo.experiments`, so
relative imports resolve against the installed project package. Builtin and
path-based experiments keep the plain artifact loader.

Code: src/neurogen/runtime/factory.py, src/neurogen/runtime/local.py,
src/neurogen/runtime/modal_runtime.py, src/neurogen/config/loader.py

## Volumes

The staged volume is the data source. Data apps read and write it, and train
and eval mount it. It is not auto-created, so create it once with
`modal volume create <label>` before dispatch. `[source.modal].volume` must
equal `[runtime.modal].staged_volume`, or dispatch fails.

The checkpoint volume holds in-container scratch for `torch.save` and the
artifacts that go to MLflow. It is created on demand.

The `embedders` volume holds the embedder `cache_dir`. It is created on
demand.

Code: src/neurogen/runtime/modal_env.py, src/neurogen/runtime/modal_runtime.py,
src/neurogen/config/env.py
