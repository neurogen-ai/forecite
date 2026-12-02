# Modal runtime

The Modal runtime runs a job in a remote GPU container instead of the local
process. The project `config.toml` is the source of every Modal setting.

## Settings

`[runtime.modal]` in the project `config.toml` holds the modal settings. The
table lists the keys, the default, and which apps read each one.

| Key | Used by | Default | Purpose |
| --- | --- | --- | --- |
| `project` | both | `forecite` | Modal project label, printed on dispatch |
| `gpu` | data apps | `L4` | GPU type for embedding and GPU data jobs |
| `train_gpu` | train/eval | `A10G` | GPU type for the training container |
| `embedder_batch_size` | data apps | `64` | Batch size for the GPU embedder |
| `python_version` | both | `3.12` | Interpreter of the Modal image |
| `timeout` | train/eval | `86400` | Container timeout in seconds |
| `staged_volume` | both | `openalex-staged` | Volume holding the staged datasets |
| `checkpoint_volume` | train/eval | none | Scratch volume for checkpoints |
| `raw_volume` | none | `openalex-raw` | Declared only; no code path reads it |
| `tracking_uri` | both | none | MLflow override; empty inherits `[env].tracking_uri` |
| `secrets` | both | empty list | Modal secret names attached to the container |

`checkpoint_volume` is required for remote train and eval. A missing key fails
fast with the name of the key to set.

`secrets` names existing Modal secrets, created with
`modal secret create <name> KEY=VALUE ...`. When a repo-root `.env` exists, the
runtime attaches it as well, so the Cloudflare Access token can live only
there.

`config.env.modal_runtime_config(env)` is the typed accessor. It rejects an
unknown key.

Code: src/neurogen/config/env.py, src/neurogen/runtime/modal_runtime.py

## Local and Modal dispatch

The pipelines are identical on both runtimes. The runtime owns dispatch, and
the CLI apps never branch on it.

`--runtime modal` selects the Modal backend for any app and overrides
`[runtime].default`. The data apps call a remote function and wait for the
result.

Train and eval create the MLflow run client-side, then spawn a
`ModalTrainingGPU` container and return at once. The caller gets the MLflow run
id and a Modal FunctionCall id, and follows the job with
`modal.FunctionCall.from_id(<id>).get()`.

Modal runs builtin experiments only. A project experiment is refused before
dispatch, because the image holds framework code and no user project.

Code: src/neurogen/runtime/factory.py, src/neurogen/runtime/local.py,
src/neurogen/runtime/modal_runtime.py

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
