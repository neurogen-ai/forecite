# Neurogen 0.x proposal: Modal config cleanup

Status: proposed. Depends on 0.1.

## Goal

One pass over the Modal runtime config. Today the GPU choice, the image build,
and the version pins are split across constants and two overlapping config
keys. This proposal makes them explicit, logged, and editable from
`config.toml`.

## 1. One GPU story

The current code has two GPU defaults for one image:

- `_GPU_TYPE` (`gpu`, default `L4`) drives `ModalEmbeddingGPU`
  (`src/neurogen/runtime/modal_runtime.py:70,248`).
- `_TRAIN_GPU` (`train_gpu`, default `A10G`) drives `ModalTrainingGPU`
  (`:82,342`).
- Both classes share `image=preprocess_image` (`:253,343`), and the builder is
  named `build_preprocess_image` (`:189`) even though training uses it.

Proposed: rename the builder to `build_runtime_image`, and keep one GPU
default with optional per-workload overrides so the two-class split is a
workload choice, not a second silent default. Suggested keys under `[modal]`:

```toml
[modal]
gpu = "L4"            # default for every remote class
train_gpu = "A10G"    # optional override for ModalTrainingGPU
```

Document the mapping from key to class in one place. Do not change the app
name or the dispatch function names.

## 2. Modal GPU runtime logging

The container logs tell you little about what it actually ran. The import-time
config dump is `logger.debug` (`:216`), and the setup and run lines
(`:278,369,376,384`) do not bind the resolved Python, torch, CUDA, GPU, app, or
image. Proposed:

- One container-startup line that records the app name, Python version, torch
  version, CUDA build, requested GPU, and the image build identity.
- One per-run line at each remote entry point that records the job kind and
  the resolved GPU.
- A documented log level so container `INFO` lines reach the Modal dashboard,
  and a check that library loggers propagate rather than being swallowed.

## 3. PyTorch and Python versions in `config.toml`

`_PYTHON_VERSION` already reads config (`:71`), but `_TORCH_PIN` is a hardcoded
constant (`:168`). Proposed: move both into the same `[modal]` section so the
image build and the in-container version assertion read one source.

```toml
[modal]
python_version = "3.12"
torch = "2.6.0+cu124"
```

`build_runtime_image` passes both into `modal.Image.debian_slim(...)` and
`pip_install(...)`, and the deploy preflight warns when the configured torch
does not match a local extra, so the local and remote environments cannot
drift without a message.

## Out of scope

No security guardrails (D14), no custom project code in the image (0.2), and no
new plugin or component model.
