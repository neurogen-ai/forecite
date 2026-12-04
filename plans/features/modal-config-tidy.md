# Neurogen 0.x proposal: Modal config cleanup

Status: section 1 implemented with a nested GPU table; sections 2-3 remain
proposed. Depends on 0.1.

## Goal

One pass over the Modal runtime config. Today the GPU choice, the image build,
and the version pins are split across constants and two overlapping config
keys. This proposal makes them explicit, logged, and editable from
`config.toml`.

## 1. One GPU story

Implemented as a nested table under `[runtime.modal]`:

```toml
[runtime.modal.gpu]
default = "L4"
preprocess = "L4"
train = "B200"
eval = "L4"
```

`default` is the fallback for every remote GPU workload. `preprocess` drives
`ModalEmbeddingGPU`; the preprocess pipeline container itself is CPU-only.
`train` drives `ModalTrainGPU`, and `eval` drives `ModalEvalGPU`. Train and
eval are separate deployed classes so their GPUs can differ. The app name and
dispatch function names are unchanged.

The builder rename to `build_runtime_image` remains part of this proposal but
is not included in the GPU config change.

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
