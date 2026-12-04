# Custom code on Modal images

Status: shipped in 0.10.0. This document is kept as the feature-plan record;
the authoritative release record is
[`plans/releases/archive/0.10.0.md`](../releases/archive/0.10.0.md).

## Goal

Run a project's custom models, datasets, strategies, and tokenisers on Modal,
not only builtin experiments. The project reaches the container as an
installed wheel; copying source and injecting `PYTHONPATH` are not supported.

## Shipped shape

`neurogen deploy` auto-detects the project and deploys the framework and
project as one Modal image and one app. There is no `--with-project` opt-in and
no builtin-only deploy; deploying outside a project fails.

The project `pyproject.toml` is the deploy manifest. Deploy requires static
`[project].name`, `[project].version`, and `[project].dependencies`, plus
`[build-system].build-backend`. `uv.lock` is not read. Only base dependencies
are installed; optional extras and dependency groups are out of scope for
0.10.0.

The framework wheel is built from the running checkout unless `--wheel PATH`
is passed. The project wheel is built from the project root unless
`--project-wheel PATH` is passed, in which case it is validated and copied into
`<project>/dist/`. Local dependencies written as PEP 508 `file://` direct
references or `[tool.uv.sources]` path entries are built recursively with cycle
and duplicate-name checks. Editable and git dependencies are rejected.

The image install order is:

```text
base
  -> pinned torch from [runtime.modal]
  -> external project dependencies
  -> neurogen wheel
  -> local dependency wheels with --no-deps
  -> project wheel with --no-deps
```

No project source tree and no project `config.toml` are copied. Per-run config
continues to travel through the 0.9.0 `--config` seam. Wheel build, metadata,
source discovery, version comparison, digest calculation, and local dependency
staging live in `src/neurogen/image/`; the deploy command is a consumer.

The Modal app name resolves from `[runtime.modal].app_name`, then the project
distribution name, then `neurogen`. `neurogen init` writes the package name as
the default. Deploy and all dispatch sites share the resolver. The project
wheel, local dependency wheels, and identity values are written to
`<project>/dist/` and the generated shim environment respectively.

Project name, version, and wheel digest travel in the train/eval job payload.
Train checks them against the installed project distribution and baked wheel
digest and raises before the pipeline starts. Eval warns and continues, tags
the run with the actual identity, and records `project.expected_*` values when
the training run asserted a different identity. The experiment artifact still
comes from the carried/downloaded bytes; it executes under its real dotted
module name so relative imports resolve against the installed project package.

## Historical alternatives

The original plan considered `uv.lock` or exported requirements as the
dependency source and an explicit `--with-project` switch. Both were
superseded by the 0.10.0 decisions recorded above and in the release record.
Source copying and `PYTHONPATH` injection remain unsupported.

## Known limits

- The project must be a buildable Python package with `pyproject.toml` and a
  build backend.
- `uv.lock` is not read; reproducibility depends on the declared dependency
  constraints.
- Optional extras and dependency groups are not installed.
- Editable and git dependencies are unsupported.
- Native dependencies need a compatible Linux wheel or a working build
  toolchain.
- A project wheel contains only packaged files; data files and instance configs
  must be declared by the project packaging or they fail at import time.
- Eval identity mismatches warn rather than fail, so a stale project can
  evaluate code that differs from training.
- `neurogen.toml` and `config.toml` remain separate.
- The image builder does not produce a generic Docker or OCI artifact; that is
  0.11.0.

## Tests

The 0.10.0 suite covers wheel building and metadata, package membership,
digest calculation, local dependency discovery and recursive staging,
`--project-wheel`, missing manifests/backends and dynamic metadata, the exact
image builder chain, resolved app-name dispatch, train mismatch rejection, eval
warning-only behaviour, project experiment loading with relative imports, and
the generated `[runtime.modal]` defaults and `dist/` ignore.
