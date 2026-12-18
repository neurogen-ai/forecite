# Lazy-import boundary

Settled in v2.5.0 (ratified 2026-09-16). Applies to every future CLI-reachable
module, not just the ones this release touched.

## The rule

Heavy third-party imports (torch, transformers, mlflow, seaborn, sklearn)
never run at CLI import time. `import neurogen.cli` must stay free of them,
so every `--help`, arg-parse error, and dispatch boundary stays responsive.
Modal client paths must additionally stay free of torch and transformers: a
machine without torch must be able to build and dispatch a Modal runtime.

## How to comply

- Defer at the shallowest point that needs the import: command bodies in
  `apps/*`, method bodies in `runtime/*`, function bodies in `config/*`.
  Don't scatter lazy imports deeper than the first consumer.
- Names used only in annotations go behind `TYPE_CHECKING` (stringified
  annotations are safe because these modules carry
  `from __future__ import annotations`).
- Pure-metadata registries (embedder names and dims, and anything like them)
  live in import-light modules so client code can read them without the ML
  stacks. Add new embedders to the torch-free registry, not to the module
  that implements the embedder.
- Torch-typed config classes (`Experiment`, `RunContext`) are under a strict
  invariant: nothing may call `get_type_hints` on them at runtime. The
  preprocess step protocol no longer calls `get_type_hints`; it upgrades step
  dicts without it.

## Preprocess op discovery and `--list-ops`

The preprocess op layer follows the same rule, in three parts:

- `data/preprocess/ops.py` and `data/preprocess/discovery.py` are
  import-light: no torch, transformers, or polars at module load. Polars is
  imported under `TYPE_CHECKING` and only pydantic is needed at runtime.
- Project ops are found by parsing `<package>/preprocess/*.py` with `ast`. No
  project module is imported during discovery. `OpRegistry` stores the module
  and class names as strings, and `load_op` imports one only when a step names
  it, so `--help`, an arg-parse error, and a pipeline built from builtins
  never import a project module.
- `apps/preprocess_listing.py`, which imports Rich and every listed op class,
  and `build_op_registry` are imported inside the eager `--list-ops` callback
  in `apps/preprocess.py`. That callback exits before origin validation, so
  both stay off the ordinary `preprocess` startup path.

## The two deliberate exceptions

Import-time side effects that must stay module-level:

- `apps/train.py`: `warnings.filterwarnings("ignore")`, so it silences
  warnings from later heavy imports.
- `apps/preprocess.py`: `os.environ["TOKENIZERS_PARALLELISM"] = "true"`,
  set before transformers loads anywhere in the process.

Everything else gaining a deferred import must be a pure definition. The
inventory pass before deferring greps for `environ[`, `filterwarnings`,
`basicConfig`, `seed(`, `set_num_threads`, and module-scope logger config.

## Enforcement

`tests/test_cli_import_weight.py` pins the end state with subprocess
`sys.modules` assertions: `import neurogen.cli` is light, Modal client
modules are torch- and training-free, the two side effects survive, and no
module outside `src/neurogen/runtime/` reads config at import time. New code
that breaks these assertions fails the suite; new heavyweight modules need
their own light metadata split first.
