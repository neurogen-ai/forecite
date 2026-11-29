# Roadmap

Forward-looking work for `neurogen`, written as feature plans rather than
numbered releases. A plan gets a version number when the owner chooses to
implement and release it, and the shipped plan moves to
[`plans/releases/archive/`](plans/releases/archive/). Shipped releases are
itemised in [CHANGELOG.md](CHANGELOG.md), and the pre-0.1 roadmap table is
archived at
[`plans/legacy/releases/README.md`](plans/legacy/releases/README.md).

## Shipped

### 0.1.0 - first public release

`neurogen` installs from PyPI as one top-level package with a `neurogen`
console script, on Python 3.12 and 3.13.

- `neurogen init` generates a structured, importable project with a
  `neurogen.toml` marker.
- Local runs reach builtin and user components by direct Python import: no
  plugin registry and no editable install.
- `neurogen deploy` builds a builtin-only Modal image from a locally built
  wheel.
- Forgejo Actions runs a 3.12/3.13 CPU test matrix, an installed-wheel smoke, a
  version-bump guard on every pull request and main push, and a tag-triggered
  PyPI release workflow.

Known limits at 0.1.0: there are no security guardrails, and custom project
code does not run on Modal. The deployed image carries the builtins only. Full
details are in
[`plans/releases/archive/0.1.md`](plans/releases/archive/0.1.md).

### 0.2.0 - deterministic resume

A resumed run continues the original random streams instead of restarting from
the experiment seed. Checkpoints carry the main-process RNG state, each loader
gets its own generator, and the random truncation offset is derived from
`(trunc_seed, epoch, index)` rather than a worker RNG draw. Full details are in
[`plans/releases/archive/0.2.0.md`](plans/releases/archive/0.2.0.md).

## Active plans

### Custom code on Modal images

Proposed, not implemented. Ships the user project into the deployed image so an
experiment with custom models, datasets, strategies, and tokenisers runs
remotely, not just locally. `neurogen deploy` would build the project wheel
alongside the framework wheel, resolve its dependencies from the project lock
file, layer the image so code edits skip the dependency install, and assert the
in-container versions match the client. `--with-project` would opt in; plain
`neurogen deploy` stays builtin-only.

Plan:
[`plans/releases/modal-custom-code.md`](plans/releases/modal-custom-code.md).

### Modal config cleanup

Proposed, not implemented. One pass over the Modal runtime config: give the
embedder and training GPU choices a single documented story, log the resolved
Python, torch, CUDA, GPU, and app at container startup, and move the PyTorch
and Python versions for the image into `config.toml`.

Plan:
[`plans/releases/modal-config-tidy.md`](plans/releases/modal-config-tidy.md).

### Experiment config refactor

Proposed, not implemented. Move the config files and the config parsing logic
into separate directories.

Plan:
[`plans/releases/experiment-config-refactor.md`](plans/releases/experiment-config-refactor.md).
