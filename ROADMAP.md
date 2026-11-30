# Roadmap

Forward-looking work for `neurogen`, written as feature plans rather than
numbered releases. A plan gets a version number when the owner chooses to
implement and release it, and the shipped plan moves to
[`plans/releases/archive/`](plans/releases/archive/). Shipped releases are
itemised in [CHANGELOG.md](CHANGELOG.md), and the pre-0.1 roadmap table is
archived at
[`plans/legacy/releases/README.md`](plans/legacy/releases/README.md).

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
