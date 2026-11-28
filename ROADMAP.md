# Roadmap

Forward-looking plans for `neurogen`, in planned execution order. Shipped
releases are itemised in [CHANGELOG.md](CHANGELOG.md), and the pre-0.1 roadmap
table is archived at
[`plans/legacy/releases/README.md`](plans/legacy/releases/README.md).

## 0.1.0 — first public release

Shipped. `neurogen` installs from PyPI as one top-level package with a
`neurogen` console script, on Python 3.12 and 3.13.

- `neurogen init` generates a structured, importable project with a
  `neurogen.toml` marker.
- Local runs reach builtin and user components by direct Python import: no
  plugin registry and no editable install.
- `neurogen deploy` builds a builtin-only Modal image from a locally built
  wheel.
- Forgejo Actions runs a 3.12/3.13 CPU test matrix, an installed-wheel smoke, a
  version-bump guard on every pull request and main push, and a tag-triggered
  PyPI release workflow.

Known limits at 0.1: there are no security guardrails, and **custom project
code does not run on Modal** — the deployed image carries the builtins only.
Full details are in [`plans/releases/0.1.md`](plans/releases/0.1.md).

## 0.2 — custom code on Modal images

Proposed, not implemented. The 0.2 proposal ships the user project into the
deployed image so an experiment with custom models, datasets, strategies, and
tokenisers runs remotely, not just locally. `neurogen deploy` would build the
project wheel alongside the framework wheel, resolve its dependencies from the
project lock file, layer the image so code edits skip the dependency install,
and assert the in-container versions match the client. `--with-project` would
opt in; plain `neurogen deploy` stays builtin-only.

The tradeoffs, alternatives, and open decisions are in the proposal:
[`plans/releases/0.2.md`](plans/releases/0.2.md).

## 0.3 — Modal config cleanup

Proposed, not implemented. One pass over the Modal runtime config: give the
embedder and training GPU choices a single documented story, log the resolved
Python, torch, CUDA, GPU, and app at container startup, and move the PyTorch
and Python versions for the image into `config.toml`.

Details are in [`plans/releases/0.3.md`](plans/releases/0.3.md).
