# Changelog

Releases, newest first. The pre-0.1 history, from the citation-forecast era
through v2.6.0, is in [`docs/legacy-changelog.md`](docs/legacy-changelog.md).

## 0.1.0

First public release, published to PyPI as `neurogen`.

- The distribution and the import name are both `neurogen`. `pip install
  neurogen` installs exactly one top-level package and the `neurogen` console
  script; `python -m neurogen` runs the same CLI.
- `import neurogen` and `import neurogen.cli` do not import torch,
  transformers, mlflow, seaborn, or sklearn, so the CLI stays fast and a
  machine without torch can still build and dispatch a Modal runtime.
- Builtin models, datasets, strategies, tokenisers, losses, and experiments
  are available out of the box and load from the installed package.
- `neurogen init [NAME]` generates a real importable project with a
  `neurogen.toml` marker, a package, an example experiment, and config
  defaults. It runs no `git init` and no `pip install`.
- Local runs reach builtin and user components by direct Python import: no
  plugin registry and no editable install. `--project PATH` selects a project;
  experiments resolve as `name`, `pkg.mod.name`, `neurogen:name`, or a
  `path/to/file.py`.
- `neurogen deploy` builds a builtin-only Modal image from a locally built
  wheel and shells out to the Modal CLI. Packaging a user project into the
  image is not part of 0.1.
- Python support is 3.12 and 3.13, at `requires-python = ">=3.12,<3.14"`.
- Forgejo Actions CI runs the suite on both supported interpreters, smokes an
  installed wheel from a clean venv, guards the version against the last
  release on every pull request and main push, and publishes a `v*` tag to
  PyPI with twine.
