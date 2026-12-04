# Roadmap

Forward-looking work for `neurogen`, written as feature plans rather than
numbered releases. A plan gets a version number when the owner chooses to
implement and release it, and the shipped plan moves to
[`plans/releases/archive/`](plans/releases/archive/). Shipped releases are
itemised in [CHANGELOG.md](CHANGELOG.md), and the pre-0.1 roadmap table is
archived at
[`plans/legacy/releases/README.md`](plans/legacy/releases/README.md).

## Recently shipped

- **0.11.0: auto batch sizing and epoch timing.** `BATCH_SIZE` and its split
  variants accept `"auto"`, accumulation is declared as target examples, and
  each epoch logs `train_s_per_example`. Record:
  [`plans/releases/archive/0.11.0.md`](plans/releases/archive/0.11.0.md).
- **0.10.0: project wheels in Modal images.** `neurogen deploy` now builds the
  framework and project wheels and deploys them as one Modal image and app,
  with dependency staging, identity checks, and project experiment loading.
  Record:
  [`plans/releases/archive/0.10.0.md`](plans/releases/archive/0.10.0.md).

## Active plans

### Modal config cleanup

Proposed, not implemented. One pass over the Modal runtime config: give the
embedder and training GPU choices a single documented story, log the resolved
Python, torch, CUDA, GPU, and app at container startup, and move the PyTorch
and Python versions for the image into `config.toml`.

Plan:
[`plans/features/modal-config-tidy.md`](plans/features/modal-config-tidy.md).

### Experiment config refactor

Proposed, not implemented. Move the config files and the config parsing logic
into separate directories.

Plan:
[`plans/features/experiment-config-refactor.md`](plans/features/experiment-config-refactor.md).
