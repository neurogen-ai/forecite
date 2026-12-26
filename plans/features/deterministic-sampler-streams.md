# Deterministic sampler streams for epoch reconstruction

Status: proposed. Coordinate with the open S3 dataset cache plan at
[`s3-dataset-stream.md`](s3-dataset-stream.md): the cache planner
needs the same per-epoch index plan, so this sampler contract should land before
or with the cache planner. Do not implement while a dependent release record
still has unanswered decisions that change the sampler or cache boundary.

## Problem

We need to answer, after a run, which dataset examples were selected during a
given virtual epoch for a given seed, both with a custom sampler and without one.
The current answer cannot be computed from `(seed, epoch, sampler, dataset)`.

Seeding currently happens before the experiment is built. Model construction
then consumes the process-global torch RNG, and training consumes it again every
step through dropout and attention dropout. Sampler order is interleaved with
that stream:

- `RandomSampler` draws a fresh generator seed from the global RNG on every
  `__iter__`, then samples from its private generator.
- `WeightedRandomSampler` and `AutoBinnedSampler` use their generator, which is
  the global RNG when none is supplied.
- `PortionSampler` uses `torch.randint` on the global RNG.
- `StratifiedClassSampler` uses global `torch.randperm` calls.

Epoch N therefore depends on all model RNG consumption in epochs 1..N-1 and on
the torch version and model implementation. The loader generator set by
`_install_rng_isolation()` does not help: it keeps the DataLoader worker base
seed off the global RNG, but the sampler still reads the global stream.

The fallback of replaying from a checkpoint is incomplete. Builtin configs use
`CHECKPOINT_INTERVAL = 0`, and a checkpoint captures RNG after the current
epoch's training, so it can replay the next epoch rather than the epoch it
belongs to. Capturing batch IDs or full index lists every run would make the
question answerable, but that is avoidable storage and instrumentation.

## Goal

Make epoch membership a pure function of a stable seed, the epoch, the sampler
recipe, and the dataset identity.

- Each sampler gets a dedicated RNG stream seeded per epoch, not one stream
  shared with model initialisation or training.
- The runtime uses the same index plan that post-hoc analysis reconstructs.
- No full batch-ID or index capture is required on every run.
- Resume keeps model RNG determinism from the checkpoint while sampler order
  comes from the epoch key.
- The cache planner can request the epoch plan without iterating the sampler a
  second time and shifting the training stream.
- Runs record enough version and identity metadata to detect an incompatible
  reconstruction.

The no-sampler case remains trivial: a sequential loader without shuffle shows
dataset order, adjusted only by batching and `drop_last`.

## Non-goals

- Reconstructing old runs from their seed alone. Their sampler order depended on
  the old global-RNG behaviour.
- Capturing every batch ID or full index list on every training run. A small
  optional plan digest is acceptable for verification.
- Making arbitrary worker-side randomness deterministic under persistent
  workers. Only the sampler and the derived truncation contract are covered.
- Changing the dataset cache design itself. This plan supplies the sampler
  ordering contract the cache planner consumes.

## Decisions

- Sampler seeding uses a stable hash with an explicit scheme version, for
  example `blake2b("neurogen-sampler-v1:<seed>:<stream>:<epoch>")`, not Python
  `hash()` or a single long-lived generator.
- A wrapper owns the per-epoch stream and exposes `plan_for_epoch(epoch)` so the
  runtime, cache planner, and post-hoc helper share one implementation.
- The engine tells the sampler which epoch it is entering, mirroring the
  existing `Dataset.set_epoch` hook.
- Builtin samplers accept or expose a private `torch.Generator`. PyTorch
  `RandomSampler` and `WeightedRandomSampler` can use their existing
  `generator` attribute; `PortionSampler` and `StratifiedClassSampler` gain one.
- A custom sampler without generator support either has its plan materialised
  under an isolated global RNG or fails with a clear message when exact
  reconstruction is requested. The chosen fallback is an open decision.
- The DataLoader generator is separate from the sampler generator and is also
  seeded per epoch where practical. It controls worker seeding, not index order.
- Sampler scheme version, sampler recipe, and dataset identity are recorded so a
  post-hoc reconstruction can reject incompatible inputs.
- This is a breaking determinism change: the same experiment seed will produce
  a different sampler order than before.

## Design

### Seed derivation

Add a small sampler seeding module, for example
`src/neurogen/data/samplers/seeding.py`.

```python
def derive_sampler_seed(
    seed: int,
    epoch: int,
    *,
    stream: str = "train",
    scheme: str = "neurogen-sampler-v1",
) -> int:
    ...
```

Use `hashlib.blake2b` and constrain the result to a valid torch generator seed.
The `stream` distinguishes train, validation, and any future index-producing
loader. The scheme string is part of the derivation and is recorded on the run,
so a later algorithm change does not reinterpret old runs silently.

### Epoch-seeded sampler

Wrap the experiment's sampler in an epoch-aware adapter.

```python
class EpochSeededSampler(Sampler[int]):
    def __init__(self, sampler, *, seed: int, stream: str): ...
    def set_epoch(self, epoch: int) -> None: ...
    def plan_for_epoch(self, epoch: int | None = None) -> list[int]: ...
    def __iter__(self) -> Iterator[int]: ...
    def __len__(self) -> int: ...
```

`plan_for_epoch()` returns the exact ordered indices for the requested epoch and
caches the current epoch's plan. `__iter__()` consumes that plan, so the planner
and the training loop cannot observe different orders.

For samplers that support a private generator, set a fresh generator seeded from
`derive_sampler_seed(...)` before iteration. For global-only custom samplers, the
fallback must materialise the order synchronously under an isolated global RNG,
then restore the process state. It must not leave the global RNG seeded while
DataLoader prefetching and model training overlap.

### Builtin sampler changes

- `RandomSampler`: the wrapper sets `.generator` so `__iter__` does not draw its
  seed from global RNG.
- `WeightedRandomSampler` / `AutoBinnedSampler`: the wrapper sets `.generator` so
  `multinomial` uses the dedicated stream.
- `PortionSampler`: add a generator argument and pass it to `torch.randint`.
- `StratifiedClassSampler`: add a generator argument and pass it to every
  `torch.randperm` call.

No experiment should need to know the seed derivation. The train pipeline can
install the wrapper after building the experiment, alongside the current RNG
isolation step. Experiments may also wrap their sampler directly when they need
custom stream names.

### DataLoader stream

Keep a dedicated DataLoader generator and seed it per epoch:

```python
loader.generator = torch.Generator().manual_seed(
    derive_dataloader_seed(seed, epoch=epoch, split=split)
)
```

This affects worker startup seeds. With `persistent_workers=True`, workers are
not reseeded per epoch; they continue their own RNG. That is acceptable while
worker-side randomness remains the derived truncation offset. Future
worker-side augmentation needs its own `(seed, epoch, index)` derivation or a
worker restart policy.

### Engine integration

Add a sampler-epoch hook beside `_set_dataset_epoch()` in the engine and call it
before constructing the train or eval loader iterator. Datasets and samplers
use the same absolute epoch number.

The cache planner should call `plan_for_epoch()` on the same wrapper before the
DataLoader iterates. It must never call `iter(sampler)` separately to obtain the
plan.

### Post-hoc reconstruction

A helper takes a rebuilt dataset and sampler, or a run's experiment snapshot,
plus a seed and epoch, and returns the ordered indices:

```python
indices = sampler.plan_for_epoch(epoch)
```

The helper then maps indices to row IDs through the dataset, or applies the
loader's batch size and `drop_last` when the caller needs the examples actually
fed rather than the indices selected by the sampler. Custom batch samplers that
change the plan need their own reconstruction path.

The helper must be explicit about the dataset version it uses. A changed source,
filter, subsample, or cache manifest can preserve the same indices while changing
the rows they identify.

### Run metadata

Record enough metadata to make reconstruction auditable:

- sampler RNG scheme version;
- sampler stream name;
- sampler recipe when not recoverable from the experiment artifact, such as
  class, `num_samples`, `replacement`, `portion`, and constructor arguments;
- dataset cache fingerprint or equivalent source/window/filter identity;
- optionally a small per-epoch plan digest.

A digest is not a replacement for deterministic seeding. It is a cheap way to
detect that a reconstructed plan does not match the plan actually consumed.

## Implementation touchpoints

- `src/neurogen/data/samplers/seeding.py` — stable seed derivation, wrapper, and
  plan API.
- `src/neurogen/data/samplers/portion_sampler.py` — generator support.
- `src/neurogen/data/samplers/stratified_class_sampler.py` — generator support.
- `src/neurogen/training/engine.py` — sampler `set_epoch` hook before loader
  iteration.
- `src/neurogen/training/pipeline/train.py` — install sampler wrappers and
  per-epoch DataLoader generators with `_install_rng_isolation`.
- `src/neurogen/training/checkpointing/rng.py` — keep model RNG capture and
  document that sampler order no longer depends on it.
- `src/neurogen/training/tracking/params.py` or the train pipeline — record the
  sampler scheme and recipe.
- `docs/training.md` — document the deterministic sampler contract and migration.
- `docs/data-pipeline.md` — document sampler generator support and the plan API.

## Tests

- The same `(seed, epoch, sampler, dataset)` produces the same order regardless
  of preceding model RNG consumption.
- Different epochs produce different orders, and the derivation is stable across
  processes.
- `RandomSampler`, `WeightedRandomSampler`, `AutoBinnedSampler`,
  `PortionSampler`, and `StratifiedClassSampler` all honour the dedicated stream.
- A global-only custom sampler follows the documented fallback or raises the
  documented error.
- The runtime plan and `plan_for_epoch()` return the same indices; the planner
  does not consume the sampler twice.
- Resume from epoch N reproduces the uninterrupted plan for N+1 while model RNG
  still restores from the checkpoint.
- `drop_last` and batch-sampler handling return the examples actually shown.
- Post-hoc reconstruction returns the same row IDs as a runtime recording test.
- A changed dataset fingerprint or sampler scheme is rejected or reported.

## Breaking changes

- Sampler order changes for the same experiment seed because the sampler no
  longer shares the model's global RNG stream.
- Old runs cannot be reconstructed from seed alone. They require captured IDs, a
  checkpoint RNG replay for the next epoch, or the old code path.
- Any custom sampler that depends implicitly on the global RNG needs generator
  support or the fallback path.

## Known limits

- Persistent DataLoader workers do not reseed per epoch.
- Custom samplers whose order depends on external mutable state cannot be
  reconstructed from the seed and dataset alone.
- Dataset identity is only as strong as the recorded fingerprint. A source that
  changes without changing size, mtime, ETag, or the configured filters can
  still produce stale reconstruction.
- The helper does not make model training bitwise deterministic, only sampler
  membership.
- Old checkpoints remain loadable, but their sampler stream cannot be replayed
  with the new scheme.

## Open decisions

> Implementation gate: answer each question in this section, record the choice,
> then remove the question before starting implementation.

1. Custom-sampler fallback: materialise the plan under an isolated global RNG,
   or reject exact reconstruction and require generator support? Recommendation:
   materialise with a warning for compatibility, but expose a strict mode.

2. Plan materialisation policy: keep lazy iteration for samplers with private
   generators and materialise only on demand, or always materialise per epoch so
   the cache planner has a stable list? Recommendation: lazy by default with
   `plan_for_epoch()` materialising and caching when requested.

3. Sampler recipe metadata: extend the generic param walker to record sampler
   constructor state, or add explicit sampler tags in the train pipeline?
   Recommendation: explicit sampler tags, because sampler internals are not a
   stable configuration surface.

4. Dataset identity: record the IPC cache manifest fingerprint as a run tag, or
   rely on the experiment artifact plus source URI and filters? Recommendation:
   record the fingerprint when the dataset reports one.

5. Loader stream scope: per-epoch loader generator on all loaders, or only on
   loaders with worker-side randomness? Recommendation: seed every loader per
   epoch, but document the persistent-worker limitation.

6. Stream naming: fixed `train`/`val` names, an experiment-declared label, or a
   loader index? Recommendation: role name plus an optional experiment label.

7. Per-epoch plan digest: always record it, make it opt-in, or omit it?
   Recommendation: opt-in for large datasets, because hashing the full plan has
   a linear cost per epoch.

8. Migration policy for old runs: provide a legacy replay path from checkpoint
   RNG, or explicitly declare those runs unreconstructable? Recommendation:
   document the limitation and support replay only where a checkpoint with RNG
   state already exists.
