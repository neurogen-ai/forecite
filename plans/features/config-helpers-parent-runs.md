# Config helpers and parent runs

Status: deferred. Proposed for a later release; not scheduled. Depends on
the 0.9.0 config source schemes and the existing MLflow run lifecycle.

The original 0.14.0 release record proposed config helper apps and parent
runs. No such code landed in the `v0.13.2..HEAD` window: there is no
`neurogen config` app, no `neurogen run create`, and no config store change.
This plan is preserved for a later release, and the questions below stay
open against it.

## Decisions

- Config helper apps are part of that later release. They upload config bytes,
  resolve a config name to bytes or a local file, and report a URI for the
  resolved artifact.
- The helper apps use the 0.9.0 config source schemes. They do not create a new
  secret store.
- `neurogen run create` creates a parent, sub-parent, or sweep run and prints
  the run id. It uses the existing MLflow run lifecycle and tags.
- The helper app stores the exact bytes used by `--config` and records the
  SHA-256, source name, config module, parent run, sweep id, and index as run
  tags or object metadata.
- The 0.9.0 resolver remains the only config download path. The helpers add
  upload and name-based lookup around it.
- `tune` continues to run wherever `train` runs. It fetches its base config
  through `--config`, renders child configs locally, and passes local temporary
  files to child `train` processes.
- Uploading rendered child configs is optional but recommended for lineage.
  Each child run gets a config digest and, when uploaded, a config artifact
  reference.
- A sweep run under the parent is the owner of the sweep spec and rendered
  configs. The parent run stays a collection. This avoids ambiguous `:latest`
  resolution when several sweeps share one parent.
- The image build and its runtime settings are not changed by that release.

## Changes

### Config helper app

Add `src/neurogen/apps/config.py` and small helpers in
`src/neurogen/config/store.py` or an equivalent import-light module.

Proposed commands:

```console
neurogen config push \
  --name local_example \
  --file demo/config/local_example.py \
  --experiment neurogen-configs \
  [--parent-id RUN_ID] \
  [--sweep-id SWEEP_ID] \
  [--index auto]

neurogen config resolve \
  --name local_example \
  [--index latest] \
  [--parent-id RUN_ID] \
  [--sweep-id SWEEP_ID] \
  --output /workspace/config.py

neurogen config uri \
  --name local_example \
  [--index latest] \
  [--sweep-id SWEEP_ID]
```

The helper app stores the exact bytes used by `--config`. It records the
SHA-256, source name, config module, parent run, sweep id, and index as run tags
or object metadata. The 0.9.0 resolver remains the only config download path.

### Run create

`neurogen run create` adds a stable way to create a parent or sweep run:

```console
neurogen run create \
  --experiment my-experiment \
  --name sweep-parent \
  [--parent-id RUN_ID] \
  [--tag key=value]
```

The command prints the run id and no secret values. It is usable by a Vast
launcher before the image exists and by a user who wants a parent run for a
manual sweep.

### Tune inside the image

`tune` continues to run inside the container. It fetches its base config through
`--config`, renders child configs locally, and passes local temporary files to
child `train` processes. Uploading rendered configs is optional but recommended
for lineage: each child run gets a config digest and, when uploaded, a config
artifact reference.

A sweep run under the parent is the owner of the sweep spec and rendered
configs. The parent run stays a collection. This avoids ambiguous `:latest`
resolution when several sweeps share one parent.

### Tests

- Config helper tests cover push, resolve, explicit index, latest index, digest
  verification, missing config, and parent or sweep filtering.
- `run create` tests cover parent and tag creation with a fake MLflow client.
- Help and docs tests ensure `neurogen config` and `neurogen run` do not import
  Modal, Docker, torch, or MLflow at CLI import time.
- Docs update `docs/apps.md` and `docs/training.md`.

### Breaking changes and limits for that work

When implemented it is additive: new `neurogen config` and `neurogen run`
commands, and no existing config source scheme change. Its limits are that the
helpers are not a secret manager (config artifacts are trusted code), `:latest`
is a client-side index resolution rather than an MLflow artifact alias, the
helpers add no new store, and `run create` does not launch a job.

## Open decisions

> Implementation gate: answer each question in this section, record the choice,
> then remove the question before starting the deferred work. Do not implement a
> default and leave the question in place.

1. Config store primary: should `config push` write to MLflow artifacts, to an
   S3/R2 object store, or to both with MLflow metadata pointing at object
   storage? Recommendation: MLflow artifact for lineage and small configs, with
   S3/R2 accepted when the MLflow artifact root is object storage.

2. Config key layout: use `configs/<name>/<index>-<hash>.py`,
   `configs/<sweep-id>/<name>/<index>.py`, or another scheme? The layout must
   make `:latest` deterministic and avoid collisions between sweeps.

3. Index allocation: timestamp, ULID, monotonically increasing integer, or
   content hash? How are concurrent writers handled? Recommendation: append-only
   timestamp or ULID, sorted lexicographically, with no mutable `latest` object.

4. `:latest` semantics: latest under a config name alone, under a parent run,
   or under a sweep id? Recommendation: require a sweep id when more than one
   sweep exists under a parent, and reject an ambiguous latest lookup.

5. Config artifact owner: a dedicated config run per upload, the parent run, or
   a sweep run? Recommendation: a sweep run for sweep configs and a dedicated
   config run for ad hoc configs.

6. Config push CLI: should `--index` default to `auto`, and should `push`
   refuse to overwrite an existing index? How is a hash mismatch on `resolve`
   handled?

7. Should `config resolve --output` refuse to overwrite an existing file, or
   write atomically and replace it? Recommendation: write atomically and
   replace, because the output path is usually a container workspace path.

8. Should `run create` accept the same `--tag` syntax as `train`, including
   dotted keys and repeated flags? Recommendation: yes, and reject duplicate
   keys.
