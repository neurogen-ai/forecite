# Run search and checkpoint management helpers

Status: draft design. Not scheduled. This replaces the `s3-helper.md`
placeholder. Do not implement until the open questions below are answered and
recorded, then remove the questions and leave the decisions.

## Context

Two needs are related but should not share one command surface:

1. Find runs, inspect their parameters and metrics, and compare them.
2. Delete checkpoint artifacts safely, either one checkpoint or all but the
   best N for a run.

The original placeholder proposed an S3 helper that displayed runs and pruned
checkpoints by an ephemeral table row id. That row id is not a stable selector,
and run viewing does not belong in an S3-specific app. The design below keeps
run viewing read-only and puts checkpoint management in a separate management
app.

Config upload and config resolution are out of scope. They belong to
`plans/features/config-helpers-parent-runs.md`.

## Settled shape

- Run viewing and checkpoint management are separate apps. At minimum they are
  separate commands.
- Checkpoint management starts with S3-backed runs. A backend-neutral manager
  can come later.
- The management app needs a short, backend-neutral name. The proposed name is
  `art`, so `neurogen art checkpoints ...` can gain other artifact types later
  without renaming the app.
- No implementation starts until the open questions are resolved.

## Proposed command shape

The app split is intentionally noun-first, matching `cache list`,
`cache build`, and `cache remove`.

```console
# Read-only run search.
neurogen runs list \
  --experiment my-exp \
  --parent-id RUN \
  --descendants \
  --param lr=0.001 \
  --metric val_loss<=0.2 \
  --tag type=train \
  --sort-by val_loss:min

# Machine-readable output, full params and metrics.
neurogen runs list --experiment my-exp --sort-by val_loss:min --json

# Counts and sizes require remote artifact listing, so they are opt-in.
neurogen runs list --experiment my-exp --inventory --sort-by val_loss:min

# Checkpoint inventory for one run.
neurogen art checkpoints list --run-id RUN

# Delete one checkpoint.
neurogen art checkpoints delete --run-id RUN --epoch 20

# Keep the best two checkpoints by val_loss, delete the rest.
neurogen art checkpoints prune --run-id RUN --metric val_loss --keep 2

# Preview without deleting.
neurogen art checkpoints prune --run-id RUN --metric val_loss --keep 2 --dry-run
```

## Proposed features

### Run search

- Filter by MLflow experiment.
- Filter by parent run id, with direct children by default and an explicit
  recursive mode.
- Filter by exact parameter values.
- Filter by numeric metric values.
- Filter by tags and run status.
- Sort by a chosen metric in ascending or descending order.
- Render a table with run identity, status, selected parameters and metrics,
  checkpoint count, checkpoint size, artifact count, and artifact size.
- Emit JSON with the full parameter and metric maps.
- Add inventory columns only when requested, because remote listing is slower
  and needs storage credentials.

### Checkpoint management

- List checkpoints for a run with epoch, size, and metric values at the saved
  epochs.
- Delete a checkpoint by `run-id` and `epoch`.
- Prune a run's checkpoints, keeping the best N by a chosen metric. Default N
  is 2.
- Fail before deleting anything when the metric is unavailable at any
  checkpoint epoch.
- Show the full deletion plan and require explicit confirmation.
- Support `--dry-run`.
- Refuse to modify a run that is still running.
- Share the checkpoint parsing, selection, and deletion code between the single
  delete and best-N prune commands.

### Shared internals

Proposed package layout:

```text
src/neurogen/artifacts/
  query.py             MLflow run filters and sorting
  inventory.py         per-run artifact and checkpoint counts and sizes
  checkpoints.py       checkpoint parsing, metric-step validation, best-N
  delete.py            common deletion plan and execution
  backends/
    s3.py              S3 listing and deletion
    mlflow.py          later, for mlflow:// artifact management
```

The CLI apps stay thin. They parse flags, call the shared services, and render
tables or JSON.

## Existing constraints

These are facts from the current code, not design choices:

- `[env].artifact_uri` is not logged as a run tag or parameter. It is recorded
  inside the `config_override.py` artifact, which lives at the artifact
  destination. Management cannot discover the S3 bucket and prefix from MLflow
  alone today. A run tag or an explicit flag is needed.
- `ArtifactProcessor` in `src/neurogen/training/checkpointing/base.py` has no
  list, size, or delete methods. It supports save, load, save_artifact,
  artifact_exists, download_artifact, and get_filesize only.
- `S3ArtifactProcessor` keys objects as
  `<prefix>/<experiment-id>/<run-id>/<name>` but has no list or delete. S3
  listing code exists in `src/neurogen/data/sources/s3.py`, but it is not part
  of the artifact processor.
- `MLflowArtifactProcessor` can check artifact existence and list artifacts,
  but has no delete path.
- For `s3://` runs, the artifact stack is S3 plus an MLflow mirror for
  checkpoints under the MLflow byte limit. Deleting only S3 leaves a readable
  copy. Deleting only MLflow leaves the canonical copy.
- MLflow parentage is a tag, `mlflow.parentRunId`. Direct children are one
  search. Recursive descendants need client-side traversal.
- Runs carry `type=train|eval|tune`, `config.source`, `config.sha256`, and
  `top.<metric>` best tags. MLflow also stores per-step metric history.
- The `cache remove` app is the existing destructive-command precedent. It has
  selection flags, `--dry-run`, `--yes`, and a confirmation prompt.

## Open questions

> Implementation gate: answer each question, record the choice, then remove the
> question before starting implementation. Do not implement a default and leave
> the question in place.

### 1. App names and command split

Should this be two top-level apps, and what are they called?

Proposed:

- `neurogen runs` for read-only search and listing.
- `neurogen art` for checkpoint management.
- `neurogen art checkpoints ...` leaves room for `neurogen art configs ...`
  later.

Do not use `store` as the app name. This repository already uses "store" for
the MLflow tracking store, and that ambiguity will be worse in help text.

Recommendation: two apps, `runs` and `art`.

### 2. Run viewer scope

Should `runs list` read only MLflow metadata, or should it always inventory
artifact storage?

Artifact counts and sizes require remote listing. Doing that for every row
makes a basic listing slow and dependent on S3 credentials. Inventory should be
opt-in:

```console
neurogen runs list --experiment my-exp --inventory --sort-by val_loss:min
```

When inventory is requested and the artifact destination is unknown or
unsupported, show `-` and warn rather than failing the whole listing.

Recommendation: MLflow metadata by default. `--inventory` adds checkpoint and
artifact counts and sizes.

### 3. Management selection model

Is checkpoint management run-centric or store-centric?

Store-centric commands such as `art delete --prefix s3://bucket/...` are
powerful and easy to misuse. Run-centric commands resolve concrete run ids,
derive exact keys, and share the filter code with `runs list`.

Recommendation: run-centric for v1. Destructive commands accept `--run-id` or
the same filter flags as `runs list`, resolve to a concrete run list, print
that list, then act.

### 4. v1 backend scope and the MLflow mirror

Should the first manager handle only S3, and what happens to checkpoint copies
mirrored into MLflow?

For `s3://` runs the processor stack is S3 plus an MLflow mirror for
checkpoints under 100 MB. Deleting only S3 can leave a readable MLflow copy,
which makes "deleted" false and lets an old checkpoint still resume. Refusing
`mlflow://` runs in v1 is reasonable. Silently leaving mirror copies is not.

Recommendation: v1 targets S3-canonical runs and refuses `mlflow://` with a
clear error. When a checkpoint also exists in the MLflow mirror, delete both
copies as one logical operation, or fail before deleting anything if the
mirror cannot be removed. Do not leave hidden copies.

### 5. Artifact URI discovery

How does the manager find the S3 bucket and prefix for a run?

Options are a new run tag, a required CLI flag, or parsing
`config_override.py`. Parsing the config artifact is circular for S3 runs,
because you need the URI to find the artifact. A CLI flag works for old runs.
A tag works for new runs.

Recommendation: add an `artifact.uri` run tag at run creation, and record it on
eval and tune children too. For runs without the tag, require `--artifact-uri`
and fail with a message that names the missing tag. Do not parse the artifact
to find its own location.

### 6. Filter grammar and sorting

What should the search syntax be?

Typed flags are easier to quote, validate, and test than one expression string:

```console
neurogen runs list \
  --experiment my-exp \
  --parent-id RUN \
  --descendants \
  --status finished \
  --param lr=0.001 \
  --param batch_size=64 \
  --metric val_loss<=0.2 \
  --tag type=train \
  --sort-by val_loss:min
```

All filters AND together. Repeated filters of the same kind also AND in v1.
`--parent-id` selects direct children unless `--descendants` is passed.
`--param` is exact string match. `--metric` supports `=`, `!=`, `<`, `<=`, `>`,
`>=`. Missing sort values sort last and warn. A metric sort direction defaults
from `resolve_direction`, with `:asc` or `:desc` as an override.

A boolean expression string can come later as `--filter-expr` if the typed
flags prove insufficient. It should not be the first interface.

Recommendation: typed repeatable flags. No boolean expression string in v1.

### 7. Best-N scope and metric-step rule

Does "keep best N" apply per run or across a selected set of runs?

Keeping the global best N checkpoints across many runs would delete every
checkpoint from all but a few runs. That is too destructive and does not match
"best N checkpoints" for a run.

Recommendation: per run. `art checkpoints prune --run-id RUN --metric val_loss
--keep 2` keeps the best two checkpoints in that run. If the command receives
multiple runs, it applies the rule independently to each run. The metric must
exist at the exact epoch of every checkpoint. If any checkpoint epoch lacks
the metric, fail before deleting anything and list the missing epochs. Ties
keep the later epoch. Default `--keep` is 2, and values below 1 are rejected.

### 8. Deletion safety contract

What must happen before any object is removed?

Validation should finish before the first delete. No partial deletion because
one metric was missing on the third checkpoint.

Recommendation: resolve the full deletion plan, validate every run, every
checkpoint, and every metric step, then print the plan. Prompt for confirmation
unless `--yes` is given. `--dry-run` prints the plan and exits without
prompting. Refuse if any selected run is `RUNNING`. On execution, continue past
individual object failures, report every failure, and exit nonzero if any
object could not be deleted.

### 9. Shared code location

Where should the shared query, inventory, selection, and delete logic live?

Putting it inside `training/checkpointing` would pull MLflow run search and
management concerns into the training path. The apps should stay thin.

Recommendation: new package `src/neurogen/artifacts/` with `query.py`,
`inventory.py`, `checkpoints.py`, `delete.py`, and `backends/`. Keep the
existing artifact processors as the save/load layer and add management methods
or adapters around them.

### 10. Default table shape

Should the table show every parameter and metric by default, or a curated set
with selectable columns?

Every run can have dozens of params and metrics. A default all-column table
becomes unreadable quickly. JSON can still contain everything.

Recommendation: curated default with run id, name, status, started, MLflow
experiment, parent, sort metric, checkpoint count, checkpoint size, artifact
count, artifact size, param count, and metric count. Add `--param-column NAME`,
`--metric-column NAME`, `--columns`, and `--wide`. JSON always includes the
full param and metric maps.

## Deferred beyond this plan

- A backend-neutral store manager with `mlflow://` support.
- Config upload and config listing. See
  `plans/features/config-helpers-parent-runs.md`.
- Deleting non-checkpoint artifacts.
- Boolean filter expressions.
- Cross-run best-N pruning.
- Automatic retention policies after training.

## Draft acceptance criteria

- `runs list` filters by experiment, parent id, parameter values, metric
  values, tags, and status, and orders by a metric.
- `runs list` renders the selected table columns and emits full JSON.
- `runs list --inventory` reports checkpoint and artifact counts and sizes for
  supported runs.
- `art checkpoints delete --run-id RUN --epoch N` deletes exactly that
  checkpoint from the supported backend.
- `art checkpoints prune` keeps the best N checkpoints by a metric, defaults to
  2, and fails without deleting when any checkpoint epoch lacks the metric.
- Both destructive commands share the same selection and deletion code.
- Tests use fake MLflow and fake S3 clients and make no network calls.
- Docs update `docs/apps.md` and the artifact sections of `docs/training.md`.

## Next step

Answer the open questions above and record each decision in this document. Then
write the implementation plan, test plan, and docs changes.
