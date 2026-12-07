# Tune job auto-resume from object storage

Status: proposed. Depends on `plans/features/ray-tune-backend.md`.

## Problem

A Ray Tune driver can run for hours. If the driver process or its container
dies, the sweep stops. The operator has to find the experiment path, remember
which job was running, and start the correct restore command. If the container
is replaced, the manifest and lock state are gone unless they live outside the
container.

Tune can restore an experiment with `Tuner.restore` and continue unfinished
trials from their registered checkpoints. That mechanism needs three things
from this feature:

- A durable record of the current job and enough information to rebuild the
  trainable.
- A durable record of per-trial progress so an operator can see what survived.
- A lock so two containers cannot resume the same job and double-run trials.

## Goal

On container start, the entrypoint reads durable state, acquires a lease, and
resumes the last unfinished tune job without operator input.

- The job manifest lives in object storage, not on the container filesystem.
- Tune experiment state and checkpoint pointers live in durable storage.
- Only one driver owns a job at a time.
- A stale driver loses its lease and stops writing.
- A new driver restores unfinished trials with `Tuner.restore`.
- Completed and intentionally stopped trials are not rerun.
- MLflow remains the source of truth for real metrics and checkpoints.
- The manifest contains no secrets.

## Non-goals

- Exactly-once training. A crash can replay the work since the last engine
  checkpoint.
- Replacing Tune's scheduler state with the manifest. Tune owns trial scheduling
  state. The manifest is the index and recovery record.
- Auto-starting worker pods or installing KubeRay. That belongs to the cluster
  deployment.
- A multi-tenant job queue. This feature resumes one active job per scope.
- Cross-region replication of state.
- Resuming from an incompatible code or image version.

## State layout

Use one object-store prefix per project or tune scope.

```text
s3://<bucket>/neurogen-tune/
  active/
    <scope>.json
  jobs/
    <job_id>/
      job.json
      lock.json
      progress/
        <trial_id>.json
  ray/
    <tune_name>/
      experiment_state-*.json
      <trial_dir>/
        ...
```

`active/<scope>.json` is a small pointer to the latest job. `scope` is the
project id plus the experiment name, or a user-supplied name. Keeping a pointer
avoids scanning every job on boot.

`jobs/<job_id>/job.json` is the job manifest.

`jobs/<job_id>/lock.json` is the lease. Keep it separate from the manifest so
lease updates do not rewrite the manifest on every heartbeat.

`jobs/<job_id>/progress/<trial_id>.json` is written by the trainable after each
report or checkpoint. It is for recovery visibility. Tune's experiment state
remains the scheduler's source of truth.

`ray/<tune_name>/` is Tune's `storage_path`. Point this at the same bucket or a
separate bucket, but keep it durable. Do not use the container filesystem or an
`emptyDir`.

## Configuration

Add a top-level `[tune]` table to the machine settings document.

```toml
[tune]
state_uri = "s3://my-bucket/neurogen-tune"
storage_uri = "s3://my-bucket/neurogen-tune/ray"
scope = "demo.rhae"
lock_ttl_s = 900
heartbeat_s = 60
resume = "auto"
```

`state_uri` is the manifest, progress, and lock prefix. `storage_uri` is Tune's
experiment storage. They may be the same bucket with different prefixes.

`lock_ttl_s` must be at least three times `heartbeat_s`. A shorter TTL makes a
slow heartbeat look like a dead driver. A longer TTL delays recovery.

`resume` accepts:

- `auto`: resume an unfinished job, otherwise start a new one.
- `always`: resume the active job even if it is marked completed. Used for
  deliberate reruns, not normal boot.
- `never`: start a new job. Used for tests and manual overrides.

The object store uses the existing S3 transport and credential chain where
possible. The driver needs read and write access to `state_uri` and
`storage_uri`. Worker pods need read and write access to `storage_uri` for
Tune checkpoints and read access to the artifact store. Do not mount the
manifest lock credentials into workers if the platform can avoid it.

A local `file://` state URI is allowed for development and tests. It is not a
production fallback because a container restart loses the file.

## Job manifest

`job.json` describes the job and how to rebuild the trainable. Write it before
the first Tune launch and update it on state transitions and heartbeats.

```json
{
  "schema_version": 1,
  "job_id": "01J...",
  "scope": "demo.rhae",
  "status": "running",
  "created_at": "2026-01-01T12:00:00Z",
  "updated_at": "2026-01-01T12:05:00Z",
  "neurogen_version": "0.13.0",
  "image_digest": "sha256:...",
  "experiment_spec": "rhae",
  "project_root": "/workspace/project",
  "project_wheel_uri": "s3://.../project.whl",
  "project_wheel_sha256": "...",
  "settings_spec": "file:///workspace/config.toml",
  "sweep_spec_uri": "s3://.../tune.py",
  "sweep_spec_sha256": "...",
  "base_config_uri": "s3://.../base-config.py",
  "base_config_sha256": "...",
  "tune_name": "tune-rhae",
  "tune_storage_uri": "s3://my-bucket/neurogen-tune/ray",
  "tune_experiment_path": "s3://my-bucket/neurogen-tune/ray/tune-rhae",
  "trainable": "neurogen.training.tune_trainable:tune_trainable",
  "parent_run_id": "mlflow-parent-id",
  "total_trials": 16,
  "completed_trials": 0,
  "best_metric": null,
  "best_trial": null,
  "attempt": 1,
  "last_error": null
}
```

Rules:

- Store references and hashes, never secret values.
- Store the image digest and `neurogen_version`. `Tuner.restore` expects the
  same trainable code. A mismatch marks the job `blocked` and requires an
  operator decision.
- Store enough to rebuild the param space. The sweep spec and base config are
  referenced by URI and hash, so a new container can fetch the same bytes.
- Store the MLflow parent run id so a resumed driver does not create a second
  parent tree.
- Do not store the full model checkpoint. Store only the run id, experiment id,
  and epoch in progress objects.

Manifest writes use compare-and-swap. Read the current ETag, write with
`If-Match`, and retry on `412 Precondition Failed`. If the object store does not
support conditional writes, use a small DynamoDB table, Redis, or a Kubernetes
Lease for the manifest and lock. Cloudflare R2 support for S3 conditional
writes must be verified before relying on it.

## Progress object

Each trial writes its own progress object. There is no cross-trial contention.

```json
{
  "schema_version": 1,
  "job_id": "01J...",
  "trial_id": "tune_trainable_ab12",
  "attempt": 2,
  "run_id": "mlflow-run-id",
  "experiment_id": "123",
  "epoch": 20,
  "checkpoint_epoch": 20,
  "metrics": {
    "val_loss": 0.42,
    "val_MAE": 0.18
  },
  "updated_at": "2026-01-01T12:04:30Z",
  "driver_fence": 7
}
```

Write the progress object after Tune accepts the checkpoint pointer. Do not
write it before the engine checkpoint is durable. A progress object that points
at a missing checkpoint is worse than no progress object.

Readers ignore progress objects with a `driver_fence` lower than the current
lock fence. A stale driver that lost its lease can still finish a write, but its
progress will not be treated as current.

The manifest's `completed_trials`, `best_metric`, and `best_trial` are summaries.
The per-trial progress objects and Tune's experiment state are the detailed
record. Do not reconstruct scheduler decisions from progress objects.

## Lock and lease protocol

Use a lease object with a fencing token.

```json
{
  "schema_version": 1,
  "job_id": "01J...",
  "owner": "container-hostname-uuid",
  "fence": 7,
  "acquired_at": "2026-01-01T12:00:00Z",
  "heartbeat_at": "2026-01-01T12:04:30Z",
  "expires_at": "2026-01-01T12:19:30Z"
}
```

Acquire:

1. Attempt to create `lock.json` with `If-None-Match: *`.
2. If the create succeeds, the caller owns the job with `fence = 1`.
3. If the object exists, read it.
4. If `expires_at` is in the future, another driver owns it. Log the owner and
   exit without touching the job.
5. If the lease is expired, replace it with `If-Match: <etag>` and increment
   `fence`. If the conditional write fails, another driver won the race. Go
   back to step 3.

Heartbeat:

1. Every `heartbeat_s`, update `heartbeat_at` and `expires_at` with
   `If-Match`.
2. If the write fails with `412`, the lease was stolen. Stop the Tune run,
   close the MLflow run, and exit. Do not keep writing progress or manifest
   state.
3. Update the manifest heartbeat at a lower frequency, for example every third
   heartbeat, to reduce manifest churn.

Release:

1. On clean exit, write the final status to the manifest.
2. Delete `lock.json` with `If-Match` on the current ETag.
3. If the driver dies, the lease expires and the next container steals it.

Fencing matters because object-store writes are not transactional across
objects. A stale driver can still write a progress object after losing the
lease. The `driver_fence` field lets readers discard stale writes. Manifest
writes should also carry the fence and use `If-Match` on the manifest ETag.

If the object store does not support conditional writes, use a backend with
real leases. Do not implement a best-effort read-then-write lock over plain
`PutObject`. Two containers can both read an absent object and both write.

## Startup flow

The driver entrypoint is the only process that runs this flow. Worker pods
start Ray and accept tasks. They do not read the manifest or acquire the lock.

```text
1. Read [tune] settings and the scope.
2. Read active/<scope>.json.
3. If no active job, create job_id, write manifest, write active pointer.
4. Acquire the lock. Exit if another live owner holds it.
5. Read the manifest and verify image digest, neurogen version, project wheel,
   sweep spec hash, and base config hash.
6. If the manifest is completed and resume=auto, start a new job or exit.
7. If Tune experiment state exists at tune_experiment_path:
       tuner = tune.Tuner.restore(tune_experiment_path, trainable, resume=...)
   Else:
       rebuild param_space from the sweep spec and start a new Tuner.
8. Mark the manifest running, start heartbeat.
9. tuner.fit().
10. Mark completed or failed, release the lock.
```

The entrypoint must acquire the lock before reading Tune state or starting a
restore. Reading first is safe but wastes time. Restoring first is not safe
because two drivers can restore the same experiment.

`Tuner.restore` handles unfinished trials. Completed and ASHA-terminated trials
stay as they are. A trial that failed and has a registered pointer checkpoint
resumes from that checkpoint. A trial with no checkpoint restarts from epoch 1.

If Tune's experiment state is missing but the manifest and progress objects
exist, the first release should fail with a clear `state_missing` status. A
later phase can rebuild a new Tune experiment and inject `load_id` and
`load_epoch` from progress objects, but that needs a reliable trial-to-config
mapping and is more complex than it looks.

## Container and Kubernetes integration

For a plain container, run the entrypoint under systemd or a supervisor. The
service restarts the entrypoint after a crash, and the entrypoint resumes the
job. The container needs the same project code, config, and image after reboot.

For Kubernetes, run the driver in a Job or a RayJob with a retry policy. Mount
the state bucket through the S3 client or a shared PVC. Do not rely on the head
pod's local disk.

KubeRay does not auto-resume Tune. It creates and deletes Ray pods. The
entrypoint calls `Tuner.restore`. If a RayJob is marked failed after the head
pod dies, the controller or a supervisor must start a new driver container with
the same manifest. A Kubernetes Job with `backoffLimit` and a non-zero exit on
unexpected driver death is sufficient for a first version.

Use one driver lock per job. A second driver should exit, not wait forever. If
the platform supports a Kubernetes Lease, use it instead of the object-store
lease for faster failover and no clock-skew ambiguity.

The worker image must contain the same `neurogen`, project wheel, and Ray
version as the driver. Store the image digest in the manifest. A worker with a
different code version can produce a trainable import mismatch during restore.

## Observability

Log these fields at startup, on every lease event, and on completion:

- `job_id`, `scope`, `status`
- `owner`, `fence`, `expires_at`
- `tune_experiment_path`
- `attempt`, `completed_trials`, `total_trials`
- `best_metric`, `best_trial`
- `last_error`

Expose a small `neurogen tune status` command that reads the manifest and prints
the same fields. It should work without Ray installed.

Do not log config source bytes or secret values. The manifest stores references
and hashes.

## Failure modes

Object store unavailable at boot. Retry with backoff. Do not start a driver
without a lock. If the store is down for longer than the startup deadline, exit
so the supervisor retries.

Stale lock with a live old driver. The TTL decides. Keep `lock_ttl_s` at least
three times the heartbeat. Use a fencing token so the new driver's writes win.

Split brain from a lost conditional write. If the backend cannot provide
conditional writes or leases, use DynamoDB, Redis, or a Kubernetes Lease.
Do not ship a best-effort lock on top of unconditional `PutObject`.

Clock skew. Store UTC timestamps. Treat the lease as expired only when the
local clock is past `expires_at` by a safety margin. Prefer a server-side lease
if the platform offers one.

Code or image mismatch. Mark the job `blocked`, keep the lock, and print the
expected and actual digests. Do not attempt a restore with different code.

Tune state missing. Mark the job `state_missing` and stop. Do not silently start
from scratch while progress objects say trials were running.

MLflow or artifact store unavailable. Tune can restore trial state, but the
engine cannot load the real checkpoint. Retry, or mark the job blocked after a
deadline. The pointer checkpoint is not a substitute for the artifact store.

Manifest write conflict. Reload the manifest, reapply the state transition, and
retry with the new ETag. Never overwrite a newer status with an older one.

## Implementation phases

### Phase 1: durable manifest and progress

- Add `[tune]` settings parsing.
- Add `TuneStateStore` with an S3 implementation and a local file implementation
  for tests.
- Write the manifest before `Tuner.fit`.
- Write per-trial progress from the Tune reporter.
- Add `neurogen tune status`.
- Add `--resume` for manual restore.
- Test manifest CAS, progress writes, and missing-state errors.

### Phase 2: lease and heartbeat

- Add lock acquisition, heartbeat, release, and fencing.
- Stop the driver when it loses the lease.
- Add tests for concurrent acquisition, expiry, steal, and stale writes.
- Add a startup deadline for object-store access.

### Phase 3: automatic entrypoint

- Add `scripts/tune_entrypoint.py` or an app command.
- Read `active/<scope>.json`, acquire the lock, verify hashes, and call
  `Tuner.restore`.
- Add a systemd unit example and a Kubernetes Job or RayJob example.
- Add a code-version mismatch path that blocks rather than restarts.

### Phase 4: cleanup and operations

- Add retention for completed jobs and old Tune experiments.
- Add a command to mark a job abandoned and release a stuck lease.
- Add a command to list jobs and show the best metric.
- Add metrics for lease age, heartbeat age, and resume count.

## Test plan

- Unit tests with a fake conditional object store for acquire, conflict,
  expiry, steal, heartbeat loss, and release.
- Tests that a stale fence cannot update the manifest or progress.
- Tests that the manifest never contains secret values.
- Tests that a completed job is not resumed by `resume=auto`.
- Tests that a version mismatch blocks restore.
- Tests that `Tuner.restore` is called with the stored experiment path and that
  a missing experiment path produces `state_missing`.
- A local integration test starts a fake Tune driver, kills it, releases the
  lease by expiry, and resumes a one-trial experiment from a pointer
  checkpoint.
- A Kubernetes smoke test runs a RayJob, kills the head pod, and verifies that
  the replacement driver resumes from object storage.

## Open questions

1. Is the state store always S3, or does this need a generic object-store
   interface? Recommendation: S3 first, with a small store protocol so a
   DynamoDB or Redis lease backend can be added without rewriting the manifest.
2. Should the manifest and Tune's `storage_path` share a bucket? Recommendation:
   yes, but separate prefixes and separate retention rules.
3. Should `active/<scope>.json` support multiple concurrent jobs per project?
   Recommendation: no for the first release. One active tune job per scope.
4. Should a missing Tune experiment state rebuild from progress objects?
   Recommendation: no in the first release. Fail clearly instead of guessing
   which trial config belongs to which progress object.
5. Should the driver release the lease on `SIGTERM`? Recommendation: yes, after
   Tune has received the stop request and the MLflow run has been closed.
   Otherwise let the TTL expire.
