# S3 dataset streaming and bounded cache

> Open feature plan. This was the 0.15.0 cache release record; that window shipped
> the text-sequence and masking work without it, so the plan stays open for a
> later release. When it is scheduled, the window runs from the previous tag to
> that release commit, and the implementation gate applies again.

> Implementation gate: do not implement this plan while any item remains in
> the Open decisions section. Each item must be answered in this plan and
> removed before code work begins.

## Decisions

- This release generalises the dataset cache behind a base class shared by the
  existing local datasets and the remote-backed path introduced in 0.12.0.
- The cache is bounded. A configured maximum controls how much local data is
  resident on disk, in memory, or both. A sufficiently large maximum reproduces
  the current full-cache behaviour.
- The main process owns index selection and cache planning. DataLoader workers
  do not each maintain an independent remote client.
- The main process fetches rows in as few object-store requests as possible. It
  groups selected indices by cache segment and fetches whole segments, not one
  object request per sample.
- Consumed cache segments are replaced asynchronously. Worker reads are gated
  until the requested segment is complete.
- The global sample index remains the index used by sampling, truncation, and
  deterministic RNG. The cache translates a global index to a local row
  location. It must not change the index seen by `random_truncation_offset`,
  samplers, or resume logic.
- Existing dataset classes keep their public constructor and `__getitem__`
  contract. The new cache is an internal backend.
- The existing full local cache path remains available. The remote streaming
  path is opt-in until it passes the determinism and `with_window` suites.
- The `cache` app is refactored for the new cache metadata. It continues to
  list, build, and remove caches, and reports bounded-cache state when present.

## Changes

### Cache base class

Add an internal cache protocol and base implementation. The protocol covers:

- `len()` for the dataset length
- global-to-local index translation
- segment request and readiness
- read by global index
- epoch or window changes
- shutdown and cleanup

The base class owns:

- cache capacity and segment sizing
- segment lifecycle
- readiness gating
- background fill scheduling
- failure propagation
- counters for hits, misses, fetches, evictions, and bytes
- logging and a final cache summary

The first implementation can be a disk-backed segment cache using local files
or memory-mapped arrays. A RAM-only or shared-memory backend is an Open
decision.

### Main-process index selection

The main process computes the indices the epoch will request before workers
read them. For a shuffled or binned sampler, it knows the sampler's permutation
and can group indices by source segment.

The planner:

1. obtains the sampler order for the epoch
2. maps each global sample index to its remote source segment
3. fetches or schedules the unique segments in request order
4. gates worker reads on segment completion
5. replaces segments after their last scheduled use

This preserves the existing sampler order and does not require DataLoader
workers to understand object storage.

### Global and local indices

The dataset exposes global indices to samplers and the engine. The cache backend
maps a global index to a local segment and row. The public `__getitem__` still
receives the global index.

The truncation path must use the global index. `random_truncation_offset` uses
`(seed, epoch, index, length)` and resume depends on that exact index. A cache
that renumbers rows before `__getitem__` would change the truncation window and
break deterministic resume.

A source segment may be a parquet row group or a fixed row block. The mapping
from global row to segment is stored in a dataset index built from parquet
metadata. The local cache index is not a new dataset identity.

### Segment fetch and replacement

When a segment is needed, the cache:

- marks it in flight
- downloads or reads the smallest remote unit that covers the segment, such as
  a parquet row group or a byte range
- writes it to the cache in a temporary location
- verifies size, checksum, or ETag where available
- publishes it atomically
- releases waiting workers

When the cache is full, it evicts the least valuable completed segment. A
segment is not evicted while a worker is reading it or while it is in flight.
The eviction policy is an Open decision. The default should favour segments
that are already consumed and not needed again in the current epoch.

### Current local behaviour

With a cache maximum large enough to hold the dataset, the new path must produce
the same row values, row order, truncation offsets, and epoch order as the
current IPC cache. The implementation keeps the existing `load_or_build` path
under a local adapter, so a local run can use the old cache while the new
backend is validated.

The new cache is selected by configuration or by the source type, not by a
silent global default. A local filesystem source may opt in to the new cache to
exercise it before remote use.

### Dataset integration

`TextScalarDataset` and `TextSequenceDataset` use the cache through a common
internal interface. Their config fields, `with_config`, `with_window`,
`set_epoch`, `len`, and `__getitem__` behaviour remain unchanged.

`with_window` may produce a new cache plan over the same source. The cache
should reuse segments that overlap the new window when the source identity and
filter permit it. If reuse is not safe, the cache rebuilds the index for the new
window.

A `subsample` or filter that changes the row set is part of the cache manifest.
The cache must not serve rows from a plan built under different filters.

### DataLoader workers

Workers share a cache handle through the same mechanism the dataset uses for
`epoch_counter`. The cache must be safe with the DataLoader start method used in
the project, including persistent workers and fork on Linux.

A worker never starts its own object-store download unless the chosen design
explicitly uses a per-worker client. The preferred design is one main-process
producer and read-only worker access to published segments.

The cache must tolerate a worker being restarted. A segment that was ready for a
dead worker remains ready if its data is still valid. A segment that was in
flight does not block the epoch forever; a bounded timeout fails the job with a
clear error.

### Retry and failure policy

Transient object-store failures retry with backoff. A permanent failure raises
from the dataset read path, not from a background thread with no traceback. The
main process records the failing segment, global index range, object key, and
retry count.

The run fails rather than silently skipping a sample. A skipped sample would
alter the epoch length and break resume.

### Cache app

`neurogen cache` uses the new metadata where present. For a bounded cache it
reports:

- cache kind and source
- maximum capacity and current size
- segment count, ready, in-flight, and evicted
- source identity and window or filter
- hit and miss counters from the most recent run when recorded

`cache remove` removes the local cache and staged data associated with a named
cache. It never removes remote objects.

### Performance and observability

Log at dataset construction:

- source kind, file count, row count, and segment count
- cache capacity and segment size
- expected fetch pattern for the first epoch

Log at the end of a run:

- segments fetched, reused, and evicted
- bytes fetched
- cache hit rate
- wait time caused by segment gating

The performance acceptance target is an Open decision. At minimum, a remote run
must not issue one object request per sample, and GPU idle time caused by cache
gating must be visible in the logs.

## Tests

- Cache unit tests cover global-to-local mapping, segment readiness, eviction,
  and replacement without remote I/O.
- Determinism tests assert identical batches and truncation offsets under
  resume for the old cache and the new cache.
- Dataset parity tests compare a large local cache and a bounded local cache
  over the same source.
- Remote tests use a fake segment client and assert request grouping rather than
  per-sample requests.
- Worker tests cover persistent workers, fork start, worker restart, and
  shutdown.
- `with_window`, `with_config`, `subsample`, and filtered-cache tests assert that
  manifests and index plans do not cross-contaminate.
- Cache app tests cover new metadata and removal.

## Open decisions

> Implementation gate: answer each question in this section, record the choice,
> then remove the question before starting implementation. Do not implement a
> default and leave the question in place.

1. Cache medium: local disk files, memory-mapped files, process memory, shared
   memory, or a configurable mix? Recommendation: disk-backed mmap for the first
   implementation, because it preserves the current IPC read path and avoids
   large per-worker RAM copies.

2. Segment unit: parquet row group, fixed row block, byte range, or a
   source-defined segment. How is the global-index to segment map built? The
   answer must preserve total `len(dataset)` without downloading every row.

3. Eviction policy: least-recently-used, consumed-first, epoch-aware, or
   explicitly scheduled only? Recommendation: epoch-aware consumed-first with a
   ready or in-flight pin, because the index planner knows the future use order.

4. Maximum cache configuration: one byte maximum, separate memory and disk
   limits, or segment count? What is the default for local and remote sources?
   Which config key or environment variable owns it?

5. Producer model: main-process thread, separate process, DataLoader worker
   prefetch, or an external stage. How do workers receive readiness and data?
   Recommendation: one main-process producer with read-only worker access to
   published segments.

6. Index translation: pass a global index and translate inside the cache, or
   build a local index array and let samplers see local positions? Recommendation:
   keep the global index public and translate inside the cache, because
   truncation and resume depend on the global index.

7. Sampler awareness: should the cache use sampler order directly, or should
   the dataset expose a plan that any sampler can follow? How do binned and
   stratified samplers provide future index use? Without this, consumed-first
   eviction is heuristic.

8. Filter and window reuse: when `with_window` changes the time range, can the
   cache reuse overlapping segments, or must it rebuild the plan? Recommendation:
   reuse only when the source identity and row filter prove that the segment's
   rows are unchanged.

9. Failure policy: retry forever with backoff, fail the run after a bounded
   retry budget, or checkpoint and restart? Recommendation: bounded retries then
   a hard failure with the segment identity in the message.

10. Worker start method: fork only, or also spawn and forkserver? If spawn, what
    state must be serialisable, and how is the shared cache handle passed?

11. Object-store request strategy: fetch a whole parquet file, a row group, or a
    byte range. Does the implementation depend on a Parquet layout with a
    known row-group size? Does it need a local index manifest built at stage
    time?

12. Cache app scope: list only, list and remove, or list, remove, and build
    bounded caches? Recommendation: list and remove local cache state, and build
    only when the source can produce a complete index without streaming.

13. Backward compatibility: is the new cache opt-in by config, by source type,
    or on by default once parity tests pass? Recommendation: opt-in in the
    release that ships it, with a later release changing the default after a
    full test cycle.

14. Performance target: what hit rate, request count, or GPU idle threshold
    makes the release accepted? Recommendation: no per-sample object requests,
    full parity with local cache at a sufficiently large maximum, and a measured
    hit rate and gating time in the final report.

## Breaking changes

- If the new cache changes a configuration key or cache directory layout, an
  existing `neurogen cache` invocation may need the new key or path.
- A bounded cache can evict data that the old cache kept for the whole run.
  Resume and repeated eval must rebuild or refetch it.

## Known limits

- The cache is local to one process or one instance. It is not a distributed
  shared cache across Vast workers.
- Random access to an object store is bounded by segment size. A workload with
  no locality will still fetch many segments.
- The initial planner may only understand the builtin samplers. A custom sampler
  without a future-index plan falls back to heuristic prefetch.
- A cache maximum smaller than the working set can reduce throughput. The
  default must be chosen to preserve the current local behaviour.
- Cache correctness depends on stable object identity. A bucket that overwrites
  objects without changing ETag or size can serve a stale cache.

## Release mechanics

- At the release cut that schedules this plan, reconcile this plan with the
  shipped code, set `[project].version` to that version in `pyproject.toml`, and
  tag it at the release commit.
- Add the `## Unreleased` changelog section if it is not present, then rename it
  to the version and point its record link at the archived path.
- Move this plan to `plans/releases/archive/<version>.md` and update the README
  current-release link to the archived record.
