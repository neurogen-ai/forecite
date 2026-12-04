# Remote data apps

Status: deferred. 0.12.0 adds S3 dataset staging for `train`, `eval`, and
`cache build` only. `describe`, `engineer`, and `preprocess` remain local in
0.12.0.

## Scope

When this feature lands:

- `describe` reads an `s3://` dataset location through the same staging source
  used by `train` and `eval`.
- `engineer` reads `s3://` input and writes to a configured remote output.
- `preprocess` reads `s3://` origin and writes partitions to a remote
  destination.
- The `cache` app reports remote-backed inputs and outputs consistently.
- Remote write paths use the same ETag and size manifest rules as staging.
  Partial remote output is never treated as complete.

## Non-goals

- Streaming rows during a remote app run. The 0.15.0 cache work owns that.
- A remote index or metadata service.
- Changing dataset `__getitem__` semantics.
- Deleting remote objects through `neurogen cache`.

## Open questions

1. Does `preprocess` write directly to S3, or stage locally and upload on
   completion? Recommendation: stage locally and upload after a partition is
   complete, so a failed run cannot publish partial parquet.
2. Does `engineer` need a remote destination, or only a remote input?
   Recommendation: remote input first; remote output only when a real workflow
   needs it.
3. Should remote writes use the same `[source.s3]` transport, or a separate
   output table? Recommendation: same transport until different credentials or
   endpoints are needed.
4. How are existing remote outputs addressed by `cache build` and by a later
   run? Recommendation: an ETag-and-size manifest at the output prefix, matching
   the staging manifest.
5. Should `describe` cache its result remotely, or only read remote inputs?
   Recommendation: read only; descriptions remain run-local output.

## Relationship to the release plan

- 0.12.0: S3 dataset staging for `train`, `eval`, and `cache build`.
- 0.15.0: bounded segment cache and index translation.
- This feature: remote reads and writes for the data apps, after the staging
  contract has settled.
