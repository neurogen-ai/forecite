# Separate dataset and artifact transport identities

Status: proposed. Depends on 0.12.0. Not scheduled in a release record yet.

## Problem

0.12.0 gives datasets and artifacts one S3 transport table:

```toml
[source.s3]
endpoint_url = "https://<account>.r2.cloudflarestorage.com"
region = "auto"
path_style = true
staging_dir = "/workspace/data-staging"
```

`S3SourceBackend` and `S3ArtifactProcessor` both read that table and both build
their boto3 client through the process-wide AWS credential chain. Dataset
staging uploads nothing, but artifact writes need a read/write key. A read-only
dataset key and a read/write checkpoint key cannot be used in one run.

This is recorded as a known limit in the 0.12.0 changelog and release record.

The same identity leak exists across roles on other backends. `[source.local]`
has one `base_dir`, `[source.modal]` has one `volume`, and neither can express
"read datasets here with this identity, write artifacts there with that
identity". The artifact URI names a destination, but the transport identity is
borrowed from a section named after the dataset source.

## Goal

Give each transport role its own backend settings, endpoint, and credential
reference while keeping the logical locations unchanged:

- Dataset `loc` still names the data. `s3://<bucket>[/<prefix>]`, `local:<name>`,
  and bare names keep their current meaning.
- `[env].artifact_uri` still names the artifact destination. `mlflow://` and
  `s3://<bucket>[/<prefix>]` keep their current meaning.
- The role decides which transport identity is used. It does not change the
  S3 object layout or the dataset staging layout.
- Credentials are named, never embedded. The config may name an AWS profile or
  environment variables. It may not contain access keys or session tokens.
- The rule applies to every backend that supports a role, not only S3.

## Non-goals

- A secret manager or a new place to store secret values.
- Per-run credentials in the job payload.
- A config-driven artifact processor stack. The experiment still composes it.
- Changing the artifact key layout or dataset staging manifest.
- Deriving the role from an object-store URI prefix. The call site knows whether
  it is reading a dataset or writing an artifact.

## Proposed config

Keep the existing backend tables as shared defaults and add role overlays:

```toml
[source.s3]
endpoint_url = "https://<account>.r2.cloudflarestorage.com"
region = "auto"
path_style = true
staging_dir = "/workspace/data-staging"

[source.s3.datasets]
access_key_env = "DATASET_ACCESS_KEY_ID"
secret_key_env = "DATASET_SECRET_ACCESS_KEY"

[source.s3.artifacts]
endpoint_url = "https://<artifacts-account>.r2.cloudflarestorage.com"
access_key_env = "ARTIFACT_ACCESS_KEY_ID"
secret_key_env = "ARTIFACT_SECRET_ACCESS_KEY"
```

A role overlay inherits every field from the backend table and may override:

| Field | Datasets | Artifacts |
| --- | --- | --- |
| `endpoint_url` | yes | yes |
| `region` | yes | yes |
| `path_style` | yes | yes |
| `profile` | yes | yes |
| `access_key_env` | yes | yes |
| `secret_key_env` | yes | yes |
| `session_token_env` | yes | yes |
| `staging_dir` | yes | rejected |

`staging_dir` is dataset-only. Artifact staging is an internal checkpoint cache,
not a user-facing transport root.

The same schema generalises to local and Modal:

```toml
[source.local]
base_dir = "/srv/data"

[source.local.datasets]
base_dir = "/srv/data/read"

[source.local.artifacts]
base_dir = "/srv/artifacts"

[source.modal]
volume = "openalex-staged"

[source.modal.datasets]
volume = "openalex-staged-read"
```

Role support depends on what the backend can do:

| Backend | Datasets | Artifacts |
| --- | --- | --- |
| `s3` | yes | yes |
| `local` | yes | reserved until a local artifact destination exists |
| `modal` | yes | reserved until a Modal artifact destination exists |

A role overlay for an unsupported role raises a configuration error. It is not
silently ignored.

If no role overlay is present, both roles keep using the backend table. Existing
`config.toml` files and settings documents keep working.

## Credential resolution

For S3, the client builder resolves identity in this order:

1. `profile` names an AWS shared config profile. The client uses
   `boto3.Session(profile_name=...)`.
2. `access_key_env`, `secret_key_env`, and optional `session_token_env` name
   environment variables. The values are read when the client is built. A
   missing named variable raises an error that names the variable, not the role
   or a value.
3. No credential fields means the standard AWS environment, shared config, and
   instance chain, as today.

`profile` and the `*_env` fields are mutually exclusive. A partial set of
`*_env` fields is a configuration error.

The settings document and `--settings` use the same shape. Secret values stay in
the process or container environment. For Modal, the deploying project names
separate secrets for the dataset and artifact roles, and the settings document
carries only the variable names.

## API changes

Add one role-aware resolver and a transport object:

```python
@dataclass(frozen=True)
class S3Transport:
    endpoint_url: str
    region: str = "auto"
    path_style: bool = True
    profile: str | None = None
    access_key_env: str | None = None
    secret_key_env: str | None = None
    session_token_env: str | None = None


def resolve_s3_transport(
    env: Env, *, role: Literal["datasets", "artifacts"]
) -> S3Transport: ...
```

`S3ArtifactProcessor` takes the resolved transport instead of three separate
endpoint fields. Keep the flat constructor fields for one release as a
compatibility path for library callers, and map them onto `S3Transport`.
`S3SourceBackend` receives the dataset role transport through its config.

`resolve_dataset_source` resolves the dataset role. The experiment artifact
stack resolves the artifact role. Neither reads `[source.s3]` directly after
this change.

The shared `_s3_client` helper gains an optional transport argument. When the
transport has credential references, it builds a session with those
credentials. When it has only endpoint and addressing settings, it keeps the
default chain.

The boto3 import stays inside the client factory. Config parsing and CLI import
must not import boto3.

## Logging and errors

The run logs the role, endpoint host, region, path style, and credential source
name. It never logs a key, token, or full credential reference value. Logged run
parameters use the same rule.

A missing credential variable names the variable and the role. An authentication
failure names the endpoint and role. It does not fall back to the other role's
credentials.

## Migration

Phase 1 is additive. Existing configs have no role overlays and behave exactly
as they do in 0.12.0. New configs can add `[source.s3.datasets]` and
`[source.s3.artifacts]`.

Phase 2 can deprecate credential fields on the base backend table once role
overlays have shipped for one release. The base table remains the shared
default for endpoint and addressing.

There is no migration for object keys or manifests. The S3 artifact layout and
the staging manifest keep their current fields. The identity used to write an
object is not part of its key or manifest.

## Alternatives

### Named transport profiles

```toml
[transport.datasets]
profile = "dataset-read"

[transport.artifacts]
profile = "artifact-rw"

[transport.profiles.dataset-read]
kind = "s3"
endpoint_url = "..."
```

This scales better when there are many roles or accounts. It also adds a second
config grammar next to `[source]`. Recommendation: start with role overlays under
`[source]`. Move to named profiles only when a third role or a second account per
role appears.

### A separate `[artifact]` table

This would duplicate endpoint and credential parsing and force artifacts to stop
using `[source]` semantics. It also widens the gap between dataset and artifact
configuration. Reject.

### Credentials in the artifact URI

`artifact_uri = "s3://key:secret@bucket/prefix"` puts secrets in logs, job
payloads, and error messages. Reject.

### Switching environment variables per process

Setting different `AWS_*` variables around dataset and artifact construction is
brittle, process-global, and affects MLflow and any other boto3 client. Reject.

## Open questions

1. Overlay or named profiles? Recommendation: overlays now, profiles later.
2. Should an AWS profile name be the preferred credential reference? Support it,
   but keep environment variable names for containers and CI where shared config
   files are not mounted.
3. Should the role be explicit or inferred from the URI? Recommendation:
   explicit at the call site. One bucket can serve both roles with different
   credentials.
4. Should `[source.s3]` credentials be deprecated after one release? Likely yes,
   but only after the overlays have shipped and the docs show the migration.
5. Do Modal secrets need one secret per role, or one secret with prefixed
   variable names? Recommendation: one secret per role, with the settings
   document naming the variables.
6. When should local and Modal artifact destinations be added? Only with a real
   artifact URI scheme and a retention story. Do not add config keys that no
   code path reads.

## Tests

- Unit tests build two fake S3 clients with distinct credential references and
  assert the dataset read uses the dataset identity and the artifact write uses
  the artifact identity.
- A partial `*_env` set, `profile` plus `*_env`, and a raw secret key in config
  all raise configuration errors.
- Role overlays inherit endpoint, region, and path style from the base table and
  can override all three.
- Legacy configs with no overlays produce the same transport as 0.12.0.
- `--settings` documents preserve role overlays. Container env construction
  preserves them and carries no secret values.
- Dataset staging and artifact upload each use the right client. Eval and resume
  use the artifact role for checkpoints and the dataset role for datasets.
- Logs, run parameters, and error messages omit credential values.
- CLI import weight checks stay green, so boto3 is still lazy.

## Relationship to releases

0.12.0 ships the shared `[source.s3]` identity and records the limitation.
This proposal is a candidate for 0.14.0 or later. It should enter a release
record only after the open questions above are answered there.
