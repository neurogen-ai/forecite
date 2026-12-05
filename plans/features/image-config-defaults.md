# Image config defaults

Status: proposed. Depends on 0.12.0 machine settings and 0.13.0 image export.
Not scheduled in a release record yet.

## Problem

A portable image carries no machine settings. The operator must pass
`--settings <spec>` on every run, and when that spec is an `s3://` URI the
container must already know how to reach the S3 endpoint.

That creates a bootstrap loop:

- `[source.s3]` in the settings document holds the endpoint, region, and path
  style.
- The settings document cannot be fetched until the S3 client knows the
  endpoint.
- `src/neurogen/config/source.py` creates a plain `boto3.client("s3")`, so it
  only sees the standard AWS environment, not `[source.s3]` from the document
  it is trying to fetch.

Today the workaround is to set `AWS_ENDPOINT_URL_S3` and
`AWS_DEFAULT_REGION=auto` in the Vast instance environment, or to host the
settings document over HTTPS or MLflow. That works, but it splits transport
configuration across the image, the instance, and the settings document.

The image should be able to carry a default machine-settings document. A
runtime document should override it, not replace it outright.

## Goal

Let `neurogen image export` bake a default settings document into the image.

When an image runs with no project `config.toml`, the baked document supplies
the baseline machine settings. When the operator passes `--settings`, the
downloaded document overlays the baked document, with the downloaded values
winning. CLI overrides still win over both.

The immediate outcome is that this works without an endpoint environment
variable:

```console
neurogen --settings s3://my-config/machine.toml \
  -e demo:train \
  train --name vast-smoke
```

The baked default supplies `[source.s3]` for the settings fetch. The downloaded
document supplies the per-environment values, including a different endpoint
if needed for later dataset and artifact traffic.

## Non-goals

- A new secret store. Credential values never enter the image.
- Automatic baking of the project `config.toml`. Baking a file with host
  absolute paths is opt-in and explicit.
- Changing the existing rule that `--settings` replaces the project
  `config.toml`. The baked default is a separate lower layer.
- Changing the Modal job payload. Modal still receives the resolved `Env` in
  `job.env`.
- A general config inheritance system outside the image. This is one baked
  fallback document, not a chain of unlimited overlays.
- Credential reference fields for S3. The standard AWS environment and
  instance chain remain the credential source. A separate transport-identity
  plan owns named credentials.

## Proposed image setting

Add one optional `[image]` key:

```toml
[image]
base_image = "python:3.12-slim"
python_version = "3.12"
default_settings = "config.image.toml"
```

`default_settings` names a TOML file that uses the same grammar as
`config.toml` and the root `--settings` document. A relative path resolves
against the project root. An absolute path is used as is. The file is copied
into the build context and then into the image.

Add a matching CLI override:

```console
neurogen image export --default-settings config.image.toml
```

The CLI value wins over `[image].default_settings`.

When the key is absent, the image carries no default document. Existing images
and exports behave exactly as they do now.

## Baked file location and marker

The generated Dockerfile copies the document to a fixed path and sets an
environment variable that names it:

```dockerfile
COPY default-settings.toml /etc/neurogen/config.toml
ENV NEUROGEN_DEFAULT_SETTINGS=/etc/neurogen/config.toml
```

`NEUROGEN_DEFAULT_SETTINGS` is the runtime marker. The loader reads the file
only when that variable is set and points at a readable file. There is no
magic `/etc/neurogen/config.toml` fallback in the loader itself, so a user who
copies a file into an image by hand must also set the variable.

The image path is intentionally separate from any project `config.toml`. A
container does not need a project marker or a checkout to use it.

## Resolution order

The selected machine-settings document becomes:

```text
baked default
  <- project config.toml or --settings document
  <- CLI overrides
```

The project file and `--settings` keep their current precedence. When
`--settings` is present the project `config.toml` is not read. The baked
default is always the lowest layer.

Concretely:

1. Read `NEUROGEN_DEFAULT_SETTINGS` into `baked`, or use `{}` when unset.
2. If `--settings` is present, fetch it into `selected`. Use `baked` only as
   bootstrap transport for the fetch.
3. Otherwise, if a project `config.toml` exists, read it into `selected`.
4. Otherwise leave `selected` empty.
5. Deep-merge `selected` over `baked`. Tables merge recursively. Scalars and
   lists from `selected` replace the baked value.
6. Apply CLI overrides through the existing `load_env` path.
7. Build the `Env` from the merged document.

The merge must not mutate either input document. `load_env` already treats the
settings document as caller-owned.

There is no TOML null, so a runtime document cannot delete a baked key. It can
only replace the value. The docs must state this limit.

## S3 bootstrap

The settings fetch needs the baked `[source.s3]` transport before the settings
document is parsed.

Extend the config source resolver with an optional S3 bootstrap:

```python
@dataclass(frozen=True)
class S3Bootstrap:
    endpoint_url: str | None = None
    region: str | None = None
    path_style: bool = True


def resolve_config_source(
    spec: str,
    *,
    env: Env,
    s3: S3Bootstrap | None = None,
) -> ConfigSource: ...
```

`_from_s3` resolves the bootstrap transport and passes it to boto3:

```python
transport = resolve_s3_bootstrap(s3)
boto3.client(
    "s3",
    endpoint_url=transport.endpoint_url,
    region_name=transport.region,
    config=Config(s3={"addressing_style": transport.addressing_style}),
)
```

`resolve_s3_bootstrap` applies this precedence:

| Field | Highest | Then | Then | Lowest |
| --- | --- | --- | --- | --- |
| Endpoint | `AWS_ENDPOINT_URL_S3` | `AWS_ENDPOINT_URL` | baked `[source.s3].endpoint_url` | boto3 default |
| Region | `AWS_DEFAULT_REGION` | baked `[source.s3].region` | boto3 default | none |
| Addressing | baked `[source.s3].path_style` | `virtual` | none | none |

An explicit environment endpoint must win over the baked endpoint so an
operator can point an image at a different account. Because passing
`endpoint_url` to `boto3.client` overrides boto3's own environment lookup, the
bootstrap helper must read the two AWS endpoint variables itself.

The bootstrap is used only when the settings spec is `s3://`. An HTTPS,
`file://`, or `mlflow://` settings source ignores it.

Credential values still come from the AWS environment, shared config, or
instance role. The baked document may carry endpoint, region, and path style,
but not access keys or session tokens.

When no baked default is present, `_s3_client()` keeps its current behavior and
the AWS environment remains the only bootstrap. This preserves the Vast
workaround.

## Merging

Add one internal helper, for example
`neurogen.config.settings.merge_documents(base, overlay)`, with these rules:

- A table in `overlay` merges into the matching table in `base`.
- A scalar replaces the baked scalar.
- A list replaces the baked list. Lists are not concatenated.
- A table in `overlay` whose baked counterpart is not a table replaces the
  baked value.
- Unknown top-level tables are rejected by the existing settings validation
  before merge.

The helper stays standard-library only and must not import boto3, MLflow, or
Modal at module scope.

The same helper should merge source overrides if it is a clean fit, but the
existing `_deep_update` in `config/env.py` can stay until that refactor is
worth doing.

## Image export changes

### Plan

Add a value-only `DefaultSettings` record to `ImagePlan`:

```python
@dataclass(frozen=True)
class DefaultSettings:
    filename: str
    sha256: str
```

The resolved source path may live on the resolver side, but the plan must carry
only the context filename and digest. The plan must not carry the document
bytes or an absolute path into the manifest.

`ImageConfig` gains `default_settings: str | None`. `validate_image_config`
rejects an empty string and a path that is not a regular file.

### Context

`neurogen.image.context` copies the resolved document into the context as
`default-settings.toml` and records its SHA-256 in the manifest:

```json
"default_settings": {
  "filename": "default-settings.toml",
  "sha256": "<hex digest>"
}
```

The manifest must not contain the document body. The digest identifies the
exact bytes without publishing transport details.

The context wheel collision check must also reject a wheel named
`default-settings.toml`. The filename is fixed, so this is a guard against a
future naming accident, not a real wheel case.

### Dockerfile

`render_dockerfile` emits the `COPY` and `ENV` lines before the labels and
final env block. The fixed image env keys `NEUROGEN_IMAGE_FORMAT` and
`NEUROGEN_FRAMEWORK_VERSION` keep their current validation. The new
`NEUROGEN_DEFAULT_SETTINGS` value is generated by the renderer and may not be
overridden through `[image.env]`.

### .dockerignore

The fixed allowlist gains the default settings filename:

```text
!default-settings.toml
```

The file still denies everything else. No project source tree or project
`config.toml` enters the context unless the user explicitly points
`[image].default_settings` at it.

## Validation and security

The baked document is world-readable in the image. Treat it as public.

Reject these before writing the context:

- A URL with userinfo in any emitted value.
- A key whose name looks like a credential, using the existing image secret
  key rules.
- An AWS access key, secret key, or session token pattern in a value.
- A `default_settings` path that is a directory, missing, or unreadable.

Warn, but do not reject, when the document contains host-looking absolute
paths under `[models]`, `[source.local]`, or `[source.s3].staging_dir`. The
operator may have deliberately used container paths. A host path is more
likely a mistake, so the export summary should name the section.

Document that the baked document should contain transport identity, not
credentials:

```toml
[source.s3]
endpoint_url = "https://<account>.r2.cloudflarestorage.com"
region = "auto"
path_style = true
```

Credentials remain:

```console
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_SESSION_TOKEN=...
```

`AWS_ENDPOINT_URL_S3`, `AWS_ENDPOINT_URL`, and `AWS_DEFAULT_REGION` remain
supported and win over the baked bootstrap. This gives operators an escape
hatch when an image was built for the wrong account.

## Provenance

When a run uses a baked default, record:

- `config.default_source`: the image env path, or a stable marker such as
  `image:default-settings.toml`
- `config.default_sha256`: the digest from the manifest or the file read at
  runtime

The existing `config.source` and `config.sha256` tags keep describing the
runtime `--settings` or project document. A run with only baked defaults has no
runtime config source and only the default tags.

Do not put the endpoint host or any document value in a run tag beyond what
the existing config source tags already expose.

## Migration and compatibility

This is additive.

- Existing `config.toml` files and `--settings` documents keep their current
  meaning.
- Existing images have no `NEUROGEN_DEFAULT_SETTINGS` and load exactly as
  before.
- Existing tests that assert `--settings` replaces the project config still
  pass. The change is that both now sit above a baked default.
- An image built with `default_settings` but run with a complete `--settings`
  document gets the baked values for any key the runtime document omits. That
  is the feature, and the docs must say so.

The replace-not-merge test should gain a sibling test for the baked layer. Do
not change the existing project-versus-settings assertion.

## Alternatives

### Environment-only bootstrap

Set `AWS_ENDPOINT_URL_S3` and `AWS_DEFAULT_REGION` in `[image.env]` or on the
Vast instance. This works today and needs no code. It cannot carry
`[source.s3].path_style`, and it scatters transport config across env and TOML.
Keep it as the fallback, not the primary answer.

### HTTPS or MLflow settings document

Host the settings document over HTTPS or store it as an MLflow artifact. This
also avoids the S3 bootstrap. Keep both as supported sources. They do not help
when the deployment already standardizes on S3 config objects.

### Bake the project config.toml automatically

Baking `config.toml` by default would put developer data paths, local model
paths, and possibly environment-specific values into a portable image. Reject.
Require `[image].default_settings`.

### Bake only `[source.s3]`

This is enough for the bootstrap and is the smallest possible file. It is
weaker than a general default document and gives the image no baseline for
tracking, artifact URI, volumes, or models. Support a narrow file if the open
questions settle that way, but design the loader for a full document.

### Replace, not merge, at runtime

If the runtime document replaces the baked default, it loses the bootstrap
transport and cannot fetch itself. Merge is required for the S3 case.

## Open questions

1. Key name: `[image].default_settings` or `[image].settings`? Recommendation:
   `default_settings`, because the root `--settings` already means the runtime
   document and the two should not read as the same layer.

2. Opt-in or automatic? Recommendation: opt-in. Automatic baking of
   `config.toml` is too likely to leak host paths.

3. Fixed path `/etc/neurogen/config.toml` or a generated path under
   `/etc/neurogen/`? Recommendation: fixed path with the
   `NEUROGEN_DEFAULT_SETTINGS` marker. A fixed path is easier to inspect and
   document.

4. Should the loader also read `/etc/neurogen/config.toml` when the env marker
   is absent? Recommendation: no. An implicit file read is hard to audit and
   would surprise a user who copied a file into the image.

5. Merge policy for lists: replace or concatenate? Recommendation: replace.
   Concatenation makes it impossible to override a baked list deliberately.

6. Should a runtime document be able to remove a baked key? TOML has no null.
   Recommendation: no removal in this feature. Add a sentinel only if a real
   workflow needs it.

7. Should the baked default apply to a local checkout with a project
   `config.toml`? Recommendation: yes, as the lowest layer. The common local
   case has no `NEUROGEN_DEFAULT_SETTINGS`, so behavior is unchanged.

8. Should the baked default affect the Modal client before dispatch?
   Recommendation: only through the same loader. The Modal client usually runs
   outside the image and has no marker. The container still gets the resolved
   `job.env` and never re-reads the baked file.

9. Should `[image].default_settings` accept a non-project path? Recommendation:
   yes, but resolve relative paths against the project root and reject a
   missing file. An absolute path is the operator's choice.

10. Should the image manifest record the document digest? Recommendation: yes.
    It proves which defaults the image carries without exposing the body.

11. Should the bake include `[image]` in the default document?
    Recommendation: allow it for grammar consistency, but an image built from
    an image is not a normal workflow. Do not add special handling.

12. Should the S3 bootstrap read `[source.s3]` only, or any `[source.s3]`
    role overlay? Recommendation: read the base table now. The separate
    transport-identity plan can extend it when role overlays exist.

## Tests

- `load_env_for_ctx` with no runtime document and a baked default returns the
  baked values.
- A runtime `--settings` document overlays the baked document. Nested tables
  merge and scalars and lists replace.
- The project `config.toml` remains ignored when `--settings` is present.
- CLI overrides still win over baked and runtime values.
- An unset or missing `NEUROGEN_DEFAULT_SETTINGS` leaves current behavior
  unchanged.
- A malformed baked document fails with the path and the TOML error.
- `_from_s3` receives endpoint, region, and path style from the baked
  `[source.s3]` and builds a client with them. A fake boto3 factory asserts the
  arguments.
- `AWS_ENDPOINT_URL_S3`, `AWS_ENDPOINT_URL`, and `AWS_DEFAULT_REGION` win over
  the baked bootstrap.
- A non-S3 settings source ignores the S3 bootstrap.
- The existing `AWS_ENDPOINT_URL_S3` path still works when no baked default is
  present.
- Image export copies the file, adds `!default-settings.toml` to the
  `.dockerignore`, emits the `COPY` and `ENV` lines, and writes the digest to
  the manifest.
- A missing `default_settings` file, a directory, an empty path, and a
  credential-looking value fail before any context is written.
- The manifest has no document body and no absolute path.
- A run with only baked defaults records the default source and digest tags.
- CLI import weight checks stay green. Boto3 and tomllib stay lazy or
  standard-library only as appropriate.

## Docs

Update:

- `README.md` machine settings table and the image paragraph.
- `docs/image-deployment.md` with a Vast example that uses baked defaults and
  no endpoint environment variable.
- `docs/modal-runtime.md` with the resolution order and the S3 bootstrap.
- `docs/apps.md` image settings table with `default_settings` and the CLI
  override.
- `config/config.example.toml` with a commented `[image].default_settings`
  example and a warning about host paths.

## Relationship to releases

This feature changes the image context, the settings loader, and the config
source resolver. It should enter a release record after 0.15.0 unless the
current release record is reopened for it. It is independent of the bounded
cache work but shares the config lane.
