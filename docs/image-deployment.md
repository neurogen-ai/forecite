# Image deployment

`neurogen image export` writes a Docker build context and a manifest. Building
and pushing the image, and running it on a provider, are operator steps. The
image module stays provider-neutral: it does not talk to a provider API, it
does not create an instance, and it does not handle registry credentials.

The image holds the framework wheel, the local dependency wheels, and a
writable snapshot of the project tree at `/workspace`. It does not build or
install a project wheel and does not run `pip install -e`. The snapshot keeps
the project's real `neurogen.toml` or `pyproject.toml` declaration, so the CLI
discovers the project inside the container and `-e <name>` resolves a project
experiment without a host checkout. The image does not hold a dataset or a
checkpoint. Flags and `[image]` keys are in [apps.md#image](apps.md#image);
this page covers what happens after the context exists.

## Project source snapshot

`neurogen image export` copies the project tree into `context/source/`, and the
Dockerfile copies it to `/workspace/`. `/workspace` is writable, so a container
can write caches and temporary files there, but it is container-local: changes
do not reach the host and disappear when the container stops. The next export
copies the host tree again.

The snapshot is the project source of truth. It is not installed into
site-packages and there is no project wheel. At startup the CLI finds the
project declaration (`neurogen.toml` or `pyproject.toml`) in `/workspace`,
prepends the project root to `sys.path`, and imports the package directly.
`NEUROGEN_PROJECT=/workspace` and `WORKDIR /workspace` make that discovery work
even when a provider changes the working directory. The package must use the
flat layout: `<package>/__init__.py` at the project root. A `src/`-layout
package fails the export with the expected flat path in the message.

The snapshot applies default exclusions at any depth: VCS directories,
virtualenvs, Python and tool caches, build output, `dist`, logs, MLflow and
cache directories, `_neurogen_app.py`, `.env`, `.env.*`, key and certificate
files, and database files. Add patterns with `[image].exclude` or repeat
`--exclude`; the CLI list replaces the section list when supplied and the
defaults always apply. A pattern matches either the relative path or the file
name under the project root.

Because the snapshot is the project tree, it normally includes the project
`config.toml` and its instance configs. Those files are copied verbatim.
Absolute host paths in `config.toml`, such as a `[source.local]` `base_dir`,
point at the host and do not exist in the container. The local section is read
only when a local source is selected, so use a `modal:` or `s3://` dataset loc
in the container, a relative path, or pass machine settings with `--settings`
at run time instead.

## Build and push

Build from the `context/` directory, not from the image output directory:

```console
neurogen image export
docker build -t <image> dist/images/<tag>/context
docker login <registry>
docker push <image>
```

The export parent defaults to `dist/images`, and `<tag>` is the generated or
custom tag. Pass `--output` to collect exports under a different parent. The
output cannot be the project root, the working directory, or an ancestor of
the working directory.

### Build cache

The generated Dockerfile installs with BuildKit `RUN --mount=type=cache` for
pip. The mount is not part of the image layers, so the downloaded wheels and
sdists survive a layer cache miss: a changed requirements file, a moved base
image, or a changed torch pin reruns the install but reuses the downloads. Pip's
`--no-cache-dir` is deliberately not used, because it would disable the cache
and make the mount a no-op.

Keep the layer cache warm where the build runs:

- BuildKit must be enabled. It is the default since Docker 23; on older Docker
  set `DOCKER_BUILDKIT=1`.
- Do not pass `docker build --no-cache` or `--pull` for routine rebuilds. Both
  force the install layers to rerun; the pip cache mount still saves the
  downloads, but the layers are rebuilt.
- Pin the base image by digest, for example
  `python:3.12-slim@sha256:<digest>`. A tag such as `python:3.12-slim` moves
  upstream, which invalidates every layer after `FROM`.
- Cache mounts live on the builder. A fresh CI builder starts with an empty pip
  cache; use a persistent builder or BuildKit's `--cache-to`/`--cache-from`
  registry cache if CI rebuilds from scratch.

Check the architecture before pushing. `[image].platform` selects the target,
and a platform other than `linux/amd64` adds its architecture to the generated
tag. The provider host must match that architecture.

Pushing to a private registry needs credentials the command does not manage.
Log in where the image is pushed, and configure the same registry on the
provider side so the instance can pull. The generated image has no
`ENTRYPOINT`. Its default `CMD` blocks, so a start with no command stays up for
the provider's own start script. A provider command replaces that default and
runs as PID 1, so it names the program, for example
`neurogen train --name smoke`.

### CUDA and native kernels

An image that builds `mamba-ssm` or another native CUDA extension needs more
than a CUDA base image. Choose a devel base image that provides `nvcc`, CUDA
headers, and CUDA runtime libraries, and make its Python match
`[image].python_version`. `python:*-slim` has neither the toolkit nor the
development files.

Configure the native build in the optional `[image.cuda]` and `[image.mamba]`
tables, or with the matching `--cuda-*` and `--mamba-*` flags. These subtables
leave the original `[image]` keys unchanged. The exporter sets `CUDA_HOME`,
`CUDACXX`, `PATH`, and `LD_LIBRARY_PATH` before the torch layer, and installs
the configured mamba packages after torch. It adds `build-essential` and
`ninja-build` to the apt layer automatically when `[image.mamba]` is present.

Pin `causal-conv1d` and `mamba-ssm` versions and keep causal-conv1d first.
Build isolation is disabled by default so pip uses the image's torch and CUDA
rather than installing a different torch into a temporary build environment.
That keeps the compiled extension on the same ABI as the runtime image.

`[image.mamba]` with a non-CUDA torch pin, whether CPU or ROCm, is rejected at
export time. An explicit requirements file or a generated project dependency
that contains `torch` is also rejected when `[image.mamba]` is configured,
because a second torch install would break the compiled extension ABI. Keep
torch in `[image].torch_version`.

`[image.cuda].architectures` is optional. When omitted, torch chooses its
default architecture list for the installed CUDA build; set it explicitly to
cover every target GPU. A binary built only for `8.6` does not load on a `9.0`
device. A `[image.cuda]` table alone enables the CUDA environment, including
when it only sets defaults; `[image.mamba]` alone also emits the default CUDA
environment. The generated tag includes the CUDA version and an architecture
slug (`8.6` stays `8.6`, and `10.0+PTX` becomes `10.0ptx`), but pass an exact
`--tag` when the base image or other build inputs vary outside those fields.

The CUDA variables remain in the final image; `LD_LIBRARY_PATH` is needed when
the extension imports. Appending `$LD_LIBRARY_PATH` can leave a trailing empty
element when the base image leaves it unset; use a devel base that defines it,
or set a literal full path in `[image.env].LD_LIBRARY_PATH` to override the
generated value. The export command still does not build or run the image, so
verify both layers:

```console
docker build -t <image> dist/images/<tag>/context
docker run --rm <image> python -c "import mamba_ssm, causal_conv1d"
```

That import check does not need a GPU. A real kernel test still needs a GPU
runtime and a device matching the configured architectures.

## Runtime checklist

The image never carries a kernel driver. The host provides it. Confirm these
before sending an image to a provider:

| Check | What to confirm |
| --- | --- |
| Driver | The host has a GPU driver for the vendor. Provider-managed hosts usually install it; self-managed hosts do not. |
| Driver version | The driver supports the CUDA or ROCm build of the installed torch wheel. The wheel sets this requirement, not the base image. |
| User space | The pip torch wheel bundles its own CUDA or ROCm libraries. A CUDA or ROCm base image is only required when torch is installed against the base image's runtime instead. Native mamba kernels additionally need a CUDA devel image and `LD_LIBRARY_PATH` at runtime. |
| Device access | The provider passes the GPU into the container. NVIDIA uses the container toolkit and a flag such as `--gpus all` when you run Docker yourself. AMD needs `/dev/kfd` and `/dev/dri` and the `video` and `render` groups. |
| Architecture | The image architecture matches the provider host. Cross-arch images need a matching `--platform` and a tag suffix, or an exact `--tag`. |
| Storage | Data arrives at run time through the settings document or a mount. Nothing in the context supplies datasets or checkpoints. |

When the host driver is older than the torch wheel's CUDA build, the instance
fails at torch import rather than at image build. The torch wheel sets the
driver requirement; a base image does not. Rebuild with a torch build for an
older CUDA version and give its index, for example
`--torch 2.6.0+cu121 --torch-index-url https://download.pytorch.org/whl/cu121`.
That is the only lever that lowers the requirement, and it needs a rebuild
because `[image]` is fixed at context time and not at run time.

A CUDA base image supplies user space libraries for that base image's runtime.
It is the right choice when you install torch against the base image, for
example from distribution packages or conda. It does not relax the driver
requirement of a pip torch wheel, because that wheel carries its own CUDA
runtime.

For AMD hosts, the same split applies. The host needs the `amdgpu` kernel
driver, and the image needs the ROCm user space, either from a ROCm base image
or from ROCm torch wheels. Install torch from the ROCm index, for example
`--torch 2.6.0+rocm6.2 --torch-index-url https://download.pytorch.org/whl/rocm6.2`,
and pass the AMD devices through. The generated tag records `rocm6.2`.

## Vast example

1. Write the build context. The project must be the current directory or the
   root `--project` target, and the settings document needs an `[image]`
   section. Flags override the section, so a section that only sets
   `base_image` and `python_version` is enough:

   ```console
   neurogen image export \
     --python 3.12 \
     --torch 2.6.0+cu124 \
     --torch-index-url https://download.pytorch.org/whl/cu124
   ```

   The command prints the image reference and the exact `docker build` line.

2. Build the image from the context:

   ```console
   docker build -t registry.example.com/team/demo-image:0.13.0-py3.12-torch2.6.0-cu124 \
     dist/images/0.13.0-py3.12-torch2.6.0-cu124/context
   ```

3. Push the image to a registry the Vast host can pull from:

   ```console
   docker login registry.example.com
   docker push registry.example.com/team/demo-image:0.13.0-py3.12-torch2.6.0-cu124
   ```

4. Point the Vast template at the pushed image. A provider command replaces the
   image's default, so it names the program and the subcommand, for example
   `neurogen -e train train --name vast-smoke`. A provider that cannot
   supply a command can run the same line from its start script instead,
   because a start with no command leaves the container running.

5. Start the instance with the settings document and the instance config on
   object storage. The container fetches both itself. Credentials are not
   enough: an `s3://` settings or `--config` fetch gets its endpoint, region,
   and path style from the project `[source.s3]` bootstrap when the carried
   project `config.toml` provides one, or from the standard AWS endpoint/region
   variables. Set `AWS_ENDPOINT_URL` or `AWS_ENDPOINT_URL_S3` and `AWS_REGION`
   or `AWS_DEFAULT_REGION` alongside the credential variables when the snapshot
   has no S3 transport, or to override the project table. The environment wins
   over the project table, and a custom endpoint with no configured `path_style`
   is addressed path-style. Fetches use a 10 second connect timeout, a 30 second
   read timeout, and three attempts:

   ```console
   neurogen --settings s3://my-config/machine.toml \
     -e train \
     train --name vast-smoke \
     --config s3://my-config/instance.py
   ```

`--settings` replaces the project `config.toml` and carries the machine
settings: `[env]`, `[source]`, `[runtime]`, `[models]`, and `[image]`.
`--config` replaces the experiment's instance config for that run. See
[modal-runtime.md](modal-runtime.md#machine-settings-and-artifacts) for the
settings forms, the S3 bootstrap, and the credential chain.

## Other providers

A provider needs the same inputs as Vast. Its documentation should answer
these questions before you send an image:

- Where does the image reference go, such as a template field, a job spec, or
  a pod spec?
- How does the provider pass GPUs into the container, and does it need a
  device plugin or runtime class?
- Where do private registry credentials go, such as a provider secret, an
  image pull secret, or a template field?
- Who owns the host driver and which CUDA or ROCm versions do its hosts
  support?

Add a worked example for a provider only after the image has run there. The
checklist above is the part that does not change.

## Limits

- Registry login, image push, and instance creation are manual steps. There is
  no provider API integration and no registry credential handling.
- The image carries no dataset or checkpoint.
- The image carries the project source snapshot at `/workspace`, not a project
  wheel or an editable install. The package named in the project marker is
  checked at export time; it must use the flat `<package>/__init__.py` layout.
  Running an experiment remains a separate Docker smoke test.
- The generated tag does not encode the project version or the base image.
  Pass an exact `--tag repo:tag` when those variants need distinct tags.
- Import verification of the snapshot is a separate Docker smoke test.
- CUDA/mamba builds require a devel base image. `[image.cuda].architectures`
  is optional; when omitted torch chooses the default architecture list. The
  exporter does not install the toolkit or prove the compiled extension
  imports.

Code: src/neurogen/apps/image.py, src/neurogen/image/context.py
