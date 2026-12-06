# Image deployment

`neurogen image export` writes a Docker build context and a manifest. Building
and pushing the image, and running it on a provider, are operator steps. The
image module stays provider-neutral: it does not talk to a provider API, it
does not create an instance, and it does not handle registry credentials.

The image holds the framework wheel, the project wheel, the experiments, and a
generated `neurogen.toml` marker. The marker carries the project package and
experiments module, so `-e <name>` resolves a project experiment without a
host checkout. The image does not hold a dataset, a checkpoint, or the project
`config.toml`, so an instance reads data through the settings document it is
given. Flags and `[image]` keys are in [apps.md#image](apps.md#image); this
page covers what happens after the context exists.

## Build and push

Build from the `context/` directory, not from the image output directory:

```console
neurogen image export
docker build -t <image> dist/images/<tag>/context
docker login <registry>
docker push <image>
```

The export parent defaults to `dist/images`, and `<tag>` is the generated or
custom tag. Pass `--output` to collect exports under a different parent.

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

## Runtime checklist

The image never carries a kernel driver. The host provides it. Confirm these
before sending an image to a provider:

| Check | What to confirm |
| --- | --- |
| Driver | The host has a GPU driver for the vendor. Provider-managed hosts usually install it; self-managed hosts do not. |
| Driver version | The driver supports the CUDA or ROCm build of the installed torch wheel. The wheel sets this requirement, not the base image. |
| User space | The pip torch wheel bundles its own CUDA or ROCm libraries. A CUDA or ROCm base image is only required when torch is installed against the base image's runtime instead. |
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
   `neurogen -e demo:train train --name vast-smoke`. A provider that cannot
   supply a command can run the same line from its start script instead,
   because a start with no command leaves the container running.

5. Start the instance with the settings document and the instance config on
   object storage. The container fetches both itself, so it needs the standard
   object-store credentials in its environment:

   ```console
   neurogen --settings s3://my-config/machine.toml \
     -e demo:train \
     train --name vast-smoke \
     --config s3://my-config/instance.py
   ```

`--settings` replaces the project `config.toml` and carries the machine
settings: `[env]`, `[source]`, `[runtime]`, `[models]`, and `[image]`.
`--config` replaces the experiment's instance config for that run. See
[modal-runtime.md](modal-runtime.md#machine-settings-and-artifacts) for the
settings forms and the credential chain.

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
- The generated tag does not encode the project version or the base image.
  Pass an exact `--tag repo:tag` when those variants need distinct tags.
- Import verification of the installed project wheel is a separate Docker smoke
  test.

Code: src/neurogen/apps/image.py, src/neurogen/image/context.py
