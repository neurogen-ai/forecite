# Vast deployment

`neurogen image build` writes a Docker build context, you build and push the
image yourself, and a Vast template starts it. The image module is
provider-neutral: it does not talk to the Vast API, it does not create an
instance, and it does not handle registry credentials. Login, push, and
template setup are manual steps.

The image holds the framework wheel, the project wheel, and the experiments.
It does not hold a dataset or a checkpoint, so a Vast instance reads data
through the settings document it is given.

## Build and push

1. Write the build context. The project must be the current directory or the
   root `--project` target, and the settings document needs an `[image]`
   section. The flags below override the section values, so a section that only
   sets `base_image` and `python_version` is enough:

   ```console
   neurogen image build --output dist/app-image \
     --python 3.12 \
     --torch 2.6.0+cu124 \
     --torch-index-url https://download.pytorch.org/whl/cu124
   ```

   The command prints the image reference and the exact `docker build` line.

2. Build the image from the context. The context directory, not the output
   root, is the build argument:

   ```console
   docker build -t registry.example.com/team/demo-image:0.13.0-py3.12-torch2.6.0-cu124 dist/app-image/context
   ```

3. Push the image to a registry the Vast host can pull from. Log in first when
   the registry needs it. A private registry also needs its credentials
   configured on the Vast side, because `neurogen image build` handles none:

   ```console
   docker login registry.example.com
   docker push registry.example.com/team/demo-image:0.13.0-py3.12-torch2.6.0-cu124
   ```

4. Point the Vast template at the pushed image. The image entrypoint is
   `neurogen` with `CMD ["--help"]`, so the template command supplies the
   subcommand and its flags, for example
   `-e demo:train train --name vast-smoke`.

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
settings: `[env]`, `[source]`, `[runtime]`, `[models]`, and `[image]`. `--config`
replaces the experiment's instance config for that run. See
[modal-runtime.md](modal-runtime.md#machine-settings-and-artifacts) for the
settings forms and the credential chain.

## Host driver

The container needs an NVIDIA driver on the Vast host that supports the CUDA
version of the installed torch wheel. The builder does not inspect the base
image or the driver, so this compatibility is yours to check.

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

## Limits

- Registry login, image push, and instance creation are manual steps. There is
  no Vast API integration and no registry credential handling.
- The image carries no dataset or checkpoint.
- The generated tag does not encode the project version or the base image.
  Pass an exact `--tag repo:tag` when those variants need distinct tags.
- Import verification of the installed project wheel is a separate Docker smoke
  test.

Code: src/neurogen/apps/image.py, src/neurogen/image/context.py
