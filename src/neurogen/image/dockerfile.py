"""Render the ``Dockerfile`` and ``.dockerignore`` of an image build context.

The installer mirrors the project-aware Modal image: base, pinned torch,
project requirements, the neurogen wheel, local dependency wheels, and the
project source snapshot copied to ``/workspace``. The snapshot carries the
project's own marker or ``pyproject.toml``; the Dockerfile never copies a
generated marker or a project wheel. ``config.toml`` and instance configs are
part of the snapshot, never separate context files.

Import-light: the standard library and value-only plan helpers at module scope,
so rendering a context never imports the training stack or a provider SDK.
"""

from __future__ import annotations

from pathlib import Path

from neurogen.image.plan import (
    IMAGE_FORMAT,
    ImagePlan,
    cuda_build_env,
    image_env,
    image_labels,
    torch_pin,
)
from neurogen.project import PROJECT_ENV_VAR

#: The installation layers in the order the generated Dockerfile emits them.
INSTALL_ORDER: tuple[str, ...] = (
    "base_image",
    "apt_packages",
    "cuda_env",
    "torch",
    "mamba_build",
    "mamba",
    "requirements",
    "framework",
    "local_dependencies",
    "project_source",
    "labels",
    "command",
)

#: The fixed ``.dockerignore``: deny every path, then allow the context inputs.
DOCKERIGNORE: tuple[str, ...] = (
    "*",
    "!*.whl",
    "!requirements.txt",
    "!source/",
    "!source/**",
    "!.dockerignore",
    "!Dockerfile",
)

#: BuildKit cache mount for pip's download cache. The mount survives a layer
#: cache miss (changed requirements, moved base image), so a rebuild reuses the
#: wheels and archives pip already downloaded instead of fetching them again.
#: It is deliberately not part of the image layers. ``--no-cache-dir`` would
#: disable the cache and make the mount a no-op, so pip run lines never use it.
_PIP_CACHE_MOUNT = (
    "--mount=type=cache,target=/root/.cache/pip,sharing=locked"
)
#: The command prefix for every pip install layer.
_PIP_RUN = f"RUN {_PIP_CACHE_MOUNT} pip install"

#: Packages a source build of mamba-ssm/causal-conv1d needs when pip runs
#: without build isolation and therefore cannot provision its own build env.
_MAMBA_BUILD_PACKAGES: tuple[str, ...] = (
    "ninja",
    "packaging",
    "wheel",
    "setuptools",
)

#: Container directory each wheel is copied into before pip installs it.
_WHEEL_DIR = "/root/wheels"
#: Container path the requirements file is copied to.
_REQUIREMENTS_PATH = "/tmp/requirements.txt"
#: Container directory the project source snapshot is copied to.
_PROJECT_SOURCE_ROOT = "/workspace"

#: Default command. A provider start script needs a container that outlives the
#: start, and the image carries no server, so the default blocks. The count is a
#: large literal rather than ``infinity`` so a minimal base image accepts it.
DEFAULT_COMMAND: tuple[str, str] = ("sleep", "2147483647")


def _quote(value: str) -> str:
    """Return ``value`` as a double-quoted Dockerfile or shell word.

    Backslashes, double quotes, and ``$`` are escaped so both the Dockerfile
    parser and the shell see the value verbatim.
    """
    escaped = (
        value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$")
    )
    return f'"{escaped}"'


def _quote_expand(value: str) -> str:
    """Return ``value`` as a quoted Dockerfile word that keeps ``$`` expansion.

    CUDA build paths use ``$PATH`` and ``$LD_LIBRARY_PATH`` so the base image's
    loader path is preserved. Ordinary user env values keep :func:`_quote`
    because a literal dollar there is intentional.
    """
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _cuda_env_instructions(plan: ImagePlan) -> list[str]:
    """Return the build-time CUDA ``ENV`` lines for ``plan``."""
    return [
        f"ENV {key}={_quote_expand(value)}"
        for key, value in cuda_build_env(plan).items()
    ]


def _mamba_instructions(plan: ImagePlan) -> list[str]:
    """Return the native-build and mamba install lines for ``plan``."""
    if plan.mamba is None:
        return []
    lines: list[str] = []
    if plan.mamba.no_build_isolation:
        packages = " ".join(
            _quote(package) for package in _MAMBA_BUILD_PACKAGES
        )
        lines.append(f"{_PIP_RUN} {packages}")
    packages = " ".join(_quote(package) for package in plan.mamba.packages)
    options = " --no-build-isolation" if plan.mamba.no_build_isolation else ""
    lines.append(f"{_PIP_RUN}{options} {packages}")
    return lines


def _wheel_instructions(wheel: Path, *, no_deps: bool) -> list[str]:
    """Return the ``COPY`` and ``pip install`` lines for ``wheel``."""
    remote = f"{_WHEEL_DIR}/{wheel.name}"
    options = " --no-deps" if no_deps else ""
    return [
        f"COPY {_quote(wheel.name)} {_quote(remote)}",
        f"{_PIP_RUN}{options} {_quote(remote)}",
    ]


def _project_source_instructions() -> list[str]:
    """Return the source-copy, env, and workdir lines for a source plan."""
    return [
        f"COPY {_quote('source/')} {_quote(_PROJECT_SOURCE_ROOT + '/')}",
        f"ENV {PROJECT_ENV_VAR}={_quote(_PROJECT_SOURCE_ROOT)}",
        f"WORKDIR {_PROJECT_SOURCE_ROOT}",
    ]


def _framework_instructions(plan: ImagePlan) -> list[str]:
    """Return the install lines for the framework wheel or PyPI requirement."""
    if plan.framework.kind == "pypi":
        requirement = (
            plan.framework.requirement
            or f"neurogen=={plan.framework.version}"
        )
        return [f"{_PIP_RUN} {_quote(requirement)}"]
    wheel = plan.framework.wheel
    if wheel is None:
        raise ValueError(
            f"framework source {plan.framework.kind!r} has no wheel; resolve "
            "the image plan before rendering the Dockerfile"
        )
    return _wheel_instructions(Path(wheel), no_deps=False)


def render_dockerfile(plan: ImagePlan) -> str:
    """Render the image ``Dockerfile`` for ``plan``.

    The layers follow :data:`INSTALL_ORDER`. Every wheel is copied by basename
    into a container directory before pip runs. The project source snapshot is
    copied into ``/workspace``; no project wheel or generated marker is
    installed.
    """
    lines = [
        # BuildKit is needed for the pip cache mounts; ``docker build`` enables
        # it by default since Docker 23. The directive is first so the parser
        # sees it as a directive rather than an ordinary comment.
        "# syntax=docker/dockerfile:1",
        "# Generated by neurogen image export; do not edit, rebuild the context.",
        f"# image format: {IMAGE_FORMAT}",
        f"# framework version: {plan.framework.version}",
        "",
        f"FROM {plan.base_image}",
    ]

    if plan.apt_packages:
        packages = " ".join(_quote(package) for package in plan.apt_packages)
        lines.append(
            "RUN apt-get update && apt-get install -y --no-install-recommends "
            f"{packages} && rm -rf /var/lib/apt/lists/*"
        )

    lines.extend(_cuda_env_instructions(plan))

    if plan.torch is not None:
        pin = _quote(torch_pin(plan.torch))
        if plan.torch.index_url:
            lines.append(
                f"{_PIP_RUN} "
                f"{pin} --index-url {_quote(plan.torch.index_url)}"
            )
        else:
            lines.append(f"{_PIP_RUN} {pin}")

    lines.extend(_mamba_instructions(plan))

    if plan.requirements is not None:
        lines.append(
            f"COPY {_quote('requirements.txt')} {_quote(_REQUIREMENTS_PATH)}"
        )
        lines.append(
            f"{_PIP_RUN} -r "
            f"{_quote(_REQUIREMENTS_PATH)}"
        )

    lines.extend(_framework_instructions(plan))
    for wheel in plan.project.local_wheels:
        lines.extend(_wheel_instructions(Path(wheel), no_deps=True))
    lines.extend(_project_source_instructions())

    for key, value in sorted(image_labels(plan).items()):
        lines.append(f"LABEL {key}={_quote(value)}")
    for key, value in sorted({**image_env(plan), **plan.env}.items()):
        lines.append(f"ENV {key}={_quote(value)}")

    # No ENTRYPOINT, so a provider command replaces the CMD outright and runs
    # as PID 1, for example ``neurogen train --name x``. The default CMD only
    # has to outlive a start with no command. A container lives as long as PID
    # 1, so a default of ``neurogen --help`` would print usage and leave the
    # provider paying for a stopped instance.
    words = ", ".join(_quote(word) for word in DEFAULT_COMMAND)
    lines.append(f"CMD [{words}]")
    return "\n".join(lines) + "\n"


def render_dockerignore() -> str:
    """Render the fixed ``.dockerignore``: the allowlist plus a trailing newline."""
    return "\n".join(DOCKERIGNORE) + "\n"


__all__ = [
    "DEFAULT_COMMAND",
    "DOCKERIGNORE",
    "INSTALL_ORDER",
    "render_dockerfile",
    "render_dockerignore",
]
