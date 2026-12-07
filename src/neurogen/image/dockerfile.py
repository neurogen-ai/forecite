"""Render the ``Dockerfile`` and ``.dockerignore`` of an image build context.

The installer mirrors the project-aware Modal image: base, pinned torch,
project requirements, the neurogen wheel, local dependency wheels, and the
project itself. A source-mode project copies its snapshot to ``/workspace``;
a wheel-mode plan keeps the older project wheel and generated marker path.
``pyproject.toml``, ``config.toml``, and instance configs never appear as
separate context files.

Import-light: the standard library and value-only plan helpers at module scope,
so rendering a context never imports the training stack or a provider SDK.
"""

from __future__ import annotations

from pathlib import Path

from neurogen.image.plan import (
    IMAGE_FORMAT,
    PROJECT_MARKER_NAME,
    ImagePlan,
    image_env,
    image_labels,
    torch_pin,
)
from neurogen.project import PROJECT_ENV_VAR

#: The installation layers in the order the generated Dockerfile emits them.
INSTALL_ORDER: tuple[str, ...] = (
    "base_image",
    "apt_packages",
    "torch",
    "requirements",
    "framework",
    "local_dependencies",
    "project_source",
    "project",
    "project_marker",
    "labels",
    "command",
)

#: The fixed ``.dockerignore``: deny every path, then allow the context inputs.
DOCKERIGNORE: tuple[str, ...] = (
    "*",
    "!*.whl",
    "!requirements.txt",
    "!neurogen.toml",
    "!source/",
    "!source/**",
    "!.dockerignore",
    "!Dockerfile",
)

#: Container directory each wheel is copied into before pip installs it.
_WHEEL_DIR = "/root/wheels"
#: Container path the requirements file is copied to.
_REQUIREMENTS_PATH = "/tmp/requirements.txt"
#: Container directory that holds the generated project marker. It is the
#: working directory, so upward project discovery resolves the installed wheel.
_PROJECT_ROOT = "/root"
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


def _wheel_instructions(wheel: Path, *, no_deps: bool) -> list[str]:
    """Return the ``COPY`` and ``pip install`` lines for ``wheel``."""
    remote = f"{_WHEEL_DIR}/{wheel.name}"
    options = " --no-deps" if no_deps else ""
    return [
        f"COPY {_quote(wheel.name)} {_quote(remote)}",
        f"RUN pip install --no-cache-dir{options} {_quote(remote)}",
    ]


def _project_wheel(plan: ImagePlan) -> Path:
    wheel = plan.project.wheel
    if wheel is None:
        raise ValueError(
            f"project {plan.project.name!r} has no wheel; resolve the image "
            "plan before rendering the Dockerfile"
        )
    return Path(wheel)


def _project_source_instructions() -> list[str]:
    """Return the source-copy, env, and workdir lines for a source plan."""
    return [
        f"COPY {_quote('source/')} {_quote(_PROJECT_SOURCE_ROOT + '/')}",
        f"ENV {PROJECT_ENV_VAR}={_quote(_PROJECT_SOURCE_ROOT)}",
        f"WORKDIR {_PROJECT_SOURCE_ROOT}",
    ]


def _project_marker_instructions(plan: ImagePlan) -> list[str]:
    """Return the marker ``COPY`` and ``WORKDIR`` lines for a project plan."""
    if not plan.project.package:
        return []
    remote = f"{_PROJECT_ROOT}/{PROJECT_MARKER_NAME}"
    return [
        f"COPY {_quote(PROJECT_MARKER_NAME)} {_quote(remote)}",
        f"ENV {PROJECT_ENV_VAR}={_quote(remote)}",
        f"WORKDIR {_PROJECT_ROOT}",
    ]


def _framework_instructions(plan: ImagePlan) -> list[str]:
    """Return the install lines for the framework wheel or PyPI requirement."""
    if plan.framework.kind == "pypi":
        requirement = (
            plan.framework.requirement
            or f"neurogen=={plan.framework.version}"
        )
        return [f"RUN pip install --no-cache-dir {_quote(requirement)}"]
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
    into a container directory before pip runs. A source-mode project copies
    the snapshot into ``/workspace`` instead of installing a project wheel, and
    a wheel-mode project installs its wheel and the generated marker.
    """
    lines = [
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

    if plan.torch is not None:
        pin = _quote(torch_pin(plan.torch))
        if plan.torch.index_url:
            lines.append(
                "RUN pip install --no-cache-dir "
                f"{pin} --index-url {_quote(plan.torch.index_url)}"
            )
        else:
            lines.append(f"RUN pip install --no-cache-dir {pin}")

    if plan.requirements is not None:
        lines.append(
            f"COPY {_quote('requirements.txt')} {_quote(_REQUIREMENTS_PATH)}"
        )
        lines.append(
            "RUN pip install --no-cache-dir -r "
            f"{_quote(_REQUIREMENTS_PATH)}"
        )

    lines.extend(_framework_instructions(plan))
    for wheel in plan.project.local_wheels:
        lines.extend(_wheel_instructions(Path(wheel), no_deps=True))
    if plan.project.mode == "source":
        lines.extend(_project_source_instructions())
    else:
        lines.extend(_wheel_instructions(_project_wheel(plan), no_deps=True))
        lines.extend(_project_marker_instructions(plan))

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
