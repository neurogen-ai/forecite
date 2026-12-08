"""Tests for the generated image Dockerfile and .dockerignore (0.13.0).

The Dockerfile pins the install order: base, apt packages, pinned torch,
project requirements, the framework wheel or PyPI requirement, local
dependency wheels, the project source snapshot, labels, env, and the command.
The tests also pin what must never appear: a generated project marker, a
project wheel, project build files, host absolute paths, and credential-shaped
env entries.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from neurogen.image.dockerfile import (
    DOCKERIGNORE,
    INSTALL_ORDER,
    render_dockerfile,
    render_dockerignore,
)
from neurogen.image.plan import (
    IMAGE_FORMAT,
    FrameworkSource,
    ImagePlan,
    ProjectSource,
    RequirementSource,
    TorchSpec,
    check_image_secrets,
)
from neurogen.image.source import ProjectSnapshot

FRAMEWORK_VERSION = "0.13.0"
FRAMEWORK_WHEEL = Path("/tmp/build/neurogen-0.13.0-py3-none-any.whl")
PROJECT_ROOT = Path("/tmp/projects/demo")
DEPENDENCY_WHEEL = Path("/tmp/build/demo_utils-0.2.0-py3-none-any.whl")
TORCH = TorchSpec("2.6.0+cu124", "https://download.pytorch.org/whl/cu124")

#: The command line every Dockerfile ends with. There is no ``ENTRYPOINT``, so
#: a provider command replaces this default and runs as PID 1, and a start with
#: no command idles instead of printing usage and exiting.
COMMAND = 'CMD ["sleep", "2147483647"]'


def _pypi_framework() -> FrameworkSource:
    return FrameworkSource(
        kind="pypi",
        version=FRAMEWORK_VERSION,
        requirement=f"neurogen=={FRAMEWORK_VERSION}",
    )


def _checkout_framework() -> FrameworkSource:
    return FrameworkSource(
        kind="checkout",
        version=FRAMEWORK_VERSION,
        wheel=FRAMEWORK_WHEEL,
    )


def _project(local_wheels: tuple[Path, ...] = ()) -> ProjectSource:
    return ProjectSource(
        name="demo",
        version="0.1.0",
        root=PROJECT_ROOT,
        local_wheels=local_wheels,
        snapshot=ProjectSnapshot(
            root=Path("/tmp/snapshot"),
            digest="0" * 64,
            files=3,
            bytes=42,
            excluded=("build", "dist"),
        ),
        mode="source",
        package="demo",
        experiments="demo.experiments",
    )


def _plan(**overrides: object) -> ImagePlan:
    plan = ImagePlan(
        framework=_pypi_framework(),
        project=_project(),
        python_version="3.12",
        base_image="python:3.12-slim",
        platform="linux/amd64",
    )
    return dataclasses.replace(plan, **overrides) if overrides else plan


def _instructions(dockerfile: str) -> list[str]:
    return [
        line
        for line in dockerfile.splitlines()
        if line and not line.startswith("#")
    ]


# --- install order ---------------------------------------------------------


def test_install_order_names_every_layer_in_sequence() -> None:
    assert INSTALL_ORDER == (
        "base_image",
        "apt_packages",
        "torch",
        "requirements",
        "framework",
        "local_dependencies",
        "project_source",
        "labels",
        "command",
    )


def test_full_dockerfile_emits_the_install_order() -> None:
    plan = _plan(
        framework=_checkout_framework(),
        project=_project(local_wheels=(DEPENDENCY_WHEEL,)),
        requirements=RequirementSource(
            kind="generated", entries=("requests==2.32.3",)
        ),
        torch=TORCH,
        apt_packages=("libgl1", "libglib2.0-0"),
        env={"EXTRA": "value"},
        labels={"org.opencontainers.image.title": "demo"},
    )

    assert _instructions(render_dockerfile(plan)) == [
        "FROM python:3.12-slim",
        (
            "RUN apt-get update && apt-get install -y --no-install-recommends "
            '"libgl1" "libglib2.0-0" && rm -rf /var/lib/apt/lists/*'
        ),
        (
            'RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip install "torch==2.6.0+cu124" '
            '--index-url "https://download.pytorch.org/whl/cu124"'
        ),
        'COPY "requirements.txt" "/tmp/requirements.txt"',
        'RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip install -r "/tmp/requirements.txt"',
        (
            'COPY "neurogen-0.13.0-py3-none-any.whl" '
            '"/root/wheels/neurogen-0.13.0-py3-none-any.whl"'
        ),
        (
            'RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip install '
            '"/root/wheels/neurogen-0.13.0-py3-none-any.whl"'
        ),
        (
            'COPY "demo_utils-0.2.0-py3-none-any.whl" '
            '"/root/wheels/demo_utils-0.2.0-py3-none-any.whl"'
        ),
        (
            "RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip install --no-deps "
            '"/root/wheels/demo_utils-0.2.0-py3-none-any.whl"'
        ),
        'COPY "source/" "/workspace/"',
        'ENV NEUROGEN_PROJECT="/workspace"',
        "WORKDIR /workspace",
        'LABEL org.opencontainers.image.title="demo"',
        'ENV EXTRA="value"',
        'ENV NEUROGEN_FRAMEWORK_VERSION="0.13.0"',
        'ENV NEUROGEN_IMAGE_FORMAT="1"',
        COMMAND,
    ]


def test_minimal_dockerfile_installs_the_pypi_framework_and_source() -> None:
    assert _instructions(render_dockerfile(_plan())) == [
        "FROM python:3.12-slim",
        'RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip install "neurogen==0.13.0"',
        'COPY "source/" "/workspace/"',
        'ENV NEUROGEN_PROJECT="/workspace"',
        "WORKDIR /workspace",
        'ENV NEUROGEN_FRAMEWORK_VERSION="0.13.0"',
        'ENV NEUROGEN_IMAGE_FORMAT="1"',
        COMMAND,
    ]


def test_a_source_plan_installs_local_wheels_before_the_source_copy() -> None:
    project = _project(local_wheels=(DEPENDENCY_WHEEL,))

    instructions = _instructions(render_dockerfile(_plan(project=project)))

    local_install = instructions.index(
        "RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip install --no-deps "
        '"/root/wheels/demo_utils-0.2.0-py3-none-any.whl"'
    )
    assert local_install < instructions.index('COPY "source/" "/workspace/"')


def test_a_source_dockerfile_has_no_generated_marker_project_wheel_or_host_paths() -> None:
    dockerfile = render_dockerfile(_plan())

    assert 'COPY "source/" "/workspace/"' in dockerfile
    assert 'COPY "neurogen.toml"' not in dockerfile
    assert "pyproject.toml" not in dockerfile
    assert "config.toml" not in dockerfile
    assert str(PROJECT_ROOT) not in dockerfile
    assert "demo-0.1.0-py3-none-any.whl" not in dockerfile
    assert 'ENV NEUROGEN_PROJECT="/workspace"' in dockerfile
    assert "WORKDIR /workspace" in dockerfile


def test_layers_without_a_source_are_omitted() -> None:
    dockerfile = render_dockerfile(_plan())

    assert "apt-get install" not in dockerfile
    assert "torch==" not in dockerfile
    assert "requirements.txt" not in dockerfile
    assert "--no-deps" not in dockerfile


def test_torch_without_an_index_url_has_no_index_flag() -> None:
    dockerfile = render_dockerfile(_plan(torch=TorchSpec("2.6.0")))

    assert 'RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip install "torch==2.6.0"' in _instructions(
        dockerfile
    )
    assert "--index-url" not in dockerfile


def test_the_framework_wheel_installs_with_dependencies() -> None:
    dockerfile = render_dockerfile(_plan(framework=_checkout_framework()))
    framework_install = [
        line
        for line in _instructions(dockerfile)
        if "neurogen-0.13.0-py3-none-any.whl" in line and line.startswith("RUN")
    ]

    assert framework_install == [
        'RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip install "/root/wheels/neurogen-0.13.0-py3-none-any.whl"'
    ]


def test_env_and_labels_are_sorted_by_key() -> None:
    plan = _plan(env={"ZED": "z", "ALPHA": "a"}, labels={"z": "1", "a": "2"})

    assert _instructions(render_dockerfile(plan))[-10:] == [
        'COPY "source/" "/workspace/"',
        'ENV NEUROGEN_PROJECT="/workspace"',
        "WORKDIR /workspace",
        'LABEL a="2"',
        'LABEL z="1"',
        'ENV ALPHA="a"',
        'ENV NEUROGEN_FRAMEWORK_VERSION="0.13.0"',
        'ENV NEUROGEN_IMAGE_FORMAT="1"',
        'ENV ZED="z"',
        COMMAND,
    ]


def test_the_default_command_never_exits_on_an_argumentless_start() -> None:
    dockerfile = render_dockerfile(_plan())

    assert "ENTRYPOINT" not in dockerfile
    assert dockerfile.splitlines()[-1] == COMMAND


def test_values_are_quoted_and_backslash_escaped() -> None:
    plan = _plan(env={"GREETING": 'say "hi" \\ $HOME'})

    assert 'ENV GREETING="say \\"hi\\" \\\\ \\$HOME"' in _instructions(
        render_dockerfile(plan)
    )


def test_requirements_source_adds_the_copy_and_install_lines() -> None:
    plan = _plan(
        requirements=RequirementSource(
            kind="explicit",
            path=Path("/tmp/requirements.txt"),
            entries=("requests==2.32.3",),
        )
    )

    assert _instructions(render_dockerfile(plan))[1:3] == [
        'COPY "requirements.txt" "/tmp/requirements.txt"',
        'RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked pip install -r "/tmp/requirements.txt"',
    ]


# --- header ----------------------------------------------------------------


def test_header_records_the_format_and_framework_version() -> None:
    header = [
        line
        for line in render_dockerfile(_plan()).splitlines()
        if line.startswith("#")
    ]

    assert f"# image format: {IMAGE_FORMAT}" in header
    assert f"# framework version: {FRAMEWORK_VERSION}" in header
    assert header[0] == "# syntax=docker/dockerfile:1"
    assert header[1].startswith("# Generated by neurogen image export")


def test_pip_layers_use_a_cache_mount_and_never_no_cache_dir() -> None:
    plan = _plan(
        framework=_checkout_framework(),
        requirements=RequirementSource(
            kind="generated", entries=("requests==2.32.3",)
        ),
        torch=TORCH,
        project=_project(local_wheels=(DEPENDENCY_WHEEL,)),
    )
    dockerfile = render_dockerfile(plan)
    pip_lines = [
        line for line in _instructions(dockerfile) if "pip install" in line
    ]

    assert pip_lines
    for line in pip_lines:
        assert line.startswith(
            "RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked "
        )
    assert "--no-cache-dir" not in dockerfile


# --- secrets ---------------------------------------------------------------


def test_env_values_render_only_after_the_secret_guard_accepts_them() -> None:
    plan = _plan(env={"LOG_LEVEL": "debug"})

    assert check_image_secrets(plan) == (("LOG_LEVEL",), ())
    assert 'ENV LOG_LEVEL="debug"' in _instructions(render_dockerfile(plan))


def test_a_credential_shaped_env_value_is_rejected_before_rendering() -> None:
    plan = _plan(env={"GH_TOKEN": "ghp_hidden_value"})

    with pytest.raises(ValueError, match="GH_TOKEN"):
        check_image_secrets(plan)


def test_a_credential_value_does_not_leak_through_a_label() -> None:
    plan = _plan(labels={"AWS_SECRET_ACCESS_KEY": "aws_hidden_value"})

    with pytest.raises(ValueError, match="must not carry credentials"):
        check_image_secrets(plan)


# --- missing plan inputs ---------------------------------------------------


def test_a_plan_without_a_framework_wheel_is_rejected() -> None:
    framework = FrameworkSource(kind="checkout", version=FRAMEWORK_VERSION)

    with pytest.raises(ValueError, match="has no wheel"):
        render_dockerfile(_plan(framework=framework))


# --- .dockerignore ---------------------------------------------------------


def test_dockerignore_lines_are_fixed_and_ordered() -> None:
    assert DOCKERIGNORE == (
        "*",
        "!*.whl",
        "!requirements.txt",
        "!source/",
        "!source/**",
        "!.dockerignore",
        "!Dockerfile",
    )


def test_render_dockerignore_is_exact() -> None:
    assert (
        render_dockerignore()
        == "*\n!*.whl\n!requirements.txt\n!source/\n!source/**\n!.dockerignore\n!Dockerfile\n"
    )
