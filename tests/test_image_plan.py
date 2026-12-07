"""Tests for the provider-neutral image plan (0.13.0)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from neurogen.image.plan import (
    DEFAULT_PLATFORM,
    FRAMEWORK_VERSION_ENV,
    IMAGE_FORMAT,
    IMAGE_FORMAT_ENV,
    FrameworkSource,
    ImagePlan,
    ProjectSource,
    RequirementSource,
    TorchSpec,
    accelerator,
    check_image_secrets,
    default_repository,
    image_env,
    image_labels,
    image_reference,
    image_tag,
    torch_pin,
)
from neurogen.image.source import ProjectSnapshot

FRAMEWORK_VERSION = "0.13.0"
PROJECT_WHEEL = Path("/tmp/demo-0.1.0-py3-none-any.whl")


def _pypi_framework() -> FrameworkSource:
    return FrameworkSource(
        kind="pypi",
        version=FRAMEWORK_VERSION,
        requirement=f"neurogen=={FRAMEWORK_VERSION}",
    )


def _project() -> ProjectSource:
    return ProjectSource(
        name="demo",
        version="0.1.0",
        root=Path("/tmp/demo"),
        wheel=PROJECT_WHEEL,
    )


def _plan(**overrides: object) -> ImagePlan:
    plan = ImagePlan(
        framework=_pypi_framework(),
        project=_project(),
        python_version="3.12",
        base_image="python:3.12-slim",
        platform=DEFAULT_PLATFORM,
    )
    return dataclasses.replace(plan, **overrides) if overrides else plan


# --- construction ----------------------------------------------------------


def test_plan_keeps_the_resolved_inputs_and_is_frozen() -> None:
    plan = _plan()

    assert plan.framework.kind == "pypi"
    assert plan.framework.requirement == "neurogen==0.13.0"
    assert plan.project.name == "demo"
    assert plan.project.wheel == PROJECT_WHEEL
    assert plan.project.local_wheels == ()
    assert plan.python_version == "3.12"
    assert plan.base_image == "python:3.12-slim"
    assert plan.platform == DEFAULT_PLATFORM
    assert plan.torch is None
    assert plan.requirements is None
    assert plan.apt_packages == ()
    assert plan.env == {}
    assert plan.labels == {}

    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.python_version = "3.11"  # type: ignore[misc]


def test_project_source_defaults_to_the_wheel_mode() -> None:
    project = _project()

    assert project.mode == "wheel"
    assert project.snapshot is None


def test_project_source_can_carry_a_source_snapshot() -> None:
    snapshot = ProjectSnapshot(
        root=Path("/tmp/staged-demo"),
        digest="0" * 64,
        files=3,
        bytes=12,
        excluded=("*.pyc",),
    )

    project = dataclasses.replace(
        _project(), mode="source", snapshot=snapshot
    )

    assert project.mode == "source"
    assert project.snapshot is snapshot
    assert project.snapshot.digest == "0" * 64


def test_checkout_plan_carries_wheels_and_local_dependency_wheels() -> None:
    framework = FrameworkSource(
        kind="checkout",
        version=FRAMEWORK_VERSION,
        wheel=Path("/tmp/build/neurogen-0.13.0-py3-none-any.whl"),
    )
    project = ProjectSource(
        name="Demo_App",
        version="0.1.0",
        root=Path("/tmp/demo"),
        wheel=PROJECT_WHEEL,
        local_wheels=(Path("/tmp/build/helper-0.1.0-py3-none-any.whl"),),
    )

    plan = _plan(framework=framework, project=project)

    assert plan.framework.wheel is not None
    assert plan.project.local_wheels == (
        Path("/tmp/build/helper-0.1.0-py3-none-any.whl"),
    )


# --- torch selection -------------------------------------------------------


def test_torch_pin_names_the_torch_distribution() -> None:
    assert torch_pin(TorchSpec("2.6.0+cu124")) == "torch==2.6.0+cu124"


def test_accelerator_reads_the_torch_local_tag_first() -> None:
    torch = TorchSpec("2.6.0+rocm6.2", "https://download.pytorch.org/whl/cu124")

    assert accelerator(torch) == "rocm6.2"


def test_accelerator_falls_back_to_the_index_url_tail() -> None:
    assert (
        accelerator(TorchSpec("2.6.0", "https://download.pytorch.org/whl/cu124"))
        == "cu124"
    )
    assert (
        accelerator(TorchSpec("2.6.0", "https://download.pytorch.org/whl/rocm6.2/"))
        == "rocm6.2"
    )


def test_accelerator_ignores_an_index_url_query_and_fragment() -> None:
    # A private index can carry a token in the query; it never reaches the tag.
    assert (
        accelerator(
            TorchSpec("2.6.0", "https://idx.example/whl/cu124?token=abc#frag")
        )
        == "cu124"
    )


def test_accelerator_is_cpu_without_a_local_tag_or_index_url() -> None:
    assert accelerator(None) == "cpu"
    assert accelerator(TorchSpec("2.6.0")) == "cpu"


# --- tag generation --------------------------------------------------------


def test_tag_without_a_torch_pin_ends_at_the_python_version() -> None:
    assert image_tag(_plan()) == "0.13.0-py3.12"


def test_tag_records_a_torch_local_tag_as_the_accelerator() -> None:
    plan = _plan(
        torch=TorchSpec("2.6.0+cu124", "https://download.pytorch.org/whl/cu124")
    )

    assert image_tag(plan) == "0.13.0-py3.12-torch2.6.0-cu124"


def test_tag_records_an_index_url_accelerator() -> None:
    plan = _plan(torch=TorchSpec("2.6.0", "https://download.pytorch.org/whl/rocm6.2"))

    assert image_tag(plan) == "0.13.0-py3.12-torch2.6.0-rocm6.2"


def test_tag_records_cpu_when_the_torch_pin_has_no_accelerator() -> None:
    plan = _plan(torch=TorchSpec("2.6.0"))

    assert image_tag(plan) == "0.13.0-py3.12-torch2.6.0-cpu"


def test_default_platform_adds_no_suffix() -> None:
    plan = _plan(
        torch=TorchSpec("2.6.0+cu124", "https://download.pytorch.org/whl/cu124")
    )

    assert image_tag(plan) == "0.13.0-py3.12-torch2.6.0-cu124"


def test_non_default_platform_appends_its_architecture() -> None:
    plan = _plan(
        torch=TorchSpec("2.6.0+cu124", "https://download.pytorch.org/whl/cu124"),
        platform="linux/arm64",
    )

    assert image_tag(plan) == "0.13.0-py3.12-torch2.6.0-cu124-arm64"


def test_non_default_platform_without_torch_still_appends_the_architecture() -> None:
    assert image_tag(_plan(platform="linux/arm64")) == "0.13.0-py3.12-arm64"


# --- repository and reference ---------------------------------------------


def test_default_repository_normalises_the_project_distribution_name() -> None:
    plan = _plan(
        project=ProjectSource(
            name="Demo_App",
            version="0.1.0",
            root=Path("/tmp/demo"),
            wheel=PROJECT_WHEEL,
        )
    )

    assert default_repository(plan) == "demo-app-image"
    assert default_repository(_plan()) == "demo-image"


def test_reference_without_a_tag_uses_the_default_repository() -> None:
    assert image_reference(_plan()) == "demo-image:0.13.0-py3.12"


def test_reference_treats_a_tag_with_a_colon_as_exact() -> None:
    exact = "registry.example.com/team/demo:custom"

    assert image_reference(_plan(), exact) == exact
    assert image_reference(_plan(), "demo-image:0.13.0-py3.12") == (
        "demo-image:0.13.0-py3.12"
    )


def test_reference_prepends_a_repository_prefix() -> None:
    assert (
        image_reference(_plan(), "registry.example.com/team/demo")
        == "registry.example.com/team/demo/demo-image:0.13.0-py3.12"
    )
    assert (
        image_reference(_plan(), "registry.example.com/team/demo/")
        == "registry.example.com/team/demo/demo-image:0.13.0-py3.12"
    )


def test_a_registry_port_is_not_mistaken_for_an_exact_tag() -> None:
    assert (
        image_reference(_plan(), "registry.example.com:5000/team/demo")
        == "registry.example.com:5000/team/demo/demo-image:0.13.0-py3.12"
    )


# --- env and labels --------------------------------------------------------


def test_image_env_carries_only_the_format_and_framework_version() -> None:
    plan = _plan(env={"EXTRA": "value"})

    assert image_env(plan) == {
        IMAGE_FORMAT_ENV: "1",
        FRAMEWORK_VERSION_ENV: FRAMEWORK_VERSION,
    }
    assert IMAGE_FORMAT == "1"
    assert IMAGE_FORMAT_ENV == "NEUROGEN_IMAGE_FORMAT"
    assert FRAMEWORK_VERSION_ENV == "NEUROGEN_FRAMEWORK_VERSION"


def test_image_labels_returns_a_copy_of_the_plan_labels() -> None:
    plan = _plan(labels={"org.opencontainers.image.title": "demo"})

    labels = image_labels(plan)
    assert labels == {"org.opencontainers.image.title": "demo"}

    labels["extra"] = "value"
    assert plan.labels == {"org.opencontainers.image.title": "demo"}


# --- secret guard ----------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "GH_TOKEN",
        "client_secret",
        "DB_PASSWORD",
        "SIGNING_KEY",
        "AWS_ACCESS_KEY_ID",
    ],
)
def test_credential_shaped_env_names_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="must not carry credentials"):
        check_image_secrets(_plan(env={name: "value"}))


@pytest.mark.parametrize(
    "name",
    ["ci_token", "CLIENT_SECRET", "image_password", "signing_key", "aws_region"],
)
def test_credential_shaped_label_names_are_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="must not carry credentials"):
        check_image_secrets(_plan(labels={name: "value"}))


def test_the_credential_error_lists_every_offending_name() -> None:
    plan = _plan(env={"GH_TOKEN": "a", "OK_KEY": "b"}, labels={"AWS_KEY": "c"})

    with pytest.raises(ValueError, match=r"\['AWS_KEY', 'GH_TOKEN', 'OK_KEY'\]"):
        check_image_secrets(plan)


def test_empty_credential_shaped_values_are_allowed() -> None:
    plan = _plan(env={"GH_TOKEN": ""})

    assert check_image_secrets(plan) == (("GH_TOKEN",), ())


def test_names_that_merely_contain_a_credential_word_are_allowed() -> None:
    plan = _plan(env={"KEYSTONE": "ok", "TOPIC": "ok", "MONKEY": "ok"})

    assert check_image_secrets(plan) == (("KEYSTONE", "MONKEY", "TOPIC"), ())


def test_secret_check_returns_sorted_names_for_the_manifest() -> None:
    plan = _plan(env={"B": "1", "A": "2"}, labels={"zeta": "z", "alpha": "a"})

    assert check_image_secrets(plan) == (("A", "B"), ("alpha", "zeta"))


def test_userinfo_in_an_env_value_is_rejected() -> None:
    plan = _plan(env={"PIP_INDEX_URL": "https://user:pass@pypi.example.com/simple"})

    with pytest.raises(ValueError, match="image env key 'PIP_INDEX_URL'"):
        check_image_secrets(plan)


def test_userinfo_in_a_label_value_is_rejected() -> None:
    plan = _plan(
        labels={"org.opencontainers.image.source": "https://user:pw@example.com/x"}
    )

    with pytest.raises(ValueError, match="image label key 'org.opencontainers"):
        check_image_secrets(plan)


def test_userinfo_in_a_requirements_entry_is_rejected() -> None:
    plan = _plan(
        requirements=RequirementSource(
            kind="generated",
            entries=("pkg @ https://user:pw@example.com/pkg-1.0-py3-none-any.whl",),
        )
    )

    with pytest.raises(ValueError, match="image requirements entry"):
        check_image_secrets(plan)


def test_userinfo_in_the_torch_index_url_is_rejected() -> None:
    plan = _plan(torch=TorchSpec("2.6.0+cu124", "https://user:pw@torch.example.com/x"))

    with pytest.raises(ValueError, match="image torch_index_url"):
        check_image_secrets(plan)


def test_userinfo_in_the_base_image_is_rejected() -> None:
    plan = _plan(base_image="https://user:pass@registry.example.com/python:3.12-slim")

    with pytest.raises(ValueError, match="image base_image"):
        check_image_secrets(plan)


def test_plain_urls_and_bare_at_signs_are_not_userinfo() -> None:
    plan = _plan(
        base_image="python:3.12-slim",
        env={
            "PIP_INDEX_URL": "https://pypi.example.com/simple",
            "MAILTO": "ops@example.com",
        },
        labels={"org.opencontainers.image.source": "https://example.com/repo"},
        requirements=RequirementSource(
            kind="explicit",
            path=Path("/tmp/requirements.txt"),
            entries=("torch==2.6.0+cu124", "numpy>=1.26"),
        ),
        torch=TorchSpec("2.6.0+cu124", "https://download.pytorch.org/whl/cu124"),
    )

    assert check_image_secrets(plan) == (
        ("MAILTO", "PIP_INDEX_URL"),
        ("org.opencontainers.image.source",),
    )
