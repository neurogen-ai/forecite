"""Tests for the typed ``[image]`` machine-settings section (0.13.0)."""

from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path

import pytest

from neurogen.image.plan import (
    DEFAULT_PLATFORM,
    ImageConfig,
    image_config_from_section,
    validate_image_config,
)

CONFIG_EXAMPLE = (
    Path(__file__).resolve().parents[1] / "config" / "config.example.toml"
)

MINIMAL = {"base_image": "python:3.12-slim", "python_version": "3.12"}

FULL = {
    "base_image": "python:3.12-slim",
    "python_version": "3.12",
    "platform": "linux/arm64",
    "torch_version": "2.6.0+cu124",
    "torch_index_url": "https://download.pytorch.org/whl/cu124",
    "apt_packages": ["ffmpeg", "git"],
    "requirements": "requirements.txt",
    "exclude": ["data", "*.csv"],
    "env": {"NEUROGEN_DEBUG": "0"},
    "labels": {"org.opencontainers.image.title": "demo"},
}


def test_minimal_section_uses_the_documented_defaults() -> None:
    config = image_config_from_section(dict(MINIMAL))

    assert config.base_image == "python:3.12-slim"
    assert config.python_version == "3.12"
    assert config.platform == DEFAULT_PLATFORM
    assert config.torch_version is None
    assert config.torch_index_url is None
    assert config.apt_packages == ()
    assert config.requirements is None
    assert config.exclude == ()
    assert config.env == {}
    assert config.labels == {}


def test_full_section_is_parsed() -> None:
    config = image_config_from_section(dict(FULL))

    assert config == ImageConfig(
        base_image="python:3.12-slim",
        python_version="3.12",
        platform="linux/arm64",
        torch_version="2.6.0+cu124",
        torch_index_url="https://download.pytorch.org/whl/cu124",
        apt_packages=("ffmpeg", "git"),
        requirements="requirements.txt",
        exclude=("data", "*.csv"),
        env={"NEUROGEN_DEBUG": "0"},
        labels={"org.opencontainers.image.title": "demo"},
    )


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ValueError, match=r"Unknown keys in \[image\]: \['bogus'\]"):
        image_config_from_section({**MINIMAL, "bogus": 1})


def test_missing_section_names_the_section() -> None:
    with pytest.raises(ValueError, match=r"requires an \[image\] section"):
        image_config_from_section({})


def test_non_table_section_names_the_section() -> None:
    with pytest.raises(ValueError, match=r"requires an \[image\] section"):
        image_config_from_section("base_image = 'python:3.12-slim'")  # type: ignore[arg-type]


def test_missing_base_image_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"\[image\].base_image must be a non-empty"):
        image_config_from_section({"python_version": "3.12"})


def test_empty_base_image_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"\[image\].base_image must be a non-empty"):
        image_config_from_section({**MINIMAL, "base_image": ""})


@pytest.mark.parametrize("version", ["py3.12", "3", "3.12.1", "three.twelve", "", "3.12\n", "٣.١٢"])
def test_bad_python_version_is_rejected(version: str) -> None:
    with pytest.raises(
        ValueError, match=r"\[image\].python_version must look like '3.12'"
    ):
        image_config_from_section({**MINIMAL, "python_version": version})


def test_missing_python_version_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"\[image\].python_version"):
        image_config_from_section({"base_image": "python:3.12-slim"})


def test_torch_local_tag_without_an_index_url_points_at_the_key() -> None:
    with pytest.raises(ValueError, match=r"\[image\].torch_index_url"):
        image_config_from_section({**MINIMAL, "torch_version": "2.6.0+cu124"})


def test_torch_pypi_version_needs_no_index_url() -> None:
    config = image_config_from_section({**MINIMAL, "torch_version": "2.6.0"})

    assert config.torch_version == "2.6.0"
    assert config.torch_index_url is None


def test_empty_torch_version_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"\[image\].torch_version"):
        image_config_from_section({**MINIMAL, "torch_version": ""})


def test_non_string_torch_index_url_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"\[image\].torch_index_url"):
        image_config_from_section({**MINIMAL, "torch_index_url": 124})


def test_empty_platform_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"\[image\].platform"):
        image_config_from_section({**MINIMAL, "platform": ""})


def test_empty_requirements_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"\[image\].requirements"):
        image_config_from_section({**MINIMAL, "requirements": ""})


def test_non_list_apt_packages_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"\[image\].apt_packages"):
        image_config_from_section({**MINIMAL, "apt_packages": "ffmpeg"})


def test_apt_packages_must_hold_strings() -> None:
    with pytest.raises(ValueError, match=r"\[image\].apt_packages"):
        image_config_from_section({**MINIMAL, "apt_packages": ["ffmpeg", 3]})


def test_non_list_exclude_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"\[image\].exclude must be a list"):
        image_config_from_section({**MINIMAL, "exclude": "data"})


@pytest.mark.parametrize("exclude", [["data", 3], [""]])
def test_exclude_must_hold_non_empty_patterns(exclude: list[object]) -> None:
    with pytest.raises(ValueError, match=r"\[image\].exclude must be a list"):
        image_config_from_section({**MINIMAL, "exclude": exclude})


def test_validate_image_config_checks_exclude() -> None:
    config = ImageConfig(
        base_image="python:3.12-slim", python_version="3.12", exclude=("data",)
    )

    validate_image_config(config)

    with pytest.raises(ValueError, match=r"\[image\].exclude"):
        validate_image_config(dataclasses.replace(config, exclude=("",)))


@pytest.mark.parametrize("name", ["env", "labels"])
def test_env_and_labels_must_be_tables(name: str) -> None:
    with pytest.raises(ValueError, match=rf"\[image\].{name} must be a table"):
        image_config_from_section({**MINIMAL, name: "NOPE"})


@pytest.mark.parametrize("name", ["env", "labels"])
def test_env_and_labels_must_map_strings_to_strings(name: str) -> None:
    with pytest.raises(ValueError, match=rf"\[image\].{name} values must be strings"):
        image_config_from_section({**MINIMAL, name: {"KEY": 1}})


@pytest.mark.parametrize("name", ["env", "labels"])
def test_an_unquoted_dotted_key_explains_the_quoting_fix(name: str) -> None:
    dotted = {"org": {"opencontainers": {"image": {"source": "x"}}}}

    with pytest.raises(ValueError, match="quoted"):
        image_config_from_section({**MINIMAL, name: dotted})


def test_a_quoted_dotted_label_key_is_one_key() -> None:
    document = tomllib.loads(
        '[image]\nbase_image = "python:3.12-slim"\npython_version = "3.12"\n'
        '[image.labels]\n"org.opencontainers.image.source" = "https://x.invalid"\n'
    )

    config = image_config_from_section(document["image"])

    assert config.labels == {"org.opencontainers.image.source": "https://x.invalid"}


def test_an_empty_env_key_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"\[image\].env keys must be quoted"):
        image_config_from_section({**MINIMAL, "env": {"": "1"}})


def test_a_cli_style_config_can_be_built_for_every_documented_key() -> None:
    config = ImageConfig(
        base_image="python:3.12-slim",
        python_version="3.12",
        platform="linux/arm64",
        torch_version="2.6.0+cu124",
        torch_index_url="https://download.pytorch.org/whl/cu124",
        apt_packages=("ffmpeg",),
        requirements="requirements.txt",
        env={"NEUROGEN_DEBUG": "0"},
        labels={"org.opencontainers.image.title": "demo"},
    )

    overridden = dataclasses.replace(
        config,
        python_version="3.11",
        base_image="nvidia/cuda:12.4.1-runtime-ubuntu22.04",
        torch_version=None,
        torch_index_url=None,
        apt_packages=(),
        env={**config.env, "EXTRA": "1"},
    )

    assert config.python_version == "3.12"
    assert overridden.python_version == "3.11"
    assert overridden.base_image.startswith("nvidia/cuda")
    assert overridden.torch_version is None
    assert overridden.env == {"NEUROGEN_DEBUG": "0", "EXTRA": "1"}


def test_the_example_config_image_section_is_accepted() -> None:
    document = tomllib.loads(CONFIG_EXAMPLE.read_text(encoding="utf-8"))

    config = image_config_from_section(document["image"])

    assert config.base_image == "python:3.12-slim"
    assert config.python_version == "3.12"
    assert config.platform == DEFAULT_PLATFORM
    assert config.torch_version == "2.6.0+cu124"
    assert config.torch_index_url == "https://download.pytorch.org/whl/cu124"
    assert config.apt_packages == ("git",)
    assert config.requirements is None
    assert "org.opencontainers.image.source" in config.labels


def test_image_config_is_frozen() -> None:
    config = image_config_from_section(dict(MINIMAL))

    with pytest.raises(dataclasses.FrozenInstanceError):
        config.python_version = "3.11"  # type: ignore[misc]
