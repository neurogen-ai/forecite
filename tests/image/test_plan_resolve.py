"""Image config, plan, and resolver: one plan built from a project + overrides.

The public surface is ``image_config_from_section``/``validate_image_config``
(the typed ``[image]`` table), the value helpers in ``neurogen.image.plan``,
and ``resolve_image_plan``. Every resolver case builds a real project under
``tmp_path`` and crosses the wheel-build boundary through fakes.
"""

from __future__ import annotations

import dataclasses
import inspect
import logging
import tomllib
import zipfile
from pathlib import Path

import pytest

from neurogen import __version__
from neurogen.image import build as build_mod
from neurogen.image import resolve as resolve_mod
from neurogen.image.context import CONTEXT_DIR, write_image_context
from neurogen.image.dockerfile import render_dockerfile
from neurogen.image.plan import (
    DEFAULT_PLATFORM,
    FRAMEWORK_VERSION_ENV,
    IMAGE_FORMAT,
    IMAGE_FORMAT_ENV,
    CudaSpec,
    FrameworkSource,
    ImageConfig,
    ImagePlan,
    MambaSpec,
    ProjectSource,
    RequirementSource,
    TorchSpec,
    accelerator,
    check_image_secrets,
    cuda_build_env,
    default_repository,
    image_config_from_section,
    image_env,
    image_labels,
    image_reference,
    image_tag,
    torch_pin,
    validate_image_config,
)
from neurogen.image.resolve import resolve_image_plan
from neurogen.image.source import ProjectSnapshot
from neurogen.project import Project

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
    "cuda": {
        "version": "12.4",
        "home": "/usr/local/cuda-12.4",
        "architectures": ["8.6", "10.0+PTX"],
        "max_jobs": 4,
    },
    "mamba": {
        "packages": ["causal-conv1d==1.4.0", "mamba-ssm==2.2.4"],
        "no_build_isolation": True,
    },
    "env": {"NEUROGEN_DEBUG": "0"},
    "labels": {"org.opencontainers.image.title": "demo"},
}

FRAMEWORK_VERSION = "0.13.0"
PROJECT_WHEEL = Path("/tmp/demo-0.1.0-py3-none-any.whl")

MISSING_PROJECT = (
    "neurogen image export requires a project. Run it inside a project (one "
    "with neurogen.toml or a [tool.neurogen] pyproject table), or pass the "
    "root --project option."
)


class TestImageConfig:
    def test_minimal_section_uses_the_documented_defaults(self) -> None:
        config = image_config_from_section(dict(MINIMAL))

        assert config.base_image == "python:3.12-slim"
        assert config.python_version == "3.12"
        assert config.platform == DEFAULT_PLATFORM
        assert config.torch_version is None
        assert config.torch_index_url is None
        assert config.apt_packages == ()
        assert config.requirements is None
        assert config.exclude == ()
        assert config.cuda is None
        assert config.mamba is None
        assert config.env == {}
        assert config.labels == {}

    def test_full_section_is_parsed(self) -> None:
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
            cuda=CudaSpec(
                version="12.4",
                home="/usr/local/cuda-12.4",
                architectures=("8.6", "10.0+PTX"),
                max_jobs=4,
            ),
            mamba=MambaSpec(
                packages=("causal-conv1d==1.4.0", "mamba-ssm==2.2.4"),
                no_build_isolation=True,
            ),
            env={"NEUROGEN_DEBUG": "0"},
            labels={"org.opencontainers.image.title": "demo"},
        )

    def test_a_nested_toml_section_is_accepted(self) -> None:
        document = tomllib.loads(
            '[image]\n'
            'base_image = "python:3.12-slim"\n'
            'python_version = "3.12"\n'
            'torch_version = "2.6.0+cu124"\n'
            'torch_index_url = "https://download.pytorch.org/whl/cu124"\n'
            '[image.cuda]\n'
            'version = "12.4"\n'
            'home = "/usr/local/cuda-12.4"\n'
            'architectures = ["8.6", "10.0+PTX"]\n'
            'max_jobs = 4\n'
            '[image.mamba]\n'
            'packages = ["causal-conv1d==1.4.0", "mamba-ssm==2.2.4"]\n'
            '[image.labels]\n'
            '"org.opencontainers.image.source" = "https://x.invalid"\n'
        )

        config = image_config_from_section(document["image"])

        assert config.base_image == "python:3.12-slim"
        assert config.python_version == "3.12"
        assert config.platform == DEFAULT_PLATFORM
        assert config.torch_version == "2.6.0+cu124"
        assert config.torch_index_url == "https://download.pytorch.org/whl/cu124"
        assert config.apt_packages == ()
        assert config.requirements is None
        assert config.cuda == CudaSpec(
            version="12.4",
            home="/usr/local/cuda-12.4",
            architectures=("8.6", "10.0+PTX"),
            max_jobs=4,
        )
        assert config.mamba == MambaSpec(
            packages=("causal-conv1d==1.4.0", "mamba-ssm==2.2.4"),
        )
        assert config.labels == {
            "org.opencontainers.image.source": "https://x.invalid"
        }

    def test_cuda_table_defaults_are_applied(self) -> None:
        config = image_config_from_section(
            {**MINIMAL, "cuda": {"version": "12.4"}}
        )

        assert config.cuda == CudaSpec(version="12.4")

    def test_an_empty_cuda_table_uses_the_default_spec(self) -> None:
        config = image_config_from_section({**MINIMAL, "cuda": {}})

        assert config.cuda == CudaSpec()

    def test_mamba_table_defaults_to_no_build_isolation(self) -> None:
        config = image_config_from_section(
            {
                **MINIMAL,
                "mamba": {"packages": ["mamba-ssm==2.2.4"]},
            }
        )

        assert config.mamba == MambaSpec(packages=("mamba-ssm==2.2.4",))
        assert config.mamba.no_build_isolation is True

    def test_a_quoted_dotted_label_key_is_one_key(self) -> None:
        document = tomllib.loads(
            '[image]\nbase_image = "python:3.12-slim"\npython_version = "3.12"\n'
            '[image.labels]\n"org.opencontainers.image.source" = "https://x.invalid"\n'
        )

        config = image_config_from_section(document["image"])

        assert config.labels == {
            "org.opencontainers.image.source": "https://x.invalid"
        }

    @pytest.mark.parametrize(
        ("raw", "pattern"),
        [
            pytest.param({}, r"requires an \[image\] section", id="empty"),
            pytest.param(
                "base_image = 'python:3.12-slim'",
                r"requires an \[image\] section",
                id="not-a-table",
            ),
            pytest.param(
                {**MINIMAL, "bogus": 1},
                r"Unknown keys in \[image\]: \['bogus'\]",
                id="unknown-key",
            ),
        ],
    )
    def test_malformed_section_is_rejected(
        self, raw: object, pattern: str
    ) -> None:
        with pytest.raises(ValueError, match=pattern):
            image_config_from_section(raw)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("overrides", "pattern"),
        [
            pytest.param(
                {"base_image": ""},
                r"\[image\].base_image must be a non-empty",
                id="empty-base-image",
            ),
            pytest.param(
                {"python_version": "py3.12"},
                r"\[image\].python_version must look like '3.12'",
                id="python-prefixed",
            ),
            pytest.param(
                {"python_version": "3"},
                r"\[image\].python_version must look like '3.12'",
                id="python-major-only",
            ),
            pytest.param(
                {"python_version": "3.12.1"},
                r"\[image\].python_version must look like '3.12'",
                id="python-patch",
            ),
            pytest.param(
                {"python_version": "three.twelve"},
                r"\[image\].python_version must look like '3.12'",
                id="python-words",
            ),
            pytest.param(
                {"python_version": ""},
                r"\[image\].python_version must look like '3.12'",
                id="python-empty",
            ),
            pytest.param(
                {"python_version": "3.12\n"},
                r"\[image\].python_version must look like '3.12'",
                id="python-newline",
            ),
            pytest.param(
                {"python_version": "٣.١٢"},
                r"\[image\].python_version must look like '3.12'",
                id="python-non-ascii-digits",
            ),
            pytest.param(
                {"torch_version": "2.6.0+cu124"},
                r"\[image\].torch_index_url",
                id="torch-local-tag-without-index",
            ),
            pytest.param(
                {"torch_version": ""},
                r"\[image\].torch_version",
                id="empty-torch-version",
            ),
            pytest.param(
                {"torch_index_url": 124},
                r"\[image\].torch_index_url",
                id="non-string-torch-index",
            ),
            pytest.param(
                {"platform": ""}, r"\[image\].platform", id="empty-platform"
            ),
            pytest.param(
                {"requirements": ""},
                r"\[image\].requirements",
                id="empty-requirements",
            ),
            pytest.param(
                {"apt_packages": "ffmpeg"},
                r"\[image\].apt_packages",
                id="apt-not-a-list",
            ),
            pytest.param(
                {"apt_packages": ["ffmpeg", 3]},
                r"\[image\].apt_packages",
                id="apt-holds-a-non-string",
            ),
            pytest.param(
                {"exclude": "data"},
                r"\[image\].exclude must be a list",
                id="exclude-not-a-list",
            ),
            pytest.param(
                {"exclude": ["data", 3]},
                r"\[image\].exclude must be a list",
                id="exclude-holds-a-non-string",
            ),
            pytest.param(
                {"exclude": [""]},
                r"\[image\].exclude must be a list",
                id="exclude-holds-an-empty-pattern",
            ),
            pytest.param(
                {"env": "NOPE"},
                r"\[image\].env must be a table",
                id="env-not-a-table",
            ),
            pytest.param(
                {"labels": "NOPE"},
                r"\[image\].labels must be a table",
                id="labels-not-a-table",
            ),
            pytest.param(
                {"env": {"KEY": 1}},
                r"\[image\].env values must be strings",
                id="env-value-not-a-string",
            ),
            pytest.param(
                {"labels": {"KEY": 1}},
                r"\[image\].labels values must be strings",
                id="label-value-not-a-string",
            ),
            pytest.param(
                {"env": {"": "1"}},
                r"\[image\].env keys must be quoted",
                id="empty-env-key",
            ),
            pytest.param(
                {"cuda": "NOPE"},
                r"\[image\.cuda\] must be a table",
                id="cuda-not-a-table",
            ),
            pytest.param(
                {"mamba": "NOPE"},
                r"\[image\.mamba\] must be a table",
                id="mamba-not-a-table",
            ),
            pytest.param(
                {"cuda": {"bogus": 1}},
                r"Unknown keys in \[image\.cuda\]",
                id="cuda-unknown-key",
            ),
            pytest.param(
                {"mamba": {"bogus": 1}},
                r"Unknown keys in \[image\.mamba\]",
                id="mamba-unknown-key",
            ),
            pytest.param(
                {"cuda": {"version": "12"}},
                r"\[image\.cuda\]\.version",
                id="cuda-version-major-only",
            ),
            pytest.param(
                {"cuda": {"version": 12.4}},
                r"\[image\.cuda\]\.version",
                id="cuda-version-not-a-string",
            ),
            pytest.param(
                {"cuda": {"home": "usr/local/cuda"}},
                r"\[image\.cuda\]\.home",
                id="cuda-home-relative",
            ),
            pytest.param(
                {"cuda": {"home": ""}},
                r"\[image\.cuda\]\.home",
                id="cuda-home-empty",
            ),
            pytest.param(
                {"cuda": {"home": "/opt/$CUDA"}},
                r"\[image\.cuda\]\.home",
                id="cuda-home-dollar",
            ),
            pytest.param(
                {"cuda": {"home": "/opt/cuda home"}},
                r"\[image\.cuda\]\.home",
                id="cuda-home-whitespace",
            ),
            pytest.param(
                {"cuda": {"architectures": "8.6"}},
                r"\[image\.cuda\]\.architectures",
                id="cuda-architectures-not-a-list",
            ),
            pytest.param(
                {"cuda": {"architectures": ["8.6", 9.0]}},
                r"\[image\.cuda\]\.architectures",
                id="cuda-architectures-non-string",
            ),
            pytest.param(
                {"cuda": {"architectures": [""]}},
                r"\[image\.cuda\]\.architectures",
                id="cuda-architectures-empty",
            ),
            pytest.param(
                {"cuda": {"architectures": ["8.6; rm -rf /"]}},
                r"\[image\.cuda\]\.architectures",
                id="cuda-architectures-invalid",
            ),
            pytest.param(
                {"cuda": {"max_jobs": 0}},
                r"\[image\.cuda\]\.max_jobs",
                id="cuda-max-jobs-zero",
            ),
            pytest.param(
                {"cuda": {"max_jobs": "4"}},
                r"\[image\.cuda\]\.max_jobs",
                id="cuda-max-jobs-not-an-int",
            ),
            pytest.param(
                {"cuda": {"max_jobs": True}},
                r"\[image\.cuda\]\.max_jobs",
                id="cuda-max-jobs-bool",
            ),
            pytest.param(
                {"mamba": {"packages": "mamba-ssm==2.2.4"}},
                r"\[image\.mamba\]\.packages",
                id="mamba-packages-not-a-list",
            ),
            pytest.param(
                {"mamba": {"packages": ["mamba-ssm==2.2.4", 1]}},
                r"\[image\.mamba\]\.packages",
                id="mamba-packages-non-string",
            ),
            pytest.param(
                {"mamba": {"packages": []}},
                r"\[image\.mamba\]\.packages must list at least one",
                id="mamba-packages-empty",
            ),
            pytest.param(
                {"mamba": {}},
                r"\[image\.mamba\]\.packages must list at least one",
                id="mamba-table-empty",
            ),
            pytest.param(
                {"mamba": {"packages": [""]}},
                r"\[image\.mamba\]\.packages",
                id="mamba-packages-blank",
            ),
            pytest.param(
                {"mamba": {"packages": ["--no-deps"]}},
                r"\[image\.mamba\]\.packages",
                id="mamba-packages-option-line",
            ),
            pytest.param(
                {"mamba": {"packages": ["mamba-ssm == 2.2.4"]}},
                r"\[image\.mamba\]\.packages",
                id="mamba-packages-whitespace",
            ),
            pytest.param(
                {
                    "mamba": {
                        "packages": ["mamba-ssm==2.2.4"],
                        "no_build_isolation": 1,
                    }
                },
                r"\[image\.mamba\]\.no_build_isolation",
                id="mamba-no-build-isolation-not-bool",
            ),
        ],
    )
    def test_section_value_is_rejected(
        self, overrides: dict[str, object], pattern: str
    ) -> None:
        with pytest.raises(ValueError, match=pattern):
            image_config_from_section({**MINIMAL, **overrides})

    @pytest.mark.parametrize("name", ["env", "labels"])
    def test_an_unquoted_dotted_key_explains_the_quoting_fix(
        self, name: str
    ) -> None:
        dotted = {"org": {"opencontainers": {"image": {"source": "x"}}}}

        with pytest.raises(ValueError, match="quoted"):
            image_config_from_section({**MINIMAL, name: dotted})

    def test_flat_cuda_and_mamba_keys_are_rejected(self) -> None:
        for key, value in (
            ("cuda_version", "12.4"),
            ("cuda_home", "/usr/local/cuda"),
            ("cuda_architectures", ["8.6"]),
            ("cuda_max_jobs", 4),
            ("mamba_packages", ["mamba-ssm==2.2.4"]),
            ("mamba_no_build_isolation", True),
        ):
            with pytest.raises(ValueError, match=r"Unknown keys in \[image\]"):
                image_config_from_section({**MINIMAL, key: value})

    def test_missing_keys_are_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"\[image\].base_image"):
            image_config_from_section({"python_version": "3.12"})
        with pytest.raises(ValueError, match=r"\[image\].python_version"):
            image_config_from_section({"base_image": "python:3.12-slim"})

    def test_torch_pypi_version_needs_no_index_url(self) -> None:
        config = image_config_from_section(
            {**MINIMAL, "torch_version": "2.6.0"}
        )

        assert config.torch_version == "2.6.0"
        assert config.torch_index_url is None

    def test_validate_image_config_checks_exclude(self) -> None:
        config = ImageConfig(
            base_image="python:3.12-slim",
            python_version="3.12",
            exclude=("data",),
        )

        validate_image_config(config)

        with pytest.raises(ValueError, match=r"\[image\].exclude"):
            validate_image_config(dataclasses.replace(config, exclude=("",)))

    def test_a_cli_style_config_can_be_built_for_every_documented_key(
        self,
    ) -> None:
        config = ImageConfig(
            base_image="python:3.12-slim",
            python_version="3.12",
            platform="linux/arm64",
            torch_version="2.6.0+cu124",
            torch_index_url="https://download.pytorch.org/whl/cu124",
            apt_packages=("ffmpeg",),
            requirements="requirements.txt",
            cuda=CudaSpec(
                version="12.4",
                home="/usr/local/cuda-12.4",
                architectures=("8.6",),
                max_jobs=4,
            ),
            mamba=MambaSpec(
                packages=("mamba-ssm==2.2.4",),
                no_build_isolation=True,
            ),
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
        assert overridden.cuda == CudaSpec(
            version="12.4",
            home="/usr/local/cuda-12.4",
            architectures=("8.6",),
            max_jobs=4,
        )
        assert overridden.env == {"NEUROGEN_DEBUG": "0", "EXTRA": "1"}

    def test_image_config_is_frozen(self) -> None:
        config = image_config_from_section(dict(MINIMAL))

        with pytest.raises(dataclasses.FrozenInstanceError):
            config.python_version = "3.11"  # type: ignore[misc]


def _pypi_framework() -> FrameworkSource:
    return FrameworkSource(
        kind="pypi",
        version=FRAMEWORK_VERSION,
        requirement=f"neurogen=={FRAMEWORK_VERSION}",
    )


def _project_source() -> ProjectSource:
    return ProjectSource(
        name="demo",
        version="0.1.0",
        root=Path("/tmp/demo"),
        wheel=PROJECT_WHEEL,
    )


def _plan(**overrides: object) -> ImagePlan:
    plan = ImagePlan(
        framework=_pypi_framework(),
        project=_project_source(),
        python_version="3.12",
        base_image="python:3.12-slim",
        platform=DEFAULT_PLATFORM,
    )
    return dataclasses.replace(plan, **overrides) if overrides else plan


class TestPlan:
    def test_plan_keeps_the_resolved_inputs_and_is_frozen(self) -> None:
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
        assert plan.cuda is None
        assert plan.mamba is None
        assert plan.env == {}
        assert plan.labels == {}

        with pytest.raises(dataclasses.FrozenInstanceError):
            plan.python_version = "3.11"  # type: ignore[misc]

    def test_project_source_defaults_to_the_wheel_mode(self) -> None:
        project = _project_source()

        assert project.mode == "wheel"
        assert project.snapshot is None

    def test_project_source_can_carry_a_source_snapshot(self) -> None:
        snapshot = ProjectSnapshot(
            root=Path("/tmp/staged-demo"),
            digest="0" * 64,
            files=3,
            bytes=12,
            excluded=("*.pyc",),
        )

        project = dataclasses.replace(
            _project_source(), mode="source", snapshot=snapshot
        )

        assert project.mode == "source"
        assert project.snapshot is snapshot
        assert project.snapshot.digest == "0" * 64

    def test_checkout_plan_carries_wheels_and_local_dependency_wheels(
        self,
    ) -> None:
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

    @pytest.mark.parametrize(
        ("torch", "expected"),
        [
            pytest.param(TorchSpec("2.6.0+cu124"), "torch==2.6.0+cu124", id="local-tag"),
            pytest.param(TorchSpec("2.6.0"), "torch==2.6.0", id="pypi-version"),
        ],
    )
    def test_torch_pin_names_the_torch_distribution(
        self, torch: TorchSpec, expected: str
    ) -> None:
        assert torch_pin(torch) == expected

    @pytest.mark.parametrize(
        ("torch", "expected"),
        [
            pytest.param(
                TorchSpec(
                    "2.6.0+rocm6.2", "https://download.pytorch.org/whl/cu124"
                ),
                "rocm6.2",
                id="local-tag-wins",
            ),
            pytest.param(
                TorchSpec("2.6.0", "https://download.pytorch.org/whl/cu124"),
                "cu124",
                id="index-url-tail",
            ),
            pytest.param(
                TorchSpec("2.6.0", "https://download.pytorch.org/whl/rocm6.2/"),
                "rocm6.2",
                id="index-url-trailing-slash",
            ),
            pytest.param(
                TorchSpec(
                    "2.6.0", "https://idx.example/whl/cu124?token=abc#frag"
                ),
                "cu124",
                id="index-url-query-and-fragment-ignored",
            ),
            pytest.param(None, "cpu", id="no-torch"),
            pytest.param(TorchSpec("2.6.0"), "cpu", id="no-accelerator"),
        ],
    )
    def test_accelerator(
        self, torch: TorchSpec | None, expected: str
    ) -> None:
        assert accelerator(torch) == expected

    @pytest.mark.parametrize(
        ("overrides", "expected"),
        [
            pytest.param({}, "0.13.0-py3.12", id="no-torch"),
            pytest.param(
                {
                    "torch": TorchSpec(
                        "2.6.0+cu124", "https://download.pytorch.org/whl/cu124"
                    )
                },
                "0.13.0-py3.12-torch2.6.0-cu124",
                id="local-tag-accelerator",
            ),
            pytest.param(
                {
                    "torch": TorchSpec(
                        "2.6.0", "https://download.pytorch.org/whl/rocm6.2"
                    )
                },
                "0.13.0-py3.12-torch2.6.0-rocm6.2",
                id="index-url-accelerator",
            ),
            pytest.param(
                {"torch": TorchSpec("2.6.0")},
                "0.13.0-py3.12-torch2.6.0-cpu",
                id="cpu-accelerator",
            ),
            pytest.param(
                {
                    "torch": TorchSpec(
                        "2.6.0+cu124", "https://download.pytorch.org/whl/cu124"
                    ),
                    "platform": "linux/arm64",
                },
                "0.13.0-py3.12-torch2.6.0-cu124-arm64",
                id="non-default-platform-with-torch",
            ),
            pytest.param(
                {"platform": "linux/arm64"},
                "0.13.0-py3.12-arm64",
                id="non-default-platform-without-torch",
            ),
            pytest.param(
                {
                    "cuda": CudaSpec(
                        version="12.4",
                        architectures=("8.6", "10.0+PTX"),
                    )
                },
                "0.13.0-py3.12-cuda12.4-arch8.6-10.0ptx",
                id="cuda-version-and-architectures",
            ),
            pytest.param(
                {"cuda": CudaSpec(version=None, architectures=("9.0a",))},
                "0.13.0-py3.12-arch9.0a",
                id="cuda-architectures-without-version",
            ),
            pytest.param(
                {"cuda": CudaSpec(version=None, architectures=("86",))},
                "0.13.0-py3.12-arch86",
                id="cuda-architectures-integer-spelling",
            ),
        ],
    )
    def test_image_tag(
        self, overrides: dict[str, object], expected: str
    ) -> None:
        assert image_tag(_plan(**overrides)) == expected

    def test_cuda_architecture_slugs_keep_dotted_spellings_distinct(self) -> None:
        dotted = _plan(cuda=CudaSpec(version=None, architectures=("8.6",)))
        integer = _plan(cuda=CudaSpec(version=None, architectures=("86",)))

        assert image_tag(dotted) != image_tag(integer)
        assert image_tag(dotted) == "0.13.0-py3.12-arch8.6"
        assert image_tag(integer) == "0.13.0-py3.12-arch86"

    def test_default_repository_normalises_the_project_distribution_name(
        self,
    ) -> None:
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

    @pytest.mark.parametrize(
        ("tag", "expected"),
        [
            pytest.param(
                "",
                "demo-image:0.13.0-py3.12",
                id="no-tag-uses-the-default",
            ),
            pytest.param(
                "registry.example.com/team/demo:custom",
                "registry.example.com/team/demo:custom",
                id="colon-in-last-segment-is-exact",
            ),
            pytest.param(
                "demo-image:0.13.0-py3.12",
                "demo-image:0.13.0-py3.12",
                id="generated-tag-is-exact",
            ),
            pytest.param(
                "registry.example.com/team/demo",
                "registry.example.com/team/demo/demo-image:0.13.0-py3.12",
                id="repository-prefix",
            ),
            pytest.param(
                "registry.example.com/team/demo/",
                "registry.example.com/team/demo/demo-image:0.13.0-py3.12",
                id="repository-prefix-trailing-slash",
            ),
            pytest.param(
                "registry.example.com:5000/team/demo",
                "registry.example.com:5000/team/demo/demo-image:0.13.0-py3.12",
                id="registry-port-is-not-an-exact-tag",
            ),
        ],
    )
    def test_image_reference(self, tag: str, expected: str) -> None:
        assert image_reference(_plan(), tag) == expected

    def test_image_env_carries_only_the_format_and_framework_version(
        self,
    ) -> None:
        plan = _plan(env={"EXTRA": "value"})

        assert image_env(plan) == {
            IMAGE_FORMAT_ENV: "1",
            FRAMEWORK_VERSION_ENV: FRAMEWORK_VERSION,
        }
        assert IMAGE_FORMAT == "1"
        assert IMAGE_FORMAT_ENV == "NEUROGEN_IMAGE_FORMAT"
        assert FRAMEWORK_VERSION_ENV == "NEUROGEN_FRAMEWORK_VERSION"

    def test_image_labels_returns_a_copy_of_the_plan_labels(self) -> None:
        plan = _plan(labels={"org.opencontainers.image.title": "demo"})

        labels = image_labels(plan)
        assert labels == {"org.opencontainers.image.title": "demo"}

        labels["extra"] = "value"
        assert plan.labels == {"org.opencontainers.image.title": "demo"}

    def test_cuda_build_env_is_empty_without_a_cuda_spec(self) -> None:
        assert cuda_build_env(_plan()) == {}

    def test_cuda_build_env_carries_the_toolchain_paths_and_architectures(
        self,
    ) -> None:
        plan = _plan(
            cuda=CudaSpec(
                version="12.4",
                home="/usr/local/cuda-12.4",
                architectures=("8.6", "10.0+PTX"),
                max_jobs=4,
            )
        )

        env = cuda_build_env(plan)

        assert list(env) == [
            "CUDA_HOME",
            "CUDACXX",
            "PATH",
            "LD_LIBRARY_PATH",
            "TORCH_CUDA_ARCH_LIST",
            "MAX_JOBS",
        ]
        assert env == {
            "CUDA_HOME": "/usr/local/cuda-12.4",
            "CUDACXX": "/usr/local/cuda-12.4/bin/nvcc",
            "PATH": "/usr/local/cuda-12.4/bin:$PATH",
            "LD_LIBRARY_PATH": (
                "/usr/local/cuda-12.4/lib64:"
                "/usr/local/cuda-12.4/targets/x86_64-linux/lib:"
                "$LD_LIBRARY_PATH"
            ),
            "TORCH_CUDA_ARCH_LIST": "8.6;10.0+PTX",
            "MAX_JOBS": "4",
        }

    def test_cuda_build_env_uses_the_arm64_cuda_target_directory(self) -> None:
        plan = _plan(
            platform="linux/arm64",
            cuda=CudaSpec(version="12.4"),
        )

        assert cuda_build_env(plan)["LD_LIBRARY_PATH"] == (
            "/usr/local/cuda/lib64:"
            "/usr/local/cuda/targets/aarch64-linux/lib:"
            "$LD_LIBRARY_PATH"
        )

    def test_cuda_build_env_handles_arm64_variant_platforms(self) -> None:
        plan = _plan(
            platform="linux/arm64/v8",
            cuda=CudaSpec(version="12.4"),
        )

        assert cuda_build_env(plan)["LD_LIBRARY_PATH"] == (
            "/usr/local/cuda/lib64:"
            "/usr/local/cuda/targets/aarch64-linux/lib:"
            "$LD_LIBRARY_PATH"
        )

    def test_cuda_build_env_omits_optional_architecture_and_jobs(self) -> None:
        env = cuda_build_env(_plan(cuda=CudaSpec(version="12.4")))

        assert "TORCH_CUDA_ARCH_LIST" not in env
        assert "MAX_JOBS" not in env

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
    def test_credential_shaped_env_names_are_rejected(self, name: str) -> None:
        with pytest.raises(ValueError, match="must not carry credentials"):
            check_image_secrets(_plan(env={name: "value"}))

    @pytest.mark.parametrize(
        "name",
        [
            "ci_token",
            "CLIENT_SECRET",
            "image_password",
            "signing_key",
            "aws_region",
        ],
    )
    def test_credential_shaped_label_names_are_rejected(
        self, name: str
    ) -> None:
        with pytest.raises(ValueError, match="must not carry credentials"):
            check_image_secrets(_plan(labels={name: "value"}))

    def test_the_credential_error_lists_every_offending_name(self) -> None:
        plan = _plan(env={"GH_TOKEN": "a", "OK_KEY": "b"}, labels={"AWS_KEY": "c"})

        with pytest.raises(ValueError, match=r"\['AWS_KEY', 'GH_TOKEN', 'OK_KEY'\]"):
            check_image_secrets(plan)

    def test_empty_credential_shaped_values_are_allowed(self) -> None:
        plan = _plan(env={"GH_TOKEN": ""})

        assert check_image_secrets(plan) == (("GH_TOKEN",), ())

    def test_names_that_merely_contain_a_credential_word_are_allowed(
        self,
    ) -> None:
        plan = _plan(env={"KEYSTONE": "ok", "TOPIC": "ok", "MONKEY": "ok"})

        assert check_image_secrets(plan) == (("KEYSTONE", "MONKEY", "TOPIC"), ())

    def test_secret_check_returns_sorted_names_for_the_manifest(self) -> None:
        plan = _plan(env={"B": "1", "A": "2"}, labels={"zeta": "z", "alpha": "a"})

        assert check_image_secrets(plan) == (("A", "B"), ("alpha", "zeta"))

    @pytest.mark.parametrize(
        ("overrides", "pattern"),
        [
            pytest.param(
                {"env": {"PIP_INDEX_URL": "https://user:pass@pypi.example.com/simple"}},
                "image env key 'PIP_INDEX_URL'",
                id="env-value",
            ),
            pytest.param(
                {
                    "labels": {
                        "org.opencontainers.image.source": "https://user:pw@example.com/x"
                    }
                },
                "image label key 'org.opencontainers",
                id="label-value",
            ),
            pytest.param(
                {
                    "requirements": RequirementSource(
                        kind="generated",
                        entries=(
                            "pkg @ https://user:pw@example.com/pkg-1.0-py3-none-any.whl",
                        ),
                    )
                },
                "image requirements entry",
                id="requirements-entry",
            ),
            pytest.param(
                {"torch": TorchSpec("2.6.0+cu124", "https://user:pw@torch.example.com/x")},
                "image torch_index_url",
                id="torch-index-url",
            ),
            pytest.param(
                {
                    "base_image": (
                        "https://user:pass@registry.example.com/python:3.12-slim"
                    )
                },
                "image base_image",
                id="base-image",
            ),
        ],
    )
    def test_userinfo_in_an_emitted_value_is_rejected(
        self, overrides: dict[str, object], pattern: str
    ) -> None:
        with pytest.raises(ValueError, match=pattern):
            check_image_secrets(_plan(**overrides))

    def test_plain_urls_and_bare_at_signs_are_not_userinfo(self) -> None:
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


def _config(**overrides: object) -> ImageConfig:
    config = ImageConfig(base_image="python:3.12-slim", python_version="3.12")
    return dataclasses.replace(config, **overrides) if overrides else config


def _write_pyproject(
    root: Path,
    name: str,
    *,
    version: str = "0.1.0",
    dependencies: tuple[str, ...] = (),
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    deps = "[" + ", ".join(repr(dep) for dep in dependencies) + "]"
    text = (
        "[build-system]\n"
        'requires = ["setuptools>=77"]\n'
        'build-backend = "setuptools.build_meta"\n'
        "\n[project]\n"
        f"name = {name!r}\n"
        f"version = {version!r}\n"
        f"dependencies = {deps}\n"
    )
    (root / "pyproject.toml").write_text(text, encoding="utf-8")
    return root


def _project(root: Path, package: str = "demo") -> Project:
    (root / "neurogen.toml").write_text(
        f'[project]\npackage = "{package}"\n'
        f'experiments = "{package}.experiments"\n',
        encoding="utf-8",
    )
    package_dir = root / package
    package_dir.mkdir(parents=True, exist_ok=True)
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    return Project(
        root=root,
        package=package,
        experiments=f"{package}.experiments",
        marker=root / "neurogen.toml",
    )


def _demo_project(tmp_path: Path, *, version: str = "0.1.0") -> Project:
    root = _write_pyproject(tmp_path / "demo", "demo", version=version)
    return _project(root)


def _write_wheel(
    path: Path,
    *,
    name: str = "demo",
    version: str = "0.1.0",
    packages: tuple[str, ...] = ("demo",),
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dist = f"{name.replace('-', '_')}-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            f"{dist}/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        )
        archive.writestr(f"{dist}/top_level.txt", "\n".join(packages))
        for package in packages:
            archive.writestr(f"{package}/__init__.py", "")
    return path


def _stub_framework_pypi(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        resolve_mod, "distribution_source_root", lambda distribution="neurogen": None
    )


def _stub_local_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    *,
    local: tuple[Path, ...] = (),
    external: tuple[str, ...] = (),
) -> None:
    """Replace the local dependency wheel build, which the image still ships."""
    monkeypatch.setattr(
        resolve_mod,
        "build_local_dependency_wheels",
        lambda project, *, out_dir=None: (tuple(local), tuple(external)),
    )


def _write_requirements(path: Path, *entries: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(entries) + "\n", encoding="utf-8")
    return path


class TestResolver:
    def test_requires_a_project(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError) as excinfo:
            resolve_image_plan(_config(), work_dir=tmp_path / "work")
        assert str(excinfo.value) == MISSING_PROJECT

    def test_rejects_an_unknown_framework_option(self, tmp_path: Path) -> None:
        project = _demo_project(tmp_path)

        with pytest.raises(ValueError, match="--framework"):
            resolve_image_plan(
                _config(),
                project=project,
                framework="pypi",
                work_dir=tmp_path / "work",
            )

    def test_requires_a_work_dir(self, tmp_path: Path) -> None:
        project = _demo_project(tmp_path)

        with pytest.raises(ValueError, match="work_dir"):
            resolve_image_plan(_config(), project=project)

    @pytest.mark.parametrize(
        ("config", "pattern"),
        [
            pytest.param(
                ImageConfig(base_image="", python_version="3.12"),
                r"\[image\].base_image must be a non-empty string",
                id="empty-base-image",
            ),
            pytest.param(
                ImageConfig(
                    base_image="python:3.12-slim", python_version="py3.12"
                ),
                r"\[image\].python_version must look like '3.12'",
                id="bad-python-version",
            ),
        ],
    )
    def test_rejects_an_invalid_config_before_resolving(
        self, tmp_path: Path, config: ImageConfig, pattern: str
    ) -> None:
        project = _demo_project(tmp_path)

        with pytest.raises(ValueError, match=pattern):
            resolve_image_plan(config, project=project, work_dir=tmp_path / "work")

    @pytest.mark.parametrize(
        ("wheel_name", "wheel_version", "pattern"),
        [
            pytest.param(None, None, "Framework wheel not found", id="missing"),
            pytest.param(
                "neurogen-9.9.9-py3-none-any.whl",
                "9.9.9",
                "client is",
                id="version-mismatch",
            ),
            pytest.param(
                "other-0.1.0-py3-none-any.whl",
                "0.1.0",
                "framework wheel",
                id="not-neurogen",
            ),
        ],
    )
    def test_explicit_framework_wheel_is_validated(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        wheel_name: str | None,
        wheel_version: str | None,
        pattern: str,
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        if wheel_name is None:
            wheel = tmp_path / "missing.whl"
        else:
            wheel = _write_wheel(
                tmp_path / "wheels" / wheel_name,
                name=wheel_name.split("-", 1)[0],
                version=wheel_version,
                packages=(wheel_name.split("-", 1)[0],),
            )

        with pytest.raises(ValueError, match=pattern):
            resolve_image_plan(
                _config(),
                project=project,
                framework_wheel=wheel,
                work_dir=tmp_path / "work",
            )

    def test_checkout_framework_is_built(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        checkout = tmp_path / "checkout"
        checkout.mkdir()
        monkeypatch.setattr(
            resolve_mod,
            "distribution_source_root",
            lambda distribution="neurogen": checkout,
        )
        seen: list[tuple[Path, Path]] = []

        def fake_build(source_root: Path, out_dir: Path) -> Path:
            seen.append((source_root, out_dir))
            return _write_wheel(
                Path(out_dir) / f"neurogen-{__version__}-py3-none-any.whl",
                name="neurogen",
                version=__version__,
                packages=("neurogen",),
            )

        monkeypatch.setattr(resolve_mod, "build_wheel", fake_build)

        plan = resolve_image_plan(
            _config(), project=project, work_dir=tmp_path / "work"
        )

        assert plan.framework.kind == "checkout"
        assert plan.framework.version == __version__
        assert plan.framework.wheel is not None
        assert plan.framework.wheel.is_file()
        assert plan.framework.requirement is None
        assert seen == [(checkout, tmp_path / "work" / "framework")]

    def test_explicit_framework_wheel_is_used(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        wheel = _write_wheel(
            tmp_path / "wheels" / f"neurogen-{__version__}-py3-none-any.whl",
            name="neurogen",
            version=__version__,
            packages=("neurogen",),
        )

        plan = resolve_image_plan(
            _config(),
            project=project,
            framework_wheel=wheel,
            work_dir=tmp_path / "work",
        )

        assert plan.framework.kind == "wheel"
        assert plan.framework.version == __version__
        assert plan.framework.wheel == wheel.resolve()
        assert plan.framework.requirement is None

    def test_pypi_framework_has_no_wheel(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(), project=project, work_dir=tmp_path / "work"
        )

        assert plan.framework.kind == "pypi"
        assert plan.framework.version == __version__
        assert plan.framework.wheel is None
        assert plan.framework.requirement == f"neurogen=={__version__}"

    def test_cuda_and_mamba_inputs_reach_the_plan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(
                torch_version="2.6.0+cu124",
                torch_index_url="https://download.pytorch.org/whl/cu124",
                apt_packages=("git",),
                cuda=CudaSpec(
                    version="12.4",
                    home="/usr/local/cuda-12.4",
                    architectures=("8.6", "10.0+PTX"),
                    max_jobs=4,
                ),
                mamba=MambaSpec(
                    packages=(
                        "causal-conv1d==1.4.0",
                        "mamba-ssm==2.2.4",
                    ),
                ),
            ),
            project=project,
            work_dir=tmp_path / "work",
        )

        assert plan.cuda == CudaSpec(
            version="12.4",
            home="/usr/local/cuda-12.4",
            architectures=("8.6", "10.0+PTX"),
            max_jobs=4,
        )
        assert plan.mamba == MambaSpec(
            packages=("causal-conv1d==1.4.0", "mamba-ssm==2.2.4"),
            no_build_isolation=True,
        )
        assert plan.apt_packages == (
            "git",
            "build-essential",
            "ninja-build",
        )

    def test_mamba_no_build_isolation_reaches_the_plan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(
                torch_version="2.6.0+cu124",
                torch_index_url="https://download.pytorch.org/whl/cu124",
                mamba=MambaSpec(
                    packages=("mamba-ssm==2.2.4",),
                    no_build_isolation=False,
                ),
            ),
            project=project,
            work_dir=tmp_path / "work",
        )

        assert plan.mamba == MambaSpec(
            packages=("mamba-ssm==2.2.4",),
            no_build_isolation=False,
        )

    def test_mamba_only_config_uses_the_default_cuda_build_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(
                torch_version="2.6.0+cu124",
                torch_index_url="https://download.pytorch.org/whl/cu124",
                mamba=MambaSpec(packages=("mamba-ssm==2.2.4",)),
            ),
            project=project,
            work_dir=tmp_path / "work",
        )

        assert plan.cuda == CudaSpec()
        assert plan.mamba == MambaSpec(packages=("mamba-ssm==2.2.4",))
        dockerfile = render_dockerfile(plan)
        assert 'ENV CUDA_HOME="/usr/local/cuda"' in dockerfile

    def test_non_default_cuda_home_requests_a_cuda_build_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(cuda=CudaSpec(home="/opt/cuda")),
            project=project,
            work_dir=tmp_path / "work",
        )

        assert plan.cuda == CudaSpec(version=None, home="/opt/cuda")
        dockerfile = render_dockerfile(plan)
        assert 'ENV CUDA_HOME="/opt/cuda"' in dockerfile
        assert 'ENV CUDACXX="/opt/cuda/bin/nvcc"' in dockerfile

    def test_empty_cuda_table_resolves_to_the_default_cuda_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)
        config = image_config_from_section({**MINIMAL, "cuda": {}})

        plan = resolve_image_plan(
            config,
            project=project,
            work_dir=tmp_path / "work",
        )

        assert plan.cuda == CudaSpec()
        assert 'ENV CUDA_HOME="/usr/local/cuda"' in render_dockerfile(plan)

    def test_without_cuda_config_the_plan_carries_no_cuda_or_mamba_and_keeps_apt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(apt_packages=("git",)),
            project=project,
            work_dir=tmp_path / "work",
        )

        assert plan.cuda is None
        assert plan.mamba is None
        assert plan.apt_packages == ("git",)

    def test_mamba_rejects_an_explicit_cpu_torch_pin(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        with pytest.raises(ValueError, match=r"\[image\.mamba\]\.packages.*CUDA torch"):
            resolve_image_plan(
                _config(
                    torch_version="2.6.0",
                    mamba=MambaSpec(packages=("mamba-ssm==2.2.4",)),
                ),
                project=project,
                work_dir=tmp_path / "work",
            )

    def test_mamba_rejects_an_explicit_rocm_torch_pin(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        with pytest.raises(ValueError, match=r"\[image\.mamba\]\.packages.*rocm6.2"):
            resolve_image_plan(
                _config(
                    torch_version="2.6.0+rocm6.2",
                    torch_index_url="https://download.pytorch.org/whl/rocm6.2",
                    mamba=MambaSpec(packages=("mamba-ssm==2.2.4",)),
                ),
                project=project,
                work_dir=tmp_path / "work",
            )

    def test_mamba_rejects_torch_in_explicit_requirements(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)
        requirements = _write_requirements(
            project.root / "requirements.txt", "torch==2.6.0+cu124"
        )

        with pytest.raises(ValueError, match=r"requirements source.*torch"):
            resolve_image_plan(
                _config(
                    torch_version="2.6.0+cu124",
                    torch_index_url="https://download.pytorch.org/whl/cu124",
                    requirements=requirements.name,
                    mamba=MambaSpec(packages=("mamba-ssm==2.2.4",)),
                ),
                project=project,
                work_dir=tmp_path / "work",
            )

    def test_mamba_rejects_mixed_case_torch_in_explicit_requirements(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)
        requirements = _write_requirements(
            project.root / "requirements.txt", "Torch==2.6.0+cu124"
        )

        with pytest.raises(ValueError, match=r"requirements source.*Torch"):
            resolve_image_plan(
                _config(
                    torch_version="2.6.0+cu124",
                    torch_index_url="https://download.pytorch.org/whl/cu124",
                    requirements=requirements.name,
                    mamba=MambaSpec(packages=("mamba-ssm==2.2.4",)),
                ),
                project=project,
                work_dir=tmp_path / "work",
            )

    def test_mamba_rejects_torch_in_generated_requirements(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(
            monkeypatch, external=("torch==2.6.0+cu124",)
        )
        _stub_framework_pypi(monkeypatch)

        with pytest.raises(ValueError, match=r"requirements source.*torch"):
            resolve_image_plan(
                _config(
                    torch_version="2.6.0+cu124",
                    torch_index_url="https://download.pytorch.org/whl/cu124",
                    mamba=MambaSpec(packages=("mamba-ssm==2.2.4",)),
                ),
                project=project,
                work_dir=tmp_path / "work",
            )

    def test_torch_in_generated_requirements_is_allowed_without_mamba(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(
            monkeypatch, external=("torch==2.6.0+cu124",)
        )
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(
                torch_version="2.6.0+cu124",
                torch_index_url="https://download.pytorch.org/whl/cu124",
            ),
            project=project,
            work_dir=tmp_path / "work",
        )

        assert plan.requirements is not None
        assert plan.requirements.entries == ("torch==2.6.0+cu124",)

    def test_generated_requirements_exclude_framework_torch_and_local_deps(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        local = _write_pyproject(tmp_path / "local", "local-dep")
        root = _write_pyproject(
            tmp_path / "demo",
            "demo",
            dependencies=(
                "local-dep @ " + local.as_uri(),
                "polars==1",
                "neurogen",
                "torch",
            ),
        )
        project = _project(root, package="demo")

        def fake_build(source_root: Path, out_dir: Path) -> Path:
            name = build_mod.read_project_manifest(source_root).name
            return _write_wheel(
                Path(out_dir) / f"{name.replace('-', '_')}-0.1.0-py3-none-any.whl",
                name=name,
                version="0.1.0",
                packages=(Path(source_root).name,),
            )

        monkeypatch.setattr(build_mod, "build_wheel", fake_build)
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(), project=project, work_dir=tmp_path / "work"
        )

        assert plan.project.name == "demo"
        assert plan.project.version == "0.1.0"
        assert plan.project.package == "demo"
        assert plan.project.experiments == "demo.experiments"
        assert plan.project.mode == "source"
        assert plan.project.wheel is None
        assert plan.project.snapshot is not None
        assert (plan.project.snapshot.root / "demo" / "__init__.py").is_file()
        assert [wheel.name for wheel in plan.project.local_wheels] == [
            "local_dep-0.1.0-py3-none-any.whl"
        ]
        assert plan.requirements is not None
        assert plan.requirements.kind == "generated"
        assert plan.requirements.path is None
        assert plan.requirements.entries == ("polars==1",)

    def test_project_without_dependencies_has_no_requirements(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = _write_pyproject(tmp_path / "demo", "demo")
        project = _project(root)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(), project=project, work_dir=tmp_path / "work"
        )

        assert plan.requirements is None
        dockerfile = render_dockerfile(plan)
        assert "requirements.txt" not in dockerfile
        assert "pip install -r" not in dockerfile

        output = tmp_path / "out"
        write_image_context(
            plan, reference="demo-image:0.1.0-py3.12", output=output
        )
        assert not (output / CONTEXT_DIR / "requirements.txt").exists()

    def test_explicit_requirements_with_no_entries_is_kept(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch, external=("generated==3",))
        _stub_framework_pypi(monkeypatch)
        cli = _write_requirements(tmp_path / "empty.txt", "# only a comment")

        plan = resolve_image_plan(
            _config(),
            project=project,
            requirements=cli,
            work_dir=tmp_path / "work",
        )

        assert plan.requirements is not None
        assert plan.requirements.kind == "explicit"
        assert plan.requirements.entries == ()

    def test_cli_requirements_win_over_config_and_generated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch, external=("generated==3",))
        _stub_framework_pypi(monkeypatch)
        configured = _write_requirements(
            project.root / "requirements.txt", "config-dep==1"
        )
        cli = _write_requirements(tmp_path / "cli.txt", "cli-dep==2")

        plan = resolve_image_plan(
            _config(requirements=configured.name),
            project=project,
            requirements=cli,
            work_dir=tmp_path / "work",
        )

        assert plan.requirements is not None
        assert plan.requirements.kind == "explicit"
        assert plan.requirements.path == cli.resolve()
        assert plan.requirements.entries == ("cli-dep==2",)

    def test_config_requirements_win_over_generated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch, external=("generated==3",))
        _stub_framework_pypi(monkeypatch)
        _write_requirements(
            project.root / "requirements-dev.txt",
            "# pinned\n",
            "config-dep==1",
            "",
        )

        plan = resolve_image_plan(
            _config(requirements="requirements-dev.txt"),
            project=project,
            work_dir=tmp_path / "work",
        )

        assert plan.requirements is not None
        assert plan.requirements.kind == "explicit"
        assert plan.requirements.path == (
            project.root / "requirements-dev.txt"
        ).resolve()
        assert plan.requirements.entries == ("config-dep==1",)

    def test_missing_config_requirements_file_names_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        with pytest.raises(ValueError, match="missing.txt"):
            resolve_image_plan(
                _config(requirements="missing.txt"),
                project=project,
                work_dir=tmp_path / "work",
            )

    @pytest.mark.parametrize(
        ("entry", "pattern"),
        [
            pytest.param("-e ./local", "editable", id="editable-short"),
            pytest.param("--editable=./local", "editable", id="editable-long"),
            pytest.param(
                "local-dep @ file:///tmp/local",
                "direct reference",
                id="direct-file-reference",
            ),
            pytest.param(
                "dep @ git+https://example.invalid/repo@abc1234",
                "git reference",
                id="short-git-sha",
            ),
            pytest.param(
                "./vendor/dep-1.0-py3-none-any.whl",
                "local path",
                id="relative-wheel-path",
            ),
            pytest.param(
                "https://example.invalid/dep-1.0-py3-none-any.whl",
                "direct reference",
                id="wheel-url",
            ),
            pytest.param("-r base.txt", "option line", id="requirements-option"),
            pytest.param(
                "-c constraints.txt", "option line", id="constraints-option"
            ),
            pytest.param(
                "--index-url https://example.invalid/simple",
                "option line",
                id="index-url-option",
            ),
        ],
    )
    def test_rejects_uninstallable_requirements_entries(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        entry: str,
        pattern: str,
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)
        cli = _write_requirements(tmp_path / "requirements.txt", entry)

        with pytest.raises(ValueError, match=pattern):
            resolve_image_plan(
                _config(),
                project=project,
                requirements=cli,
                work_dir=tmp_path / "work",
            )

    def test_accepts_a_pinned_git_revision(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)
        sha = "a" * 40
        entry = f"dep @ git+https://example.invalid/repo@{sha}"
        cli = _write_requirements(tmp_path / "requirements.txt", entry)

        plan = resolve_image_plan(
            _config(),
            project=project,
            requirements=cli,
            work_dir=tmp_path / "work",
        )

        assert plan.requirements is not None
        assert plan.requirements.entries == (entry,)

    def test_credentialed_requirement_is_not_echoed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)
        cli = _write_requirements(
            tmp_path / "requirements.txt",
            "https://user:secret@example.invalid/dep-1.0-py3-none-any.whl",
        )

        with pytest.raises(ValueError) as excinfo:
            resolve_image_plan(
                _config(),
                project=project,
                requirements=cli,
                work_dir=tmp_path / "work",
            )

        message = str(excinfo.value)
        assert "user:secret" not in message
        assert "<credentialed URL>" in message

    def test_requirements_fragment_survives_and_trailing_comment_is_stripped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)
        sha = "b" * 40
        fragment = f"dep @ git+https://example.invalid/repo@{sha}#subdirectory=pkg"
        cli = _write_requirements(
            tmp_path / "requirements.txt",
            "# a whole-line comment",
            fragment,
            "polars==1  # pinned on purpose",
            "",
        )

        plan = resolve_image_plan(
            _config(),
            project=project,
            requirements=cli,
            work_dir=tmp_path / "work",
        )

        assert plan.requirements is not None
        assert plan.requirements.entries == (fragment, "polars==1")

    def test_resolve_has_no_project_wheel_option(self) -> None:
        assert "project_wheel" not in inspect.signature(
            resolve_image_plan
        ).parameters

    def test_project_source_snapshot_is_the_project_tree(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(), project=project, work_dir=tmp_path / "work"
        )

        snapshot = plan.project.snapshot
        assert plan.project.mode == "source"
        assert plan.project.wheel is None
        assert snapshot is not None
        assert snapshot.root == tmp_path / "work" / "source"
        assert (snapshot.root / "demo" / "__init__.py").is_file()
        assert (snapshot.root / "neurogen.toml").is_file()
        assert snapshot.files >= 3
        assert snapshot.bytes > 0
        assert len(snapshot.digest) == 64

        dockerfile = render_dockerfile(plan)
        assert 'COPY "source/" "/workspace/"' in dockerfile
        assert "demo-0.1.0-py3-none-any.whl" not in dockerfile

    def test_project_source_snapshot_must_contain_the_marked_package(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        (project.root / "demo" / "__init__.py").unlink()
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        with pytest.raises(ValueError, match="does not contain the package"):
            resolve_image_plan(
                _config(), project=project, work_dir=tmp_path / "work"
            )

    def test_project_source_snapshot_applies_the_config_exclude(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        (project.root / "secret.txt").write_text("hidden", encoding="utf-8")
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(exclude=("secret.txt",)),
            project=project,
            work_dir=tmp_path / "work",
        )

        snapshot = plan.project.snapshot
        assert snapshot is not None
        assert not (snapshot.root / "secret.txt").exists()
        assert "secret.txt" in snapshot.excluded

    def test_project_source_snapshot_applies_generated_artifact_excludes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        generated = project.root / "out" / "demo-image"
        (generated / "context").mkdir(parents=True)
        (generated / "context" / "Dockerfile").write_text(
            "FROM scratch\n", encoding="utf-8"
        )
        (generated / "image.manifest.json").write_text(
            "{}\n", encoding="utf-8"
        )
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(exclude=("context", "image.manifest.json")),
            project=project,
            work_dir=tmp_path / "work",
        )

        snapshot = plan.project.snapshot
        assert snapshot is not None
        assert not (snapshot.root / "out" / "demo-image" / "context").exists()
        assert not (
            snapshot.root / "out" / "demo-image" / "image.manifest.json"
        ).exists()
        assert (snapshot.root / "demo" / "__init__.py").is_file()

    def test_project_source_snapshot_rejects_a_src_layout_package(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = _write_pyproject(tmp_path / "demo", "demo")
        (root / "neurogen.toml").write_text(
            '[project]\npackage = "demo"\nexperiments = "demo.experiments"\n',
            encoding="utf-8",
        )
        nested = root / "src" / "demo"
        nested.mkdir(parents=True)
        (nested / "__init__.py").write_text("", encoding="utf-8")
        project = Project(
            root=root,
            package="demo",
            experiments="demo.experiments",
            marker=root / "neurogen.toml",
        )
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        with pytest.raises(ValueError, match="does not contain the package"):
            resolve_image_plan(
                _config(), project=project, work_dir=tmp_path / "work"
            )

    def test_source_plan_still_builds_local_dependency_wheels(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        local = _write_pyproject(tmp_path / "local", "local-dep")
        root = _write_pyproject(
            tmp_path / "demo",
            "demo",
            dependencies=("local-dep @ " + local.as_uri(), "polars==1"),
        )
        project = _project(root)
        _stub_framework_pypi(monkeypatch)

        def fake_build(source_root: Path, out_dir: Path) -> Path:
            manifest = build_mod.read_project_manifest(source_root)
            return _write_wheel(
                Path(out_dir)
                / f"{manifest.name.replace('-', '_')}-{manifest.version}"
                "-py3-none-any.whl",
                name=manifest.name,
                version=manifest.version,
                packages=(Path(source_root).name,),
            )

        monkeypatch.setattr(build_mod, "build_wheel", fake_build)

        plan = resolve_image_plan(
            _config(), project=project, work_dir=tmp_path / "work"
        )

        assert plan.project.wheel is None
        assert [wheel.name for wheel in plan.project.local_wheels] == [
            "local_dep-0.1.0-py3-none-any.whl"
        ]
        dockerfile = render_dockerfile(plan)
        assert "local_dep-0.1.0-py3-none-any.whl" in dockerfile
        assert dockerfile.count("pip install --no-deps") == 1

    def test_defaults_carry_fixed_env_and_project_labels(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(), project=project, work_dir=tmp_path / "work"
        )

        assert plan.torch is None
        assert plan.python_version == "3.12"
        assert plan.base_image == "python:3.12-slim"
        assert plan.platform == "linux/amd64"
        assert plan.env == {
            IMAGE_FORMAT_ENV: IMAGE_FORMAT,
            FRAMEWORK_VERSION_ENV: __version__,
        }
        assert plan.labels == {
            "org.opencontainers.image.title": "demo",
            "org.opencontainers.image.version": "0.1.0",
        }

    def test_config_env_and_labels_merge_over_defaults(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)
        source = "https://example.invalid/project"

        plan = resolve_image_plan(
            _config(
                env={"DATASET_URL": "https://example.invalid/data"},
                labels={"org.opencontainers.image.source": source},
            ),
            project=project,
            work_dir=tmp_path / "work",
        )

        assert plan.env[IMAGE_FORMAT_ENV] == IMAGE_FORMAT
        assert plan.env["DATASET_URL"] == "https://example.invalid/data"
        assert plan.labels["org.opencontainers.image.source"] == source
        assert plan.labels["org.opencontainers.image.title"] == "demo"

    def test_torch_pin_becomes_a_torch_spec(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(
                torch_version="2.6.0+cu124",
                torch_index_url="https://download.pytorch.org/whl/cu124",
            ),
            project=project,
            work_dir=tmp_path / "work",
        )

        assert plan.torch == TorchSpec(
            version="2.6.0+cu124",
            index_url="https://download.pytorch.org/whl/cu124",
        )

    @pytest.mark.parametrize("key", [IMAGE_FORMAT_ENV, FRAMEWORK_VERSION_ENV])
    def test_config_env_cannot_change_the_fixed_keys(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        key: str,
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        with pytest.raises(ValueError, match=key):
            resolve_image_plan(
                _config(env={key: "override"}),
                project=project,
                work_dir=tmp_path / "work",
            )

    def test_config_env_may_restate_a_fixed_key_value(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The release record's [image.env] example restates the format version.
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        plan = resolve_image_plan(
            _config(env={IMAGE_FORMAT_ENV: IMAGE_FORMAT}),
            project=project,
            work_dir=tmp_path / "work",
        )

        assert plan.env[IMAGE_FORMAT_ENV] == IMAGE_FORMAT
        assert plan.env[FRAMEWORK_VERSION_ENV] == __version__

    def test_secret_guard_rejects_credential_names(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch)
        _stub_framework_pypi(monkeypatch)

        with pytest.raises(ValueError, match="credentials"):
            resolve_image_plan(
                _config(env={"GH_TOKEN": "not-logged"}),
                project=project,
                work_dir=tmp_path / "work",
            )

    def test_logs_one_info_line_per_check_without_values(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        project = _demo_project(tmp_path)
        _stub_local_dependencies(monkeypatch, external=("polars==1",))
        _stub_framework_pypi(monkeypatch)
        caplog.set_level(logging.INFO, logger="neurogen.image.resolve")

        resolve_image_plan(
            _config(env={"DATASET_URL": "https://example.invalid/data"}),
            project=project,
            work_dir=tmp_path / "work",
        )

        text = caplog.text
        assert "framework check:" in text
        assert "project check:" in text
        assert "project source check:" in text
        assert "requirements check:" in text
        assert "cuda check:" in text
        assert "tag check:" in text
        assert "secret check:" in text
        assert "https://example.invalid/data" not in text
        assert "polars==1" not in text
