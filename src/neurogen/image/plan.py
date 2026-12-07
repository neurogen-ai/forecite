"""Provider-neutral image plan for ``neurogen image export``.

The plan is the single description the build context, the generated
``Dockerfile``, and the manifest all render from. It carries values only:
wheel paths, versions, and the image inputs. Nothing here writes a file, so
the plan is cheap to build and to test.

Import-light: the standard library plus import-light neurogen package helpers
at module scope, so ``import neurogen.image`` never pulls the training stack or
a provider SDK.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from neurogen.image.dependencies import normalize_distribution
from neurogen.image.source import ProjectSnapshot
from neurogen.project import MARKER_NAME

#: Filename of the generated project marker copied into the image context.
PROJECT_MARKER_NAME = MARKER_NAME
#: Target platform applied when a plan does not name one.
DEFAULT_PLATFORM = "linux/amd64"
#: Image env key carrying the build-context format version.
IMAGE_FORMAT_ENV = "NEUROGEN_IMAGE_FORMAT"
#: Image env key carrying the framework version baked into the image.
FRAMEWORK_VERSION_ENV = "NEUROGEN_FRAMEWORK_VERSION"
#: Fixed format version of the generated build context and its manifest.
IMAGE_FORMAT = "1"

_PYTHON_VERSION = re.compile(r"[0-9]+\.[0-9]+")
# Any ``scheme://...`` run inside a value; userinfo is judged per match so a
# value that merely contains an ``@`` is not mistaken for credentials.
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://[^\s\"'<>]+")
_CREDENTIAL_SUFFIXES = ("_TOKEN", "_SECRET", "_PASSWORD", "_KEY")
_AWS_PREFIX = "AWS_"

_MISSING_SECTION = (
    "neurogen image export requires an [image] section in the machine settings "
    "document; add [image] with base_image and python_version (or pass "
    "--settings)"
)


@dataclass(frozen=True)
class FrameworkSource:
    """Where the ``neurogen`` wheel installed into the image comes from.

    ``kind`` is ``"checkout"`` (a local source tree built into a wheel),
    ``"wheel"`` (an explicit wheel), or ``"pypi"`` (a pinned requirement with
    no wheel to copy). ``wheel`` is set for the two wheel kinds and
    ``requirement`` only for ``"pypi"``.
    """

    kind: str
    version: str
    wheel: Path | None = None
    requirement: str | None = None


@dataclass(frozen=True)
class ProjectSource:
    """The project whose wheel the image installs.

    A project is always present: there is no framework-only image. ``wheel``
    stays ``None`` only while the plan is being resolved. ``local_wheels``
    holds the built local-dependency wheels, which install before the project
    wheel. ``mode`` is ``"wheel"`` for a wheel install and selects the other
    project-copy modes; ``snapshot`` carries the staged project tree when the
    plan copies sources instead of installing a wheel.
    """

    name: str
    version: str
    root: Path
    wheel: Path | None = None
    local_wheels: tuple[Path, ...] = ()
    snapshot: ProjectSnapshot | None = None
    mode: str = "wheel"
    #: Importable project package named by the project marker, and the module
    #: its experiments live in. The image writes these to a generated marker
    #: so bare experiment names resolve inside the container.
    package: str = ""
    experiments: str = ""


@dataclass(frozen=True)
class TorchSpec:
    """Pinned torch version and, for a local tag, its wheel index."""

    version: str
    index_url: str | None = None


@dataclass(frozen=True)
class RequirementSource:
    """Project requirements: generated from the manifest or an explicit file."""

    kind: str
    path: Path | None = None
    entries: tuple[str, ...] = ()


@dataclass(frozen=True)
class ImagePlan:
    """Every input the image build context is rendered from."""

    framework: FrameworkSource
    project: ProjectSource
    python_version: str
    base_image: str
    platform: str
    torch: TorchSpec | None = None
    requirements: RequirementSource | None = None
    apt_packages: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class ImageConfig:
    """Typed view of the ``[image]`` machine-settings section.

    ``torch_version`` and ``torch_index_url`` are ``None`` when unset, so an
    image built without a torch pin carries no torch layer at all.
    ``exclude`` holds extra project-snapshot exclusion patterns; the snapshot
    defaults always apply.
    """

    base_image: str
    python_version: str
    platform: str = DEFAULT_PLATFORM
    torch_version: str | None = None
    torch_index_url: str | None = None
    apt_packages: tuple[str, ...] = ()
    requirements: str | None = None
    exclude: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)


def torch_pin(torch: TorchSpec) -> str:
    """Return the ``torch==<version>`` requirement for ``torch``."""
    return f"torch=={torch.version}"


def _index_accelerator(index_url: str) -> str:
    """Return the last path segment of ``index_url`` (``.../whl/cu124``).

    The query and fragment are dropped: a private index may carry a token
    there, and neither belongs in an image tag.
    """
    try:
        path = urlsplit(index_url).path
    except ValueError:
        path = index_url
    tail = path.rstrip("/").rsplit("/", 1)[-1]
    return tail or "cpu"


def accelerator(torch: TorchSpec | None) -> str:
    """Return the accelerator recorded in the tag: ``cu124``, ``rocm6.2``, ``cpu``.

    The torch local tag wins, then the torch wheel index, then a CPU default.
    """
    if torch is None:
        return "cpu"
    if "+" in torch.version:
        local = torch.version.rsplit("+", 1)[1]
        if local:
            return local
    if torch.index_url:
        return _index_accelerator(torch.index_url)
    return "cpu"


def _torch_tag(torch: TorchSpec) -> str:
    """Return ``torch<public version>-<accelerator>``.

    A local tag such as ``+cu124`` becomes the accelerator suffix, so
    ``2.6.0+cu124`` tags as ``torch2.6.0-cu124`` exactly once.
    """
    public = torch.version.split("+", 1)[0] or torch.version
    return f"torch{public}-{accelerator(torch)}"


def image_tag(plan: ImagePlan) -> str:
    """Return the generated image tag for ``plan``.

    ``<framework>-py<python>`` with ``-torch<version>-<accelerator>`` appended
    when a torch pin is configured. A non-default platform appends its
    architecture, so ``linux/arm64`` yields a ``-arm64`` suffix.
    """
    parts = [plan.framework.version, f"py{plan.python_version}"]
    if plan.torch is not None:
        parts.append(_torch_tag(plan.torch))
    tag = "-".join(parts)
    if plan.platform != DEFAULT_PLATFORM:
        tag = f"{tag}-{plan.platform.rsplit('/', 1)[-1]}"
    return tag


def default_repository(plan: ImagePlan) -> str:
    """Return the default repository: the normalised project name plus ``-image``."""
    return f"{normalize_distribution(plan.project.name)}-image"


def image_reference(plan: ImagePlan, tag: str = "") -> str:
    """Return the image reference for ``plan`` and the ``--tag`` value.

    An empty ``tag`` uses the default repository and the generated tag. A
    ``tag`` whose last path segment contains ``:`` is an exact reference and is
    returned unchanged. Anything else is a repository prefix: the default
    repository and generated tag are appended to it.
    """
    if not tag:
        return f"{default_repository(plan)}:{image_tag(plan)}"
    if ":" in tag.rsplit("/", 1)[-1]:
        return tag
    return f"{tag.rstrip('/')}/{default_repository(plan)}:{image_tag(plan)}"


def _has_userinfo(value: str) -> bool:
    """Return whether ``value`` embeds a ``scheme://user[:pass]@host`` URL."""
    for match in _URL.finditer(value):
        try:
            parts = urlsplit(match.group(0))
        except ValueError:
            continue
        if "@" in parts.netloc:
            return True
    return False


def _credential_name(name: str) -> bool:
    upper = name.upper()
    return upper.startswith(_AWS_PREFIX) or upper.endswith(_CREDENTIAL_SUFFIXES)


def check_image_secrets(plan: ImagePlan) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Reject credentials and URL userinfo in the plan's emitted strings.

    Returns the sorted env and label names so the manifest records which names
    the image carries. Values are never recorded and never appear in a
    message. Raises :class:`ValueError` for a credential-looking env or label
    name with a non-empty value, or for URL userinfo in an env value, a label
    value, a requirements entry, the torch index URL, or the base image.
    """
    offenders = sorted(
        {
            name
            for table in (plan.env, plan.labels)
            for name, value in table.items()
            if value and _credential_name(name)
        }
    )
    if offenders:
        raise ValueError(
            "image env and label keys must not carry credentials; rename or "
            f"drop: {offenders}"
        )

    for name in sorted(plan.env):
        if _has_userinfo(plan.env[name]):
            raise ValueError(
                f"image env key {name!r} must not contain URL userinfo"
            )
    for name in sorted(plan.labels):
        if _has_userinfo(plan.labels[name]):
            raise ValueError(
                f"image label key {name!r} must not contain URL userinfo"
            )
    if plan.requirements is not None:
        for entry in plan.requirements.entries:
            if _has_userinfo(entry):
                raise ValueError(
                    "image requirements entry must not contain URL userinfo"
                )
    if plan.torch is not None and plan.torch.index_url is not None:
        if _has_userinfo(plan.torch.index_url):
            raise ValueError(
                "image torch_index_url must not contain URL userinfo"
            )
    if _has_userinfo(plan.base_image):
        raise ValueError("image base_image must not contain URL userinfo")

    return tuple(sorted(plan.env)), tuple(sorted(plan.labels))


def image_env(plan: ImagePlan) -> dict[str, str]:
    """Return the fixed image env: the format version and framework version.

    The two keys are fixed, so the resolver merges them under any user env
    (``plan.env`` is expected to already carry them for the manifest's
    ``env_keys``). Renderers merge ``{**image_env(plan), **plan.env}`` so a
    plan built by hand cannot drop or duplicate them.
    """
    return {
        IMAGE_FORMAT_ENV: IMAGE_FORMAT,
        FRAMEWORK_VERSION_ENV: plan.framework.version,
    }


def image_labels(plan: ImagePlan) -> dict[str, str]:
    """Return the image labels the plan carries."""
    return dict(plan.labels)


def _string_table(raw: Any, *, name: str) -> dict[str, str]:
    """Validate one ``[image].<name>`` KEY = "value" table."""
    if not isinstance(raw, dict):
        raise ValueError(
            f'[image].{name} must be a table of KEY = "value" pairs'
        )
    for key, value in raw.items():
        if not isinstance(key, str) or not key:
            raise ValueError(
                f"[image].{name} keys must be quoted non-empty strings, got "
                f"{key!r}"
            )
        if isinstance(value, dict):
            raise ValueError(
                f"[image].{name} values must be strings; a TOML dotted key "
                "creates a nested table, so the key must be quoted to stay "
                f'one key: "org.opencontainers.image.source" = "..." (not {key!r})'
            )
        if not isinstance(value, str):
            raise ValueError(
                f"[image].{name} values must be strings, got {key!r} = "
                f"{type(value).__name__}"
            )
    return dict(raw)


def validate_image_config(config: ImageConfig) -> None:
    """Validate every field of a typed :class:`ImageConfig`.

    The section parser and the CLI overrides both end in this check, so a
    value that came from ``--python``, ``--torch``, or a defaulted field is
    held to the same rules as the ``[image]`` table. Raises
    :class:`ValueError` naming the ``[image]`` key and the offending value.
    """
    if not isinstance(config.base_image, str) or not config.base_image:
        raise ValueError("[image].base_image must be a non-empty string")

    if not isinstance(config.python_version, str) or not _PYTHON_VERSION.fullmatch(
        config.python_version
    ):
        raise ValueError(
            "[image].python_version must look like '3.12', got "
            f"{config.python_version!r}"
        )

    torch_version = config.torch_version
    if torch_version is not None and (
        not isinstance(torch_version, str) or not torch_version
    ):
        raise ValueError(
            "[image].torch_version must be a non-empty string or omitted"
        )
    torch_index_url = config.torch_index_url
    if torch_index_url is not None and (
        not isinstance(torch_index_url, str) or not torch_index_url
    ):
        raise ValueError(
            "[image].torch_index_url must be a non-empty string or omitted"
        )
    if torch_version is not None and "+" in torch_version and not torch_index_url:
        raise ValueError(
            f"[image].torch_version {torch_version!r} carries a local tag, so "
            "pip cannot resolve it from its default index. Set "
            "[image].torch_index_url (for example "
            "https://download.pytorch.org/whl/cu124) or use a PyPI version "
            "without a '+' tag."
        )

    if not isinstance(config.platform, str) or not config.platform:
        raise ValueError("[image].platform must be a non-empty string")

    requirements = config.requirements
    if requirements is not None and (
        not isinstance(requirements, str) or not requirements
    ):
        raise ValueError(
            "[image].requirements must be a non-empty string or omitted"
        )

    apt_packages = config.apt_packages
    if not isinstance(apt_packages, tuple) or any(
        not isinstance(package, str) or not package for package in apt_packages
    ):
        raise ValueError("[image].apt_packages must be a list of package names")

    exclude = config.exclude
    if not isinstance(exclude, tuple) or any(
        not isinstance(pattern, str) or not pattern for pattern in exclude
    ):
        raise ValueError("[image].exclude must be a list of non-empty patterns")

    _string_table(config.env, name="env")
    _string_table(config.labels, name="labels")


def image_config_from_section(raw: dict[str, Any]) -> ImageConfig:
    """Build a typed :class:`ImageConfig` from the raw ``[image]`` table.

    A missing section is an error rather than a set of defaults: the image
    inputs are independent of ``[runtime.modal]``, so silently inheriting
    Modal's torch pin or base image would build an image nobody configured.
    """
    if not isinstance(raw, dict) or not raw:
        raise ValueError(_MISSING_SECTION)

    known = {f.name for f in dataclasses.fields(ImageConfig)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"Unknown keys in [image]: {unknown}")

    apt_packages = raw.get("apt_packages", [])
    if not isinstance(apt_packages, list) or any(
        not isinstance(package, str) or not package for package in apt_packages
    ):
        raise ValueError("[image].apt_packages must be a list of package names")

    exclude = raw.get("exclude", [])
    if not isinstance(exclude, list) or any(
        not isinstance(pattern, str) or not pattern for pattern in exclude
    ):
        raise ValueError("[image].exclude must be a list of non-empty patterns")

    config = ImageConfig(
        base_image=raw.get("base_image"),
        python_version=raw.get("python_version"),
        platform=raw.get("platform", DEFAULT_PLATFORM),
        torch_version=raw.get("torch_version"),
        torch_index_url=raw.get("torch_index_url"),
        apt_packages=tuple(apt_packages),
        requirements=raw.get("requirements"),
        exclude=tuple(exclude),
        env=raw.get("env", {}),
        labels=raw.get("labels", {}),
    )
    validate_image_config(config)
    return config


__all__ = [
    "DEFAULT_PLATFORM",
    "FRAMEWORK_VERSION_ENV",
    "IMAGE_FORMAT",
    "IMAGE_FORMAT_ENV",
    "FrameworkSource",
    "ImageConfig",
    "ImagePlan",
    "ProjectSource",
    "RequirementSource",
    "TorchSpec",
    "accelerator",
    "check_image_secrets",
    "default_repository",
    "image_config_from_section",
    "image_env",
    "image_labels",
    "image_reference",
    "image_tag",
    "torch_pin",
    "validate_image_config",
]
