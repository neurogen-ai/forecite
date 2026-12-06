"""Resolve the inputs of an image plan from a project and ``[image]`` settings.

The resolver turns configuration plus a resolved
:class:`neurogen.project.Project` into a complete
:class:`neurogen.image.plan.ImagePlan`: it checks the static project metadata,
selects the framework source, builds or stages the project and local
dependency wheels, and selects the requirements file. Everything that can fail
does so here, before any output directory is written.

``work_dir`` is required: the framework, project, and local dependency wheels
are built or staged into it, and the returned plan carries those paths. A
caller that deletes the directory before the plan is rendered invalidates the
plan, so the CLI owns the temporary directory for the whole invocation.

Import-light: the standard library plus already import-light ``neurogen``
helpers at module scope.
"""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from pathlib import Path

from neurogen import __version__
from neurogen.image.build import (
    build_local_dependency_wheels,
    build_project_wheels,
    stage_project_wheel,
)
from neurogen.image.dependencies import normalize_distribution
from neurogen.image.manifest import read_project_manifest
from neurogen.image.plan import (
    FrameworkSource,
    ImageConfig,
    ImagePlan,
    ProjectSource,
    RequirementSource,
    TorchSpec,
    check_image_secrets,
    image_env,
    image_tag,
    validate_image_config,
)
from neurogen.image.wheels import (
    build_wheel,
    distribution_source_root,
    read_wheel_metadata,
    wheel_contains_package,
)
from neurogen.project import Project

#: Project discovery failure shared with the CLI app.
MISSING_PROJECT = (
    "neurogen image export requires a project. Run it inside a project (one "
    "with neurogen.toml or a [tool.neurogen] pyproject table), or pass the "
    "root --project option."
)
_MISSING_WORK_DIR = (
    "image resolution needs a work_dir to build or stage the framework, "
    "project, and local dependency wheels; pass a temporary directory"
)
_EDITABLE = re.compile(r"^(?:-e|--editable)(?:\s|=|$)")
_DIRECT_REFERENCE = re.compile(r"\s@\s")
_PATH_PREFIXES = (".", "/", "~", "\\")
_FULL_GIT_SHA = re.compile(r"^[0-9a-fA-F]{40}$")
_USERINFO_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://[^\s\"'<>]*@")


def _shown(entry: str) -> str:
    """Return ``entry`` quoted, or a placeholder when it embeds credentials."""
    if _USERINFO_URL.search(entry):
        return "<credentialed URL>"
    return repr(entry)


def _check_requirement_entry(entry: str) -> None:
    """Reject a requirement the image build cannot install reproducibly.

    A local path, editable install, or direct reference would make the image
    depend on files outside its build context, and an unpinned git revision
    would make the same inputs install different code. The message names the
    entry, except when the entry is a credentialed URL: echoing it would print
    the credential.
    """
    shown = _shown(entry)
    if _EDITABLE.match(entry):
        raise ValueError(
            f"requirements entry {shown} is an editable install; image builds "
            "need index requirements such as 'polars==1.38.1'. Remove "
            "-e/--editable and pin a version."
        )
    tokens = entry.split(maxsplit=1)
    first_token = tokens[0] if tokens else ""
    if first_token.startswith("-"):
        raise ValueError(
            f"requirements entry {shown} is a pip option line; the image build "
            "resolves the standalone requirements file, so options such as -r, "
            "-c, -e, and --index-url are unsupported. Set the torch index with "
            "[image].torch_index_url and pin requirements such as "
            "'polars==1.38.1'."
        )
    if "git+" in entry or entry.startswith("git:"):
        reference = entry.split("#", 1)[0]
        revision = reference.rsplit("@", 1)[-1]
        if not _FULL_GIT_SHA.match(revision):
            raise ValueError(
                f"requirements entry {shown} is a git reference without a "
                "full 40-character commit SHA; pin the revision after '@' so "
                "the image build is reproducible."
            )
        return
    if _DIRECT_REFERENCE.search(entry) or "://" in entry:
        raise ValueError(
            f"requirements entry {shown} is a direct reference; image builds "
            "need index requirements such as 'polars==1.38.1'."
        )
    if entry.endswith(".whl") or entry.startswith(_PATH_PREFIXES) or (
        "/" in entry or "\\" in entry
    ):
        raise ValueError(
            f"requirements entry {shown} is a local path; image builds need "
            "index requirements such as 'polars==1.38.1'. Local dependency "
            "wheels are built from pyproject.toml and installed separately."
        )


def _read_requirements(path: Path) -> tuple[str, ...]:
    """Return the installable entries of a requirements file."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Cannot read requirements file {path}: {exc}") from exc
    entries: list[str] = []
    for raw in text.splitlines():
        if raw.lstrip().startswith("#"):
            continue
        line = re.split(r"\s#", raw, maxsplit=1)[0].strip()
        if line:
            entries.append(line)
    return tuple(entries)


def _explicit_requirements(path: Path) -> RequirementSource:
    if not path.is_file():
        raise ValueError(f"Requirements file not found: {path}")
    entries = _read_requirements(path)
    for entry in entries:
        _check_requirement_entry(entry)
    return RequirementSource(kind="explicit", path=path, entries=entries)


def _requirement_source(
    config: ImageConfig,
    project: Project,
    *,
    cli_requirements: Path | None,
    external: tuple[str, ...],
) -> RequirementSource:
    """Apply CLI > ``[image].requirements`` > generated precedence."""
    if cli_requirements is not None:
        return _explicit_requirements(Path(cli_requirements).expanduser().resolve())
    if config.requirements is not None:
        configured = Path(config.requirements).expanduser()
        if not configured.is_absolute():
            configured = project.root / configured
        return _explicit_requirements(configured.resolve())
    for entry in external:
        _check_requirement_entry(entry)
    return RequirementSource(kind="generated", entries=external)


def _explicit_framework_source(framework_wheel: Path) -> FrameworkSource:
    """Validate an explicit framework wheel against the running client."""
    wheel = Path(framework_wheel).expanduser().resolve()
    if not wheel.is_file():
        raise ValueError(f"Framework wheel not found: {wheel}")
    metadata = read_wheel_metadata(wheel)
    if normalize_distribution(metadata.name) != "neurogen":
        raise ValueError(
            f"--framework-wheel expects the neurogen framework wheel, but "
            f"{wheel.name} provides distribution {metadata.name!r}. Pass a "
            "project wheel with --project-wheel instead."
        )
    if metadata.version != __version__:
        raise ValueError(
            "the image must install the client version: framework wheel "
            f"{wheel.name} is neurogen {metadata.version} but this client is "
            f"{__version__}. Build the wheel from the installed checkout, or "
            "install the matching neurogen client."
        )
    return FrameworkSource(kind="wheel", version=metadata.version, wheel=wheel)


def _framework_source(
    framework_wheel: Path | None, work_dir: Path
) -> FrameworkSource:
    """Select an explicit wheel, the local checkout, or PyPI."""
    if framework_wheel is not None:
        return _explicit_framework_source(framework_wheel)

    source_root = distribution_source_root("neurogen")
    if source_root is not None:
        built = build_wheel(source_root, work_dir / "framework")
        metadata = read_wheel_metadata(built)
        if metadata.version != __version__:
            raise ValueError(
                "the image must install the client version: framework wheel "
                f"{built.name} is neurogen {metadata.version} but this "
                f"client is {__version__}. Build the wheel from the installed "
                "checkout, or install the matching neurogen client."
            )
        return FrameworkSource(
            kind="checkout", version=metadata.version, wheel=built
        )

    return FrameworkSource(
        kind="pypi",
        version=__version__,
        requirement=f"neurogen=={__version__}",
    )


def _project_wheels(
    project: Project, project_wheel: Path | None, work_dir: Path
):
    """Stage or build the project wheel and its local dependency wheels."""
    out_dir = work_dir / "project"
    if project_wheel is not None:
        canonical = stage_project_wheel(
            project, Path(project_wheel).expanduser(), out_dir=out_dir
        )
        local, external = build_local_dependency_wheels(project, out_dir=out_dir)
        return canonical, local, external
    wheels = build_project_wheels(project, out_dir=out_dir)
    return wheels.project, wheels.local, wheels.external


def _check_project_wheel(
    wheel: Path, *, expected_name: str, expected_version: str, package: str
) -> None:
    """Check the built or staged wheel against the static project manifest."""
    metadata = read_wheel_metadata(wheel)
    if normalize_distribution(metadata.name) != normalize_distribution(
        expected_name
    ):
        raise ValueError(
            f"Project wheel {wheel.name} provides distribution "
            f"{metadata.name!r}, not the project distribution "
            f"{expected_name!r}."
        )
    if metadata.version != expected_version:
        raise ValueError(
            f"Project wheel {wheel.name} is version {metadata.version!r} but "
            f"the project pyproject.toml declares {expected_version!r}. Bump "
            "the manifest version before building the image."
        )
    if package and not wheel_contains_package(wheel, package):
        raise ValueError(
            f"Wheel {wheel.name} does not contain the package {package!r} "
            "named in the project marker"
        )


def resolve_image_plan(
    config: ImageConfig,
    *,
    project: Project | None = None,
    framework: str = "auto",
    framework_wheel: Path | None = None,
    project_wheel: Path | None = None,
    requirements: Path | None = None,
    work_dir: Path | None = None,
    logger: logging.Logger | None = None,
) -> ImagePlan:
    """Resolve and validate every input of an image build.

    ``project`` comes from the CLI's project discovery. ``framework`` accepts
    ``"auto"`` only: a prebuilt framework wheel goes through
    ``framework_wheel``, which wins over the automatic checkout/PyPI choice.
    ``requirements`` replaces ``[image].requirements``, which replaces the
    requirements generated from ``pyproject.toml``. ``work_dir`` is required
    because the framework, project, and local dependency wheels are built or
    staged into it and the plan carries those paths.

    Raises :class:`ValueError` with a message naming the offending artefact for
    every failed check, including a credential found by
    :func:`neurogen.image.plan.check_image_secrets`. Logs one INFO line per
    check that ran; no line carries an env or label value.
    """
    if project is None:
        raise ValueError(MISSING_PROJECT)
    validate_image_config(config)
    if framework != "auto":
        raise ValueError(
            f"--framework expects 'auto', got {framework!r}; pass "
            "--framework-wheel for a prebuilt framework wheel"
        )
    if work_dir is None:
        raise ValueError(_MISSING_WORK_DIR)
    work_dir = Path(work_dir)

    log = logger if logger is not None else logging.getLogger(__name__)

    manifest = read_project_manifest(project)
    log.info(
        "project check: name=%s version=%s", manifest.name, manifest.version
    )

    framework_source = _framework_source(framework_wheel, work_dir)
    log.info(
        "framework check: kind=%s version=%s wheel=%s",
        framework_source.kind,
        framework_source.version,
        framework_source.wheel.name if framework_source.wheel else "-",
    )

    project_wheel_path, local_wheels, external = _project_wheels(
        project, project_wheel, work_dir
    )
    _check_project_wheel(
        project_wheel_path,
        expected_name=manifest.name,
        expected_version=manifest.version,
        package=project.package,
    )
    log.info(
        "project wheel check: wheel=%s local_wheels=%d",
        project_wheel_path.name,
        len(local_wheels),
    )

    requirements_source = _requirement_source(
        config,
        project,
        cli_requirements=requirements,
        external=external,
    )
    log.info(
        "requirements check: source=%s entries=%d",
        requirements_source.kind,
        len(requirements_source.entries),
    )

    torch = None
    if config.torch_version is not None:
        torch = TorchSpec(config.torch_version, config.torch_index_url)

    plan = ImagePlan(
        framework=framework_source,
        project=ProjectSource(
            name=manifest.name,
            version=manifest.version,
            root=project.root,
            wheel=project_wheel_path,
            local_wheels=tuple(local_wheels),
            package=project.package,
            experiments=project.experiments,
        ),
        python_version=config.python_version,
        base_image=config.base_image,
        platform=config.platform,
        torch=torch,
        requirements=requirements_source,
        apt_packages=tuple(config.apt_packages),
        env={},
        labels={},
    )
    fixed_env = image_env(plan)
    for key, value in config.env.items():
        if key in fixed_env and value != fixed_env[key]:
            raise ValueError(
                f"image env key {key!r} is fixed by the image format and "
                f"cannot be overridden with {value!r}; omit it or use "
                f"{fixed_env[key]!r}"
            )

    plan = replace(
        plan,
        env={**fixed_env, **config.env},
        labels={
            "org.opencontainers.image.title": manifest.name,
            "org.opencontainers.image.version": manifest.version,
            **config.labels,
        },
    )
    log.info(
        "tag check: tag=%s platform=%s", image_tag(plan), plan.platform
    )

    env_names, label_names = check_image_secrets(plan)
    log.info(
        "secret check: env_keys=%d label_keys=%d",
        len(env_names),
        len(label_names),
    )

    return plan


__all__ = ["MISSING_PROJECT", "resolve_image_plan"]
