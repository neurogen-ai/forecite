"""``neurogen image export``: write a portable Docker build context.

The command resolves the project (or the root ``--project``), reads the
``[image]`` machine-settings section, applies the CLI overrides, and renders
the context and manifest from the resulting plan. It never invokes a builder
and never pushes: the image output directory holds everything ``docker build``
needs.

Import-light on purpose: the standard library, typer, and the import-light
``neurogen.project``, ``neurogen.config.env``, and ``neurogen.image`` modules,
so ``import neurogen.cli`` stays free of ``modal``, ``docker``, and the
training stack.
"""

from __future__ import annotations

import dataclasses
import glob
import tempfile
from logging import getLogger
from pathlib import Path

import typer

from neurogen.config.env import load_env_for_ctx
from neurogen.image.context import (
    CONTEXT_DIR,
    DEFAULT_OUTPUT_PARENT,
    MANIFEST_NAME,
    image_output_directory,
    write_image_context,
)
from neurogen.image.plan import (
    CudaSpec,
    ImageConfig,
    ImagePlan,
    MambaSpec,
    check_image_secrets,
    image_config_from_section,
    image_reference,
)
from neurogen.image.resolve import MISSING_PROJECT, resolve_image_plan
from neurogen.project import resolve_project

logger = getLogger(__name__)

app = typer.Typer(
    pretty_exceptions_enable=False,
    no_args_is_help=True,
)


def _parse_pairs(name: str, values: list[str]) -> dict[str, str]:
    """Parse repeatable ``--<name> KEY=VALUE`` options.

    Later occurrences win, so a value passed twice uses the last one. An empty
    key or a missing ``=`` is a usage error naming the option.
    """
    parsed: dict[str, str] = {}
    for value in values:
        key, separator, item = value.partition("=")
        if not separator:
            raise typer.BadParameter(
                f"--{name} expects KEY=VALUE, got {value!r}"
            )
        if not key:
            raise typer.BadParameter(
                f"--{name} expects KEY=VALUE with a non-empty KEY, got "
                f"{value!r}"
            )
        parsed[key] = item
    return parsed


def _apply_overrides(
    config: ImageConfig,
    *,
    python_version: str | None,
    base_image: str | None,
    torch_version: str | None,
    torch_index_url: str | None,
    platform: str | None,
    apt_packages: list[str],
    exclude: list[str],
    cuda_version: str | None,
    cuda_home: str | None,
    cuda_arch: list[str],
    cuda_max_jobs: int | None,
    mamba_packages: list[str],
    mamba_no_build_isolation: bool | None,
    env: dict[str, str],
    labels: dict[str, str],
) -> ImageConfig:
    """Return ``config`` with the CLI scalars, lists, and tables applied.

    A CLI scalar replaces the section value only when the flag was supplied.
    ``--apt-package``, ``--exclude``, ``--cuda-arch``, and ``--mamba-package``
    replace the section list when supplied, while ``--env`` and ``--label``
    merge key by key with the CLI winning. CUDA and mamba flags update the
    nested ``[image.cuda]`` and ``[image.mamba]`` objects without disturbing
    their unset fields.
    """
    changes: dict[str, object] = {}
    if python_version is not None:
        changes["python_version"] = python_version
    if base_image is not None:
        changes["base_image"] = base_image
    if torch_version is not None:
        changes["torch_version"] = torch_version
    if torch_index_url is not None:
        changes["torch_index_url"] = torch_index_url
    if platform is not None:
        changes["platform"] = platform
    if apt_packages:
        changes["apt_packages"] = tuple(apt_packages)
    if exclude:
        changes["exclude"] = tuple(exclude)
    cuda_changes: dict[str, object] = {}
    if cuda_version is not None:
        cuda_changes["version"] = cuda_version
    if cuda_home is not None:
        cuda_changes["home"] = cuda_home
    if cuda_arch:
        cuda_changes["architectures"] = tuple(cuda_arch)
    if cuda_max_jobs is not None:
        cuda_changes["max_jobs"] = cuda_max_jobs
    if cuda_changes:
        changes["cuda"] = dataclasses.replace(
            config.cuda or CudaSpec(), **cuda_changes
        )

    mamba_changes: dict[str, object] = {}
    if mamba_packages:
        mamba_changes["packages"] = tuple(mamba_packages)
    if mamba_no_build_isolation is not None:
        mamba_changes["no_build_isolation"] = mamba_no_build_isolation
    if mamba_changes:
        changes["mamba"] = dataclasses.replace(
            config.mamba or MambaSpec(), **mamba_changes
        )
    if env:
        changes["env"] = {**config.env, **env}
    if labels:
        changes["labels"] = {**config.labels, **labels}
    return dataclasses.replace(config, **changes) if changes else config


def _generated_output_excludes(
    project_root: Path, output_parent: Path
) -> tuple[str, ...]:
    """Return snapshot excludes scoped to ``output_parent``.

    The patterns are scoped to the output parent and cover the context
    directory and manifest of every image directory below it, plus the staging
    and replacement directories the writer creates there. They are returned
    only when the output parent is a proper descendant of the project root, so
    a project directory or file that merely shares a generated name is kept.
    An outside or equal output parent returns no patterns: the former cannot
    appear in the snapshot, and the latter is rejected by the export command.
    """
    root = Path(project_root).expanduser().resolve()
    parent = Path(output_parent).expanduser().resolve()
    if parent == root:
        return ()
    try:
        relative = parent.relative_to(root)
    except ValueError:
        return ()
    prefix = glob.escape(relative.as_posix())
    return (
        f"{prefix}/*/{CONTEXT_DIR}",
        f"{prefix}/*/{MANIFEST_NAME}",
        f"{prefix}/.*.tmp-*",
        f"{prefix}/.*.replaced-*",
    )


def _summary(plan: ImagePlan, reference: str, output: Path) -> list[str]:
    """Return the export summary lines echoed after a successful write.

    One ``key: value`` line per resolved input, then the output paths and the
    exact ``docker build`` line the context is meant for.
    """
    framework = plan.framework
    project = plan.project
    requirements = plan.requirements
    framework_wheel = framework.wheel.name if framework.wheel else "-"
    project_wheel = project.wheel.name if project.wheel else "-"
    snapshot = project.snapshot
    source_detail = (
        "none"
        if snapshot is None
        else f"files={snapshot.files} bytes={snapshot.bytes}"
    )
    requirements_detail = (
        "none"
        if requirements is None
        else f"source={requirements.kind} entries={len(requirements.entries)}"
    )
    cuda = plan.cuda
    cuda_version = "-" if cuda is None or cuda.version is None else cuda.version
    cuda_home = "-" if cuda is None else cuda.home
    cuda_arch = (
        "-"
        if cuda is None or not cuda.architectures
        else ",".join(cuda.architectures)
    )
    cuda_max_jobs = (
        "-" if cuda is None or cuda.max_jobs is None else str(cuda.max_jobs)
    )
    mamba = plan.mamba
    mamba_packages = 0 if mamba is None else len(mamba.packages)
    mamba_isolation = (
        "-"
        if mamba is None
        else ("true" if mamba.no_build_isolation else "false")
    )
    return [
        (
            f"framework: source={framework.kind} version={framework.version} "
            f"wheel={framework_wheel}"
        ),
        (
            f"project: name={project.name} version={project.version} "
            f"mode={project.mode} wheel={project_wheel} source={source_detail}"
        ),
        f"requirements: {requirements_detail}",
        (
            f"cuda: version={cuda_version} home={cuda_home} arch={cuda_arch} "
            f"max_jobs={cuda_max_jobs}"
        ),
        (
            f"mamba: packages={mamba_packages} "
            f"no_build_isolation={mamba_isolation}"
        ),
        f"image: {reference}",
        f"platform: {plan.platform}",
        "secret check: ok",
        f"output: {output}",
        f"manifest: {output / MANIFEST_NAME}",
        f"docker build -t {reference} {output / CONTEXT_DIR}",
    ]


@app.command(name="export")
def export(
    ctx: typer.Context,
    output: Path = typer.Option(
        DEFAULT_OUTPUT_PARENT,
        "--output",
        "-o",
        show_default=True,
        help="Parent directory for image exports; each image is written to "
        "<output>/<tag>",
    ),
    framework: str = typer.Option(
        "auto",
        "--framework",
        help="Framework source: 'auto' builds a local checkout wheel or uses "
        "the running version from PyPI",
    ),
    framework_wheel: Path | None = typer.Option(
        None,
        "--framework-wheel",
        help="Use this prebuilt neurogen wheel instead of --framework auto",
    ),
    requirements: Path | None = typer.Option(
        None,
        "--requirements",
        help="Replace the requirements generated from pyproject.toml with "
        "this file",
    ),
    python_version: str | None = typer.Option(
        None,
        "--python",
        help="Image Python version, for example 3.12 (overrides "
        "\\[image].python_version)",
    ),
    base_image: str | None = typer.Option(
        None,
        "--base-image",
        help="Base image reference (overrides \\[image].base_image)",
    ),
    torch_version: str | None = typer.Option(
        None,
        "--torch",
        help="Torch version pin, for example 2.6.0+cu124 (overrides "
        "\\[image].torch_version)",
    ),
    torch_index_url: str | None = typer.Option(
        None,
        "--torch-index-url",
        help="Torch wheel index for the pin (overrides "
        "\\[image].torch_index_url)",
    ),
    platform: str | None = typer.Option(
        None,
        "--platform",
        help="Target platform, for example linux/amd64 or linux/arm64 "
        "(overrides \\[image].platform)",
    ),
    cuda_version: str | None = typer.Option(
        None,
        "--cuda-version",
        help="CUDA toolkit version, for example 12.4 (overrides "
        "\\[image.cuda].version)",
    ),
    cuda_home: str | None = typer.Option(
        None,
        "--cuda-home",
        help="CUDA toolkit container path, for example /usr/local/cuda "
        "(overrides \\[image.cuda].home)",
    ),
    cuda_arch: list[str] = typer.Option(
        [],
        "--cuda-arch",
        help="CUDA compute architecture for native kernels; repeat to add "
        "several. Replaces the \\[image.cuda].architectures list when "
        "supplied",
    ),
    cuda_max_jobs: int | None = typer.Option(
        None,
        "--cuda-max-jobs",
        help="Maximum parallel native compile jobs (overrides "
        "\\[image.cuda].max_jobs)",
    ),
    mamba_packages: list[str] = typer.Option(
        [],
        "--mamba-package",
        help="Python package to build against the CUDA torch install; repeat "
        "to add several. Replaces the \\[image.mamba].packages list when "
        "supplied",
    ),
    mamba_no_build_isolation: bool | None = typer.Option(
        None,
        "--mamba-no-build-isolation/--mamba-build-isolation",
        help="Use the image torch/CUDA when building mamba packages instead "
        "of an isolated build environment (overrides "
        "\\[image.mamba].no_build_isolation)",
    ),
    apt_packages: list[str] = typer.Option(
        [],
        "--apt-package",
        help="Extra apt package; repeat to add several. Replaces the "
        "\\[image].apt_packages list when supplied",
    ),
    exclude: list[str] = typer.Option(
        [],
        "--exclude",
        help="Project snapshot exclusion pattern; repeat to add several. "
        "Replaces the \\[image].exclude list when supplied",
    ),
    env: list[str] = typer.Option(
        [],
        "--env",
        help="Image env KEY=VALUE; repeat to add several. Merges with "
        "\\[image.env] and wins on a shared key",
    ),
    labels: list[str] = typer.Option(
        [],
        "--label",
        help="Image label KEY=VALUE; repeat to add several. Merges with "
        "\\[image.labels] and wins on a shared key",
    ),
    tag: str = typer.Option(
        "",
        "--tag",
        help="Repository prefix, or an exact repo:tag reference when the last "
        "path segment contains ':' (so a registry host with a port and no "
        "repository is used as the exact reference). Anything else is a "
        "repository prefix",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Replace a non-empty image output directory",
    ),
) -> None:
    """Export a Docker build context and manifest for the resolved project."""
    project = resolve_project()
    if project is None:
        raise typer.BadParameter(MISSING_PROJECT)
    project_root = project.root.expanduser().resolve()
    if Path(output).expanduser().resolve() == project_root:
        raise typer.BadParameter(
            f"--output must not be the project root {project_root}; choose a "
            "directory below it"
        )

    try:
        machine_env = load_env_for_ctx(ctx.find_root().obj)
        config = image_config_from_section(machine_env.image)
        config = _apply_overrides(
            config,
            python_version=python_version,
            base_image=base_image,
            torch_version=torch_version,
            torch_index_url=torch_index_url,
            platform=platform,
            apt_packages=apt_packages,
            exclude=exclude,
            cuda_version=cuda_version,
            cuda_home=cuda_home,
            cuda_arch=cuda_arch,
            cuda_max_jobs=cuda_max_jobs,
            mamba_packages=mamba_packages,
            mamba_no_build_isolation=mamba_no_build_isolation,
            env=_parse_pairs("env", env),
            labels=_parse_pairs("label", labels),
        )
        # --output may sit inside the project, so drop the generated artifacts
        # and leftover staging directories there without excluding the whole
        # output parent or matching their names elsewhere in the project.
        config = dataclasses.replace(
            config,
            exclude=tuple(
                dict.fromkeys(
                    (
                        *config.exclude,
                        *_generated_output_excludes(project.root, output),
                    )
                )
            ),
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    with tempfile.TemporaryDirectory(prefix="neurogen-image-") as tmp:
        work_dir = Path(tmp)
        try:
            plan = resolve_image_plan(
                config,
                project=project,
                framework=framework,
                framework_wheel=framework_wheel,
                requirements=requirements,
                work_dir=work_dir,
                logger=logger,
            )
            reference = image_reference(plan, tag)
            env_names, label_names = check_image_secrets(plan)
            image_output = image_output_directory(output, reference)
            image_output = write_image_context(
                plan,
                reference=reference,
                output=image_output,
                force=force,
                env_names=env_names,
                label_names=label_names,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

        for line in _summary(plan, reference, image_output):
            typer.echo(line)


if __name__ == "__main__":
    app()