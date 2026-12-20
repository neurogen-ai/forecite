"""Write the image build context and its manifest for ``neurogen image export``.

The image output directory holds ``image.manifest.json`` next to a
``context/`` directory with the ``Dockerfile``, the fixed ``.dockerignore``,
the wheels, and the requirements file when the plan carries one. The root is
staged in a sibling temporary directory and renamed into place, and the
manifest is written last, so a failed write never leaves a partial root
claiming a complete build.

Import-light: the standard library plus value-only plan and wheel helpers at
module scope, so writing a context never imports the training stack or a
provider SDK.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

from neurogen.image.dockerfile import (
    INSTALL_ORDER,
    render_dockerfile,
    render_dockerignore,
)
from neurogen.image.plan import (
    IMAGE_FORMAT,
    ImagePlan,
    accelerator,
    cuda_build_env,
)
from neurogen.image.wheels import wheel_sha256

#: Name of the directory holding the Docker build context.
CONTEXT_DIR = "context"
#: Name of the directory inside the context holding the project source.
SOURCE_DIR = "source"
#: Name of the manifest file written next to the context directory.
MANIFEST_NAME = "image.manifest.json"
#: Parent directory used when ``--output`` is not supplied.
DEFAULT_OUTPUT_PARENT = Path("dist/images")

_REQUIREMENTS_NAME = "requirements.txt"
_FILE_MODE = 0o644
_DIR_MODE = 0o755
_SAFE_IMAGE_TAG = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")


def _requirements_text(plan: ImagePlan) -> str | None:
    """Return the ``requirements.txt`` content, or ``None`` without a source."""
    if plan.requirements is None:
        return None
    return "\n".join(plan.requirements.entries) + "\n"


def _wheel_fields(wheel: Path | None) -> dict[str, Any]:
    """Return the manifest ``wheel`` and ``sha256`` fields for ``wheel``."""
    if wheel is None:
        return {"wheel": None, "sha256": None}
    return {"wheel": Path(wheel).name, "sha256": wheel_sha256(Path(wheel))}


def _source_fields(plan: ImagePlan) -> dict[str, Any] | None:
    """Return the manifest ``source`` object, or ``None`` without a snapshot."""
    snapshot = plan.project.snapshot
    if snapshot is None:
        return None
    return {
        "path": SOURCE_DIR,
        "files": snapshot.files,
        "bytes": snapshot.bytes,
        "sha256": snapshot.digest,
        "excluded": list(snapshot.excluded),
    }


def render_manifest(
    plan: ImagePlan,
    reference: str,
    *,
    env_names: tuple[str, ...] = (),
    label_names: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Render the manifest for ``plan`` and its image ``reference``.

    Keys follow a fixed order, filenames are relative, and no timestamp,
    absolute path, config byte, or secret value enters the document. Identical
    inputs therefore produce an identical manifest. ``requirements.sha256`` is
    the digest of the exact ``requirements.txt`` bytes.
    """
    requirements_text = _requirements_text(plan)
    if plan.requirements is None or requirements_text is None:
        requirements: dict[str, Any] | None = None
    else:
        requirements = {
            "source": plan.requirements.kind,
            "sha256": hashlib.sha256(
                requirements_text.encode("utf-8")
            ).hexdigest(),
        }

    framework_wheel = (
        None if plan.framework.kind == "pypi" else plan.framework.wheel
    )
    return {
        "schema_version": int(IMAGE_FORMAT),
        "image": reference,
        "platform": plan.platform,
        "framework": {
            "source": plan.framework.kind,
            "version": plan.framework.version,
            **_wheel_fields(framework_wheel),
        },
        "project": {
            "name": plan.project.name,
            "version": plan.project.version,
            "mode": plan.project.mode,
            **_wheel_fields(plan.project.wheel),
            "source": _source_fields(plan),
        },
        "requirements": requirements,
        "python_version": plan.python_version,
        "torch_version": None if plan.torch is None else plan.torch.version,
        "accelerator": accelerator(plan.torch),
        "cuda": (
            None
            if plan.cuda is None
            else {
                "version": plan.cuda.version,
                "home": plan.cuda.home,
                "architectures": list(plan.cuda.architectures),
                "max_jobs": plan.cuda.max_jobs,
                "build_env_keys": sorted(cuda_build_env(plan)),
            }
        ),
        "mamba": (
            None
            if plan.mamba is None
            else {
                "packages": list(plan.mamba.packages),
                "no_build_isolation": plan.mamba.no_build_isolation,
            }
        ),
        "base_image": plan.base_image,
        "install_order": list(INSTALL_ORDER),
        "env_keys": list(env_names),
        "label_keys": list(label_names),
    }


def _write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` with the file mode the context promises."""
    path.write_bytes(data)
    path.chmod(_FILE_MODE)


def _copy_wheel(source: Path, destination: Path) -> None:
    """Copy a wheel into the context, preserving its basename and file mode."""
    shutil.copyfile(source, destination)
    destination.chmod(_FILE_MODE)


def _wheel_sources(plan: ImagePlan) -> dict[str, Path]:
    """Return the context wheel basename to source path, rejecting collisions."""
    wheels: dict[str, Path] = {}
    sources: list[Path] = []
    if plan.framework.kind != "pypi" and plan.framework.wheel is not None:
        sources.append(Path(plan.framework.wheel))
    if plan.project.snapshot is None:
        raise ValueError(
            f"project {plan.project.name!r} has no source snapshot; resolve "
            "the image plan before writing the context"
        )
    sources.extend(Path(wheel) for wheel in plan.project.local_wheels)
    for source in sources:
        if source.name in wheels:
            raise ValueError(
                f"image build context wheels collide on {source.name!r}; "
                "wheel filenames must be unique"
            )
        wheels[source.name] = source
    return wheels


def _copy_source_tree(source: Path, destination: Path) -> None:
    """Copy a staged snapshot tree, preserving the modes it recorded.

    The snapshot contains only regular files and directories, so a symlink or
    special file here means the caller built the plan by hand; reject it instead
    of following it out of the staged tree.
    """
    source = Path(source)
    destination.mkdir(parents=True, exist_ok=False)
    with os.scandir(source) as entries:
        for entry in sorted(entries, key=lambda item: item.name):
            target = destination / entry.name
            if entry.is_symlink():
                raise ValueError(
                    f"project source snapshot {entry.path} is a symlink; "
                    "snapshot_project resolves symlinks before staging"
                )
            if entry.is_dir(follow_symlinks=False):
                _copy_source_tree(Path(entry.path), target)
            elif entry.is_file(follow_symlinks=False):
                shutil.copy2(entry.path, target)
            else:
                raise ValueError(
                    f"project source snapshot {entry.path} is not a regular "
                    "file or directory"
                )
    shutil.copystat(source, destination)


def _write_context(
    plan: ImagePlan,
    root: Path,
    reference: str,
    *,
    env_names: tuple[str, ...],
    label_names: tuple[str, ...],
) -> None:
    """Write the context tree under ``root`` and the manifest last."""
    context = root / CONTEXT_DIR
    context.mkdir()
    context.chmod(_DIR_MODE)

    _write_bytes(context / "Dockerfile", render_dockerfile(plan).encode("utf-8"))
    _write_bytes(
        context / ".dockerignore", render_dockerignore().encode("utf-8")
    )
    requirements_text = _requirements_text(plan)
    if requirements_text is not None:
        _write_bytes(
            context / _REQUIREMENTS_NAME, requirements_text.encode("utf-8")
        )
    for name, source in _wheel_sources(plan).items():
        _copy_wheel(source, context / name)
    if plan.project.snapshot is not None:
        _copy_source_tree(plan.project.snapshot.root, context / SOURCE_DIR)

    manifest = render_manifest(
        plan, reference, env_names=env_names, label_names=label_names
    )
    document = json.dumps(manifest, indent=2) + "\n"
    _write_bytes(root / MANIFEST_NAME, document.encode("utf-8"))


def _swap_into_place(staging: Path, output: Path) -> None:
    """Rename ``staging`` to ``output``, replacing an existing root safely."""
    if not output.exists():
        staging.rename(output)
        return
    backup = output.parent / f".{output.name}.replaced-{uuid.uuid4().hex}"
    output.rename(backup)
    try:
        staging.rename(output)
    except BaseException:
        backup.rename(output)
        raise
    shutil.rmtree(backup)


def image_directory_name(reference: str) -> str:
    """Return the tag part of ``reference`` as a directory name.

    The tag is the per-image variant key, so exports of different tags collect
    under the same parent. The tag is restricted to the Docker tag alphabet so
    a user-supplied exact reference cannot escape the output parent.
    """
    last_slash = reference.rfind("/")
    tag_separator = reference.rfind(":")
    if tag_separator <= last_slash:
        raise ValueError(
            f"image reference {reference!r} cannot be used as an output "
            "directory; it does not end in a tag"
        )
    tag = reference[tag_separator + 1 :]
    if not _SAFE_IMAGE_TAG.fullmatch(tag):
        raise ValueError(
            f"image tag {tag!r} cannot be used as an output directory; use "
            "letters, digits, '.', '_', or '-'"
        )
    return tag


def image_output_directory(parent: Path, reference: str) -> Path:
    """Return the image directory below ``parent`` for ``reference``."""
    return Path(parent) / image_directory_name(reference)


def _check_output_root(output: Path) -> None:
    """Reject an ``--output`` that cannot be staged below the working directory.

    A bare ``.`` or ``/`` has no basename, so the staging directory prefix
    would be empty and the write fails with a bare :class:`OSError`. Staging
    also renames a sibling of the output root, so an output that is the
    working directory or one of its ancestors would move or replace the tree
    the command is reading from.
    """
    if not output.name:
        raise ValueError(
            "--output must name a directory below the working directory, not "
            f"{str(output)!r}"
        )
    resolved = output.expanduser().resolve()
    working = Path.cwd().resolve()
    if resolved == working or resolved in working.parents:
        raise ValueError(
            "--output must name a directory below the working directory, not "
            f"{str(output)!r}"
        )


def write_image_context(
    plan: ImagePlan,
    *,
    reference: str,
    output: Path,
    force: bool = False,
    env_names: tuple[str, ...] = (),
    label_names: tuple[str, ...] = (),
) -> Path:
    """Write the build context and manifest for ``plan`` into ``output``.

    ``output`` is the exact output root. A non-empty root requires ``force``.
    The tree is staged in a sibling temporary directory and renamed into place,
    so a failure leaves any previous root untouched. Returns ``output``.
    """
    output = Path(output)
    _check_output_root(output)
    if output.exists():
        if not output.is_dir():
            raise ValueError(f"output root {output} is not a directory")
        if any(output.iterdir()) and not force:
            raise ValueError(
                f"output root {output} is not empty; pass --force to replace it"
            )
    output.parent.mkdir(parents=True, exist_ok=True)

    staging = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent)
    )
    try:
        _write_context(
            plan,
            staging,
            reference,
            env_names=env_names,
            label_names=label_names,
        )
        staging.chmod(_DIR_MODE)
        _swap_into_place(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return output


__all__ = [
    "CONTEXT_DIR",
    "DEFAULT_OUTPUT_PARENT",
    "MANIFEST_NAME",
    "SOURCE_DIR",
    "image_directory_name",
    "image_output_directory",
    "render_manifest",
    "write_image_context",
]
