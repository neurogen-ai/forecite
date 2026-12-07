"""Tests for the image build context writer and manifest (0.13.0).

The output root is ``image.manifest.json`` plus a ``context/`` directory. These
tests pin the tree, the file modes, the manifest fields and digests, the
deterministic ordering, and the staging/swap behaviour that keeps a failed
write from destroying a previous root.
"""

from __future__ import annotations

import hashlib
import json
import re
import stat
from pathlib import Path

import pytest

from neurogen.image import context as context_module
from neurogen.image.context import (
    CONTEXT_DIR,
    MANIFEST_NAME,
    image_output_directory,
    render_manifest,
    render_project_marker,
    write_image_context,
)
from neurogen.image.dockerfile import INSTALL_ORDER, render_dockerfile
from neurogen.image.dockerfile import render_dockerignore
from neurogen.image.plan import (
    PROJECT_MARKER_NAME,
    FrameworkSource,
    ImagePlan,
    ProjectSource,
    RequirementSource,
    TorchSpec,
)
from neurogen.image.source import ProjectSnapshot
from neurogen.image.wheels import wheel_sha256

FRAMEWORK_VERSION = "0.13.0"
FRAMEWORK_WHEEL_NAME = "neurogen-0.13.0-py3-none-any.whl"
PROJECT_WHEEL_NAME = "demo-0.1.0-py3-none-any.whl"
DEPENDENCY_WHEEL_NAME = "demo_utils-0.2.0-py3-none-any.whl"
REFERENCE = "demo-image:0.13.0-py3.12-torch2.6.0-cu124"
REQUIREMENT_ENTRIES = ("requests==2.32.3", "numpy>=1.26")
REQUIREMENTS_BYTES = ("\n".join(REQUIREMENT_ENTRIES) + "\n").encode("utf-8")


def _wheel(directory: Path, name: str, payload: bytes) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(payload)
    return path


def _plan(
    tmp_path: Path,
    *,
    framework: FrameworkSource | None = None,
    requirements: RequirementSource | None = None,
    local_wheels: tuple[Path, ...] = (),
    torch: TorchSpec | None = None,
    env: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
) -> ImagePlan:
    if framework is None:
        framework = FrameworkSource(
            kind="wheel",
            version=FRAMEWORK_VERSION,
            wheel=_wheel(
                tmp_path / "wheels", FRAMEWORK_WHEEL_NAME, b"framework-wheel"
            ),
        )
    project_wheel = _wheel(
        tmp_path / "wheels", PROJECT_WHEEL_NAME, b"project-wheel"
    )
    return ImagePlan(
        framework=framework,
        project=ProjectSource(
            name="demo",
            version="0.1.0",
            root=tmp_path / "project",
            wheel=project_wheel,
            local_wheels=local_wheels,
            package="demo",
            experiments="demo.experiments",
        ),
        python_version="3.12",
        base_image="python:3.12-slim",
        platform="linux/amd64",
        torch=torch,
        requirements=requirements,
        env=env or {},
        labels=labels or {},
    )


def _source_snapshot(tmp_path: Path) -> ProjectSnapshot:
    root = tmp_path / "staged"
    package = root / "demo"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    experiments = package / "experiments"
    experiments.mkdir()
    (experiments / "__init__.py").write_text("", encoding="utf-8")
    (root / "neurogen.toml").write_text(
        '[project]\npackage = "demo"\n', encoding="utf-8"
    )
    script = root / "scripts" / "run.sh"
    script.parent.mkdir()
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    script.chmod(0o755)
    return ProjectSnapshot(
        root=root,
        digest="a" * 64,
        files=5,
        bytes=123,
        excluded=("build", "dist"),
    )


def _source_plan(tmp_path: Path) -> ImagePlan:
    plan = _plan(tmp_path, requirements=RequirementSource(kind="generated", entries=()))
    return ImagePlan(
        framework=plan.framework,
        project=ProjectSource(
            name="demo",
            version="0.1.0",
            root=tmp_path / "project",
            snapshot=_source_snapshot(tmp_path),
            mode="source",
            package="demo",
            experiments="demo.experiments",
        ),
        python_version=plan.python_version,
        base_image=plan.base_image,
        platform=plan.platform,
        requirements=plan.requirements,
    )


def _full_plan(tmp_path: Path) -> ImagePlan:
    dependency = _wheel(
        tmp_path / "wheels", DEPENDENCY_WHEEL_NAME, b"dependency-wheel"
    )
    return _plan(
        tmp_path,
        local_wheels=(dependency,),
        requirements=RequirementSource(
            kind="generated", entries=REQUIREMENT_ENTRIES
        ),
        torch=TorchSpec("2.6.0+cu124", "https://download.pytorch.org/whl/cu124"),
        env={"LOG_LEVEL": "info"},
        labels={"org.opencontainers.image.title": "demo"},
    )


def _files(root: Path) -> set[str]:
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }


def _dirs(root: Path) -> set[str]:
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_dir()
    }


# --- output tree -----------------------------------------------------------


def test_image_output_directory_uses_the_tag_as_the_leaf() -> None:
    parent = Path("dist/images")

    assert image_output_directory(parent, REFERENCE) == (
        parent / "0.13.0-py3.12-torch2.6.0-cu124"
    )
    assert image_output_directory(
        parent, "registry.example.com/team/demo:custom"
    ) == parent / "custom"


def test_image_output_directory_rejects_an_unsafe_tag() -> None:
    with pytest.raises(ValueError, match="cannot be used as an output directory"):
        image_output_directory(Path("dist/images"), "demo-image:..")


def test_writer_returns_the_output_root_and_builds_the_tree(
    tmp_path: Path,
) -> None:
    plan = _full_plan(tmp_path)
    output = tmp_path / "dist" / "app"

    result = write_image_context(plan, reference=REFERENCE, output=output)

    assert result == output
    assert _dirs(output) == {CONTEXT_DIR}
    assert _files(output) == {
        MANIFEST_NAME,
        f"{CONTEXT_DIR}/Dockerfile",
        f"{CONTEXT_DIR}/.dockerignore",
        f"{CONTEXT_DIR}/requirements.txt",
        f"{CONTEXT_DIR}/{FRAMEWORK_WHEEL_NAME}",
        f"{CONTEXT_DIR}/{PROJECT_WHEEL_NAME}",
        f"{CONTEXT_DIR}/{DEPENDENCY_WHEEL_NAME}",
        f"{CONTEXT_DIR}/{PROJECT_MARKER_NAME}",
    }


def test_context_dockerfile_is_the_rendered_dockerfile(tmp_path: Path) -> None:
    plan = _full_plan(tmp_path)
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    dockerfile = (output / CONTEXT_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert dockerfile == render_dockerfile(plan)


def test_context_dockerignore_is_the_fixed_allowlist(tmp_path: Path) -> None:
    plan = _full_plan(tmp_path)
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    dockerignore = (output / CONTEXT_DIR / ".dockerignore").read_text(
        encoding="utf-8"
    )
    assert dockerignore == render_dockerignore()
    assert (
        dockerignore
        == "*\n!*.whl\n!requirements.txt\n!neurogen.toml\n!source/\n!source/**\n!.dockerignore\n!Dockerfile\n"
    )


def test_requirements_file_is_written_only_with_a_requirements_source(
    tmp_path: Path,
) -> None:
    with_requirements = tmp_path / "with"
    without_requirements = tmp_path / "without"

    write_image_context(
        _full_plan(tmp_path), reference=REFERENCE, output=with_requirements
    )
    write_image_context(
        _plan(tmp_path), reference=REFERENCE, output=without_requirements
    )

    requirements = with_requirements / CONTEXT_DIR / "requirements.txt"
    assert requirements.read_text(encoding="utf-8") == (
        "requests==2.32.3\nnumpy>=1.26\n"
    )
    assert not (without_requirements / CONTEXT_DIR / "requirements.txt").exists()


def test_project_marker_makes_bare_experiment_names_resolve(
    tmp_path: Path,
) -> None:
    plan = _plan(tmp_path)
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    marker = output / CONTEXT_DIR / PROJECT_MARKER_NAME
    text = marker.read_text(encoding="utf-8")
    assert text == render_project_marker(plan)
    assert 'package = "demo"' in text
    assert 'experiments = "demo.experiments"' in text

    # The marker is a valid project declaration, not just a copied template.
    from neurogen.project import load_project

    project = load_project(output / CONTEXT_DIR)
    assert project.package == "demo"
    assert project.experiments == "demo.experiments"


def test_generated_marker_resolves_a_bare_installed_project_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from neurogen.config.loader import resolve_experiment
    from neurogen.project import load_project

    plan = _plan(tmp_path)
    output = tmp_path / "out"
    write_image_context(plan, reference=REFERENCE, output=output)

    site = tmp_path / "site-packages"
    experiments = site / "demo" / "experiments"
    experiments.mkdir(parents=True)
    (site / "demo" / "__init__.py").write_text("", encoding="utf-8")
    (experiments / "__init__.py").write_text("", encoding="utf-8")
    (experiments / "example.py").write_text(
        'experiment_name = "demo-example"\n', encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(site))
    for name in list(sys.modules):
        if name == "demo" or name.startswith("demo."):
            sys.modules.pop(name, None)
    try:
        project = load_project(output / CONTEXT_DIR)
        ref = resolve_experiment("example", project=project)
        assert ref.module == "demo.experiments.example"
        assert ref.source == experiments / "example.py"
    finally:
        for name in list(sys.modules):
            if name == "demo" or name.startswith("demo."):
                sys.modules.pop(name, None)


def test_marker_defaults_the_experiments_module_to_package_experiments(
    tmp_path: Path,
) -> None:
    plan = _plan(tmp_path)
    plan = ImagePlan(
        framework=plan.framework,
        project=ProjectSource(
            name="demo",
            version="0.1.0",
            root=tmp_path / "project",
            wheel=plan.project.wheel,
            package="demo",
        ),
        python_version=plan.python_version,
        base_image=plan.base_image,
        platform=plan.platform,
    )

    marker = render_project_marker(plan)
    assert marker is not None
    assert 'experiments = "demo.experiments"' in marker


def test_hand_built_plan_without_project_identity_writes_no_marker(
    tmp_path: Path,
) -> None:
    plan = _plan(tmp_path)
    plan = ImagePlan(
        framework=plan.framework,
        project=ProjectSource(
            name="demo",
            version="0.1.0",
            root=tmp_path / "project",
            wheel=plan.project.wheel,
        ),
        python_version=plan.python_version,
        base_image=plan.base_image,
        platform=plan.platform,
    )
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    assert not (output / CONTEXT_DIR / PROJECT_MARKER_NAME).exists()
    assert render_project_marker(plan) is None


def test_wheels_keep_their_basenames(tmp_path: Path) -> None:
    plan = _full_plan(tmp_path)
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    context = output / CONTEXT_DIR
    assert (context / FRAMEWORK_WHEEL_NAME).read_bytes() == b"framework-wheel"
    assert (context / PROJECT_WHEEL_NAME).read_bytes() == b"project-wheel"
    assert (context / DEPENDENCY_WHEEL_NAME).read_bytes() == b"dependency-wheel"


# --- source mode -----------------------------------------------------------


def test_source_plan_copies_the_snapshot_and_no_project_wheel(
    tmp_path: Path,
) -> None:
    plan = _source_plan(tmp_path)
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    files = _files(output)
    assert f"{CONTEXT_DIR}/source/neurogen.toml" in files
    assert f"{CONTEXT_DIR}/source/demo/__init__.py" in files
    assert f"{CONTEXT_DIR}/source/scripts/run.sh" in files
    assert f"{CONTEXT_DIR}/{PROJECT_WHEEL_NAME}" not in files
    assert f"{CONTEXT_DIR}/{PROJECT_MARKER_NAME}" not in files


def test_source_plan_copies_the_package_before_the_manifest(
    tmp_path: Path,
) -> None:
    plan = _source_plan(tmp_path)
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    assert _dirs(output) == {
        CONTEXT_DIR,
        f"{CONTEXT_DIR}/source",
        f"{CONTEXT_DIR}/source/demo",
        f"{CONTEXT_DIR}/source/demo/experiments",
        f"{CONTEXT_DIR}/source/scripts",
    }


def test_source_files_keep_the_modes_the_snapshot_recorded(
    tmp_path: Path,
) -> None:
    plan = _source_plan(tmp_path)
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    source = output / CONTEXT_DIR / "source"
    assert stat.S_IMODE((source / "scripts" / "run.sh").stat().st_mode) == 0o755
    assert stat.S_IMODE((source / "neurogen.toml").stat().st_mode) == 0o644
    assert stat.S_IMODE((source / "demo").stat().st_mode) == 0o755


def test_source_manifest_records_the_snapshot(tmp_path: Path) -> None:
    plan = _source_plan(tmp_path)
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    manifest = json.loads(
        (output / MANIFEST_NAME).read_text(encoding="utf-8")
    )
    assert manifest["project"] == {
        "name": "demo",
        "version": "0.1.0",
        "mode": "source",
        "wheel": None,
        "sha256": None,
        "source": {
            "path": "source",
            "files": 5,
            "bytes": 123,
            "sha256": "a" * 64,
            "excluded": ["build", "dist"],
        },
    }


def test_source_manifest_is_deterministic_and_free_of_paths(
    tmp_path: Path,
) -> None:
    plan = _source_plan(tmp_path)
    first = tmp_path / "first"
    second = tmp_path / "second"

    write_image_context(plan, reference=REFERENCE, output=first)
    write_image_context(plan, reference=REFERENCE, output=second)

    first_bytes = (first / MANIFEST_NAME).read_bytes()
    assert first_bytes == (second / MANIFEST_NAME).read_bytes()
    assert str(tmp_path) not in first_bytes.decode("utf-8")


def test_a_source_plan_without_a_project_wheel_is_accepted(
    tmp_path: Path,
) -> None:
    plan = _source_plan(tmp_path)

    assert plan.project.wheel is None
    write_image_context(
        plan, reference=REFERENCE, output=tmp_path / "out"
    )


# --- manifest --------------------------------------------------------------


def test_manifest_records_the_plan_and_digests(tmp_path: Path) -> None:
    plan = _full_plan(tmp_path)
    output = tmp_path / "out"

    write_image_context(
        plan,
        reference=REFERENCE,
        output=output,
        env_names=("LOG_LEVEL",),
        label_names=("org.opencontainers.image.title",),
    )

    manifest = json.loads(
        (output / MANIFEST_NAME).read_text(encoding="utf-8")
    )
    framework_wheel = plan.framework.wheel
    project_wheel = plan.project.wheel
    assert framework_wheel is not None
    assert project_wheel is not None
    assert manifest == {
        "schema_version": 1,
        "image": REFERENCE,
        "platform": "linux/amd64",
        "framework": {
            "source": "wheel",
            "version": FRAMEWORK_VERSION,
            "wheel": FRAMEWORK_WHEEL_NAME,
            "sha256": wheel_sha256(framework_wheel),
        },
        "project": {
            "name": "demo",
            "version": "0.1.0",
            "mode": "wheel",
            "wheel": PROJECT_WHEEL_NAME,
            "sha256": wheel_sha256(project_wheel),
            "source": None,
        },
        "requirements": {
            "source": "generated",
            "sha256": hashlib.sha256(REQUIREMENTS_BYTES).hexdigest(),
        },
        "python_version": "3.12",
        "torch_version": "2.6.0+cu124",
        "accelerator": "cu124",
        "base_image": "python:3.12-slim",
        "install_order": list(INSTALL_ORDER),
        "env_keys": ["LOG_LEVEL"],
        "label_keys": ["org.opencontainers.image.title"],
    }


def test_manifest_keeps_the_fixed_key_order(tmp_path: Path) -> None:
    plan = _full_plan(tmp_path)
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    manifest = json.loads(
        (output / MANIFEST_NAME).read_text(encoding="utf-8")
    )
    assert list(manifest) == [
        "schema_version",
        "image",
        "platform",
        "framework",
        "project",
        "requirements",
        "python_version",
        "torch_version",
        "accelerator",
        "base_image",
        "install_order",
        "env_keys",
        "label_keys",
    ]
    assert list(manifest["framework"]) == ["source", "version", "wheel", "sha256"]
    assert list(manifest["project"]) == [
        "name",
        "version",
        "mode",
        "wheel",
        "sha256",
        "source",
    ]
    assert list(manifest["requirements"]) == ["source", "sha256"]


def test_pypi_framework_has_no_wheel_or_digest(tmp_path: Path) -> None:
    plan = _plan(
        tmp_path,
        framework=FrameworkSource(
            kind="pypi",
            version=FRAMEWORK_VERSION,
            requirement=f"neurogen=={FRAMEWORK_VERSION}",
        ),
    )
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    manifest = json.loads(
        (output / MANIFEST_NAME).read_text(encoding="utf-8")
    )
    assert manifest["framework"] == {
        "source": "pypi",
        "version": FRAMEWORK_VERSION,
        "wheel": None,
        "sha256": None,
    }
    assert f"{CONTEXT_DIR}/{FRAMEWORK_WHEEL_NAME}" not in _files(output)


def test_manifest_has_null_requirements_and_torch_without_sources(
    tmp_path: Path,
) -> None:
    plan = _plan(tmp_path, torch=TorchSpec("2.6.0"))
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    manifest = json.loads(
        (output / MANIFEST_NAME).read_text(encoding="utf-8")
    )
    assert manifest["requirements"] is None
    assert manifest["torch_version"] == "2.6.0"
    assert manifest["accelerator"] == "cpu"


def test_manifest_records_the_explicit_requirements_source(
    tmp_path: Path,
) -> None:
    plan = _plan(
        tmp_path,
        requirements=RequirementSource(
            kind="explicit",
            path=tmp_path / "requirements.txt",
            entries=REQUIREMENT_ENTRIES,
        ),
    )
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    manifest = json.loads(
        (output / MANIFEST_NAME).read_text(encoding="utf-8")
    )
    assert manifest["requirements"] == {
        "source": "explicit",
        "sha256": hashlib.sha256(REQUIREMENTS_BYTES).hexdigest(),
    }


def test_manifest_is_deterministic_and_free_of_paths_and_timestamps(
    tmp_path: Path,
) -> None:
    plan = _full_plan(tmp_path)
    first = tmp_path / "first"
    second = tmp_path / "second"

    write_image_context(plan, reference=REFERENCE, output=first)
    write_image_context(plan, reference=REFERENCE, output=second)

    first_bytes = (first / MANIFEST_NAME).read_bytes()
    assert first_bytes == (second / MANIFEST_NAME).read_bytes()
    text = first_bytes.decode("utf-8")
    assert str(tmp_path) not in text
    assert "timestamp" not in text.lower()
    assert "created" not in text.lower()


def test_render_manifest_records_env_and_label_names(tmp_path: Path) -> None:
    plan = _full_plan(tmp_path)

    manifest = render_manifest(
        plan,
        REFERENCE,
        env_names=("LOG_LEVEL", "NEUROGEN_IMAGE_FORMAT"),
        label_names=("org.opencontainers.image.title",),
    )

    assert manifest["env_keys"] == ["LOG_LEVEL", "NEUROGEN_IMAGE_FORMAT"]
    assert manifest["label_keys"] == ["org.opencontainers.image.title"]


def test_render_manifest_matches_the_written_document(tmp_path: Path) -> None:
    plan = _full_plan(tmp_path)
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    written = json.loads(
        (output / MANIFEST_NAME).read_text(encoding="utf-8")
    )
    assert render_manifest(plan, REFERENCE) == written


# --- modes -----------------------------------------------------------------


def test_files_are_world_readable_and_directories_are_traversable(
    tmp_path: Path,
) -> None:
    plan = _full_plan(tmp_path)
    output = tmp_path / "out"

    write_image_context(plan, reference=REFERENCE, output=output)

    for path in output.rglob("*"):
        mode = stat.S_IMODE(path.stat().st_mode)
        if path.is_dir():
            assert mode == 0o755, path
        else:
            assert mode == 0o644, path
    assert stat.S_IMODE(output.stat().st_mode) == 0o755


# --- existing roots --------------------------------------------------------


def test_a_non_empty_output_root_requires_force(tmp_path: Path) -> None:
    plan = _full_plan(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    (output / "stale.txt").write_text("old", encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        write_image_context(plan, reference=REFERENCE, output=output)

    assert str(excinfo.value) == (
        f"output root {output} is not empty; pass --force to replace it"
    )
    assert (output / "stale.txt").read_text(encoding="utf-8") == "old"


def test_an_empty_output_root_is_accepted_without_force(tmp_path: Path) -> None:
    plan = _full_plan(tmp_path)
    output = tmp_path / "out"
    output.mkdir()

    assert write_image_context(plan, reference=REFERENCE, output=output) == output
    assert (output / MANIFEST_NAME).is_file()


def test_force_replaces_a_previous_root(tmp_path: Path) -> None:
    plan = _full_plan(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    (output / "stale.txt").write_text("old", encoding="utf-8")

    write_image_context(plan, reference=REFERENCE, output=output, force=True)

    assert not (output / "stale.txt").exists()
    assert (output / CONTEXT_DIR / "Dockerfile").is_file()


def test_an_output_root_that_is_a_file_is_rejected(tmp_path: Path) -> None:
    plan = _full_plan(tmp_path)
    output = tmp_path / "out"
    output.write_text("not a directory", encoding="utf-8")

    with pytest.raises(ValueError, match="is not a directory"):
        write_image_context(plan, reference=REFERENCE, output=output)


def test_an_output_of_the_working_directory_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _full_plan(tmp_path)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="--output must name a directory") as excinfo:
        write_image_context(plan, reference=REFERENCE, output=Path("."))

    assert "not '.'" in str(excinfo.value)
    assert not (tmp_path / CONTEXT_DIR).exists()


def test_an_output_above_the_working_directory_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _full_plan(tmp_path)
    monkeypatch.chdir(tmp_path)
    parent = tmp_path.parent

    with pytest.raises(ValueError, match="--output must name a directory") as excinfo:
        write_image_context(plan, reference=REFERENCE, output=parent)

    assert str(parent) in str(excinfo.value)


# --- atomicity -------------------------------------------------------------


def test_a_failed_write_leaves_the_previous_root_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _full_plan(tmp_path)
    output = tmp_path / "out"
    write_image_context(plan, reference=REFERENCE, output=output)
    manifest_before = (output / MANIFEST_NAME).read_bytes()
    dockerfile_before = (output / CONTEXT_DIR / "Dockerfile").read_bytes()

    def _fail_copy(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(context_module.shutil, "copyfile", _fail_copy)
    with pytest.raises(OSError, match="disk full"):
        write_image_context(plan, reference=REFERENCE, output=output, force=True)

    assert (output / MANIFEST_NAME).read_bytes() == manifest_before
    assert (output / CONTEXT_DIR / "Dockerfile").read_bytes() == dockerfile_before
    leftovers = [
        path for path in tmp_path.iterdir() if path.name.startswith(f".{output.name}")
    ]
    assert leftovers == []


def test_a_colliding_wheel_filename_is_rejected(tmp_path: Path) -> None:
    first = _wheel(
        tmp_path / "a", DEPENDENCY_WHEEL_NAME, b"first"
    )
    second = _wheel(
        tmp_path / "b", DEPENDENCY_WHEEL_NAME, b"second"
    )
    plan = _plan(tmp_path, local_wheels=(first, second))
    output = tmp_path / "out"

    with pytest.raises(ValueError, match="collide"):
        write_image_context(plan, reference=REFERENCE, output=output)

    assert not output.exists()


def test_a_plan_without_a_project_wheel_is_rejected(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    plan = ImagePlan(
        framework=plan.framework,
        project=ProjectSource(
            name="demo", version="0.1.0", root=tmp_path / "project", wheel=None
        ),
        python_version=plan.python_version,
        base_image=plan.base_image,
        platform=plan.platform,
    )

    with pytest.raises(ValueError, match=re.escape("has no wheel")):
        write_image_context(
            plan, reference=REFERENCE, output=tmp_path / "out"
        )
