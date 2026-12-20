"""The image build context: snapshot, Dockerfile, ignore file, and manifest.

One build context is rendered end to end and asserted as a whole tree, then the
source snapshot, the Dockerfile layers, and the manifest fields are pinned
separately. A context is one behaviour even though it touches ``source.py``,
``dockerfile.py``, ``manifest.py``, and ``context.py``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import os
import socket
import stat
import sys
from pathlib import Path

import pytest

from neurogen.image import context as context_module
from neurogen.image.context import (
    CONTEXT_DIR,
    MANIFEST_NAME,
    image_output_directory,
    render_manifest,
    write_image_context,
)
from neurogen.image.dockerfile import (
    DOCKERIGNORE,
    INSTALL_ORDER,
    render_dockerfile,
    render_dockerignore,
)
from neurogen.image.plan import (
    IMAGE_FORMAT,
    CudaSpec,
    FrameworkSource,
    ImagePlan,
    MambaSpec,
    ProjectSource,
    RequirementSource,
    TorchSpec,
    check_image_secrets,
)
from neurogen.image.source import (
    DEFAULT_EXCLUDES,
    ProjectSnapshot,
    snapshot_project,
)
from neurogen.image.wheels import wheel_sha256
from neurogen.project import Project, ensure_importable, resolve_project

FRAMEWORK_VERSION = "0.13.0"
FRAMEWORK_WHEEL_NAME = "neurogen-0.13.0-py3-none-any.whl"
DEPENDENCY_WHEEL_NAME = "demo_utils-0.2.0-py3-none-any.whl"
REFERENCE = "demo-image:0.13.0-py3.12-torch2.6.0-cu124"
REQUIREMENT_ENTRIES = ("requests==2.32.3", "numpy>=1.26")
REQUIREMENTS_BYTES = ("\n".join(REQUIREMENT_ENTRIES) + "\n").encode("utf-8")


# --- builders --------------------------------------------------------------


def _write_wheel_file(directory: Path, name: str, payload: bytes) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(payload)
    return path


def _staged_snapshot(tmp_path: Path) -> ProjectSnapshot:
    """Stage a source tree whose modes are fixed, not inherited from umask."""
    root = tmp_path / "staged"
    root.mkdir(parents=True)
    root.chmod(0o755)
    package = root / "demo"
    package.mkdir()
    package.chmod(0o755)
    init = package / "__init__.py"
    init.write_text("", encoding="utf-8")
    init.chmod(0o644)
    experiments = package / "experiments"
    experiments.mkdir()
    experiments.chmod(0o755)
    experiments_init = experiments / "__init__.py"
    experiments_init.write_text("", encoding="utf-8")
    experiments_init.chmod(0o644)
    config = root / "neurogen.toml"
    config.write_text('[project]\npackage = "demo"\n', encoding="utf-8")
    config.chmod(0o644)
    script = root / "scripts" / "run.sh"
    script.parent.mkdir()
    script.parent.chmod(0o755)
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    script.chmod(0o755)
    return ProjectSnapshot(
        root=root,
        digest="a" * 64,
        files=4,
        bytes=123,
        excluded=("build", "dist"),
    )


def _plan(
    tmp_path: Path,
    *,
    framework: FrameworkSource | None = None,
    requirements: RequirementSource | None = None,
    local_wheels: tuple[Path, ...] = (),
    torch: TorchSpec | None = None,
    cuda: CudaSpec | None = None,
    mamba: MambaSpec | None = None,
    env: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
) -> ImagePlan:
    """Return a plan whose project carries the staged source snapshot."""
    if framework is None:
        framework = FrameworkSource(
            kind="wheel",
            version=FRAMEWORK_VERSION,
            wheel=_write_wheel_file(
                tmp_path / "wheels", FRAMEWORK_WHEEL_NAME, b"framework-wheel"
            ),
        )
    return ImagePlan(
        framework=framework,
        project=ProjectSource(
            name="demo",
            version="0.1.0",
            root=tmp_path / "project",
            local_wheels=local_wheels,
            snapshot=_staged_snapshot(tmp_path),
            mode="source",
            package="demo",
            experiments="demo.experiments",
        ),
        python_version="3.12",
        base_image="python:3.12-slim",
        platform="linux/amd64",
        torch=torch,
        requirements=requirements,
        cuda=cuda,
        mamba=mamba,
        env=env or {},
        labels=labels or {},
    )


def _source_plan(tmp_path: Path) -> ImagePlan:
    return _plan(
        tmp_path,
        requirements=RequirementSource(kind="generated", entries=()),
    )


def _full_plan(tmp_path: Path) -> ImagePlan:
    dependency = _write_wheel_file(
        tmp_path / "wheels", DEPENDENCY_WHEEL_NAME, b"dependency-wheel"
    )
    return _plan(
        tmp_path,
        local_wheels=(dependency,),
        requirements=RequirementSource(
            kind="generated", entries=REQUIREMENT_ENTRIES
        ),
        torch=TorchSpec(
            "2.6.0+cu124", "https://download.pytorch.org/whl/cu124"
        ),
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


# --- output directory ------------------------------------------------------


class TestOutputDirectory:
    @pytest.mark.parametrize(
        ("reference", "leaf"),
        [
            pytest.param(REFERENCE, "0.13.0-py3.12-torch2.6.0-cu124", id="tag"),
            pytest.param(
                "registry.example.com/team/demo:custom",
                "custom",
                id="registry-with-repo",
            ),
        ],
    )
    def test_image_output_directory_uses_the_tag_as_the_leaf(
        self, reference: str, leaf: str
    ) -> None:
        parent = Path("dist/images")

        assert image_output_directory(parent, reference) == parent / leaf

    @pytest.mark.parametrize(
        ("reference", "message"),
        [
            pytest.param(
                "demo-image:..",
                "cannot be used as an output directory",
                id="unsafe-tag",
            ),
            pytest.param("demo-image", "does not end in a tag", id="no-tag"),
        ],
    )
    def test_image_output_directory_rejects_an_unusable_reference(
        self, reference: str, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            image_output_directory(Path("dist/images"), reference)


# --- written tree ----------------------------------------------------------


class TestContextTree:
    def test_writer_returns_the_output_root_and_builds_the_tree(
        self, tmp_path: Path
    ) -> None:
        plan = _full_plan(tmp_path)
        output = tmp_path / "dist" / "app"

        result = write_image_context(plan, reference=REFERENCE, output=output)

        assert result == output
        assert _dirs(output) == {
            CONTEXT_DIR,
            f"{CONTEXT_DIR}/source",
            f"{CONTEXT_DIR}/source/demo",
            f"{CONTEXT_DIR}/source/demo/experiments",
            f"{CONTEXT_DIR}/source/scripts",
        }
        assert _files(output) == {
            MANIFEST_NAME,
            f"{CONTEXT_DIR}/Dockerfile",
            f"{CONTEXT_DIR}/.dockerignore",
            f"{CONTEXT_DIR}/requirements.txt",
            f"{CONTEXT_DIR}/{FRAMEWORK_WHEEL_NAME}",
            f"{CONTEXT_DIR}/{DEPENDENCY_WHEEL_NAME}",
            f"{CONTEXT_DIR}/source/neurogen.toml",
            f"{CONTEXT_DIR}/source/demo/__init__.py",
            f"{CONTEXT_DIR}/source/demo/experiments/__init__.py",
            f"{CONTEXT_DIR}/source/scripts/run.sh",
        }

    def test_context_dockerfile_is_the_rendered_dockerfile(
        self, tmp_path: Path
    ) -> None:
        plan = _full_plan(tmp_path)
        output = tmp_path / "out"

        write_image_context(plan, reference=REFERENCE, output=output)

        dockerfile = (output / CONTEXT_DIR / "Dockerfile").read_text(
            encoding="utf-8"
        )
        assert dockerfile == render_dockerfile(plan)

    def test_context_dockerignore_is_the_fixed_allowlist(
        self, tmp_path: Path
    ) -> None:
        plan = _full_plan(tmp_path)
        output = tmp_path / "out"

        write_image_context(plan, reference=REFERENCE, output=output)

        dockerignore = (output / CONTEXT_DIR / ".dockerignore").read_text(
            encoding="utf-8"
        )
        assert dockerignore == render_dockerignore()
        assert (
            dockerignore
            == "*\n!*.whl\n!requirements.txt\n!source/\n!source/**\n"
            "!.dockerignore\n!Dockerfile\n"
        )

    def test_requirements_file_is_written_only_with_a_requirements_source(
        self, tmp_path: Path
    ) -> None:
        with_requirements = tmp_path / "with"
        without_requirements = tmp_path / "without"

        write_image_context(
            _full_plan(tmp_path), reference=REFERENCE, output=with_requirements
        )
        write_image_context(
            _plan(tmp_path / "second"),
            reference=REFERENCE,
            output=without_requirements,
        )

        requirements = with_requirements / CONTEXT_DIR / "requirements.txt"
        assert requirements.read_text(encoding="utf-8") == (
            "requests==2.32.3\nnumpy>=1.26\n"
        )
        assert not (
            without_requirements / CONTEXT_DIR / "requirements.txt"
        ).exists()

    def test_wheels_keep_their_basenames(self, tmp_path: Path) -> None:
        plan = _full_plan(tmp_path)
        output = tmp_path / "out"

        write_image_context(plan, reference=REFERENCE, output=output)

        context = output / CONTEXT_DIR
        assert (context / FRAMEWORK_WHEEL_NAME).read_bytes() == (
            b"framework-wheel"
        )
        assert (context / DEPENDENCY_WHEEL_NAME).read_bytes() == (
            b"dependency-wheel"
        )

    def test_files_are_world_readable_and_directories_are_traversable(
        self, tmp_path: Path
    ) -> None:
        plan = _full_plan(tmp_path)
        output = tmp_path / "out"

        write_image_context(plan, reference=REFERENCE, output=output)

        for path in output.rglob("*"):
            mode = stat.S_IMODE(path.stat().st_mode)
            if path.is_dir():
                assert mode == 0o755, path
            elif path.name == "run.sh":
                assert mode == 0o755, path
            else:
                assert mode == 0o644, path
        assert stat.S_IMODE(output.stat().st_mode) == 0o755


# --- source mode -----------------------------------------------------------


class TestSourceMode:
    def test_source_plan_copies_the_snapshot_and_no_project_wheel(
        self, tmp_path: Path
    ) -> None:
        plan = _source_plan(tmp_path)
        output = tmp_path / "out"

        write_image_context(plan, reference=REFERENCE, output=output)

        files = _files(output)
        assert f"{CONTEXT_DIR}/source/neurogen.toml" in files
        assert f"{CONTEXT_DIR}/source/demo/__init__.py" in files
        assert f"{CONTEXT_DIR}/source/scripts/run.sh" in files
        assert f"{CONTEXT_DIR}/source/demo/experiments/__init__.py" in files
        assert f"{CONTEXT_DIR}/neurogen.toml" not in files

    def test_source_plan_copies_the_package_before_the_manifest(
        self, tmp_path: Path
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
        self, tmp_path: Path
    ) -> None:
        plan = _source_plan(tmp_path)
        output = tmp_path / "out"

        write_image_context(plan, reference=REFERENCE, output=output)

        source = output / CONTEXT_DIR / "source"
        assert (
            stat.S_IMODE((source / "scripts" / "run.sh").stat().st_mode)
            == 0o755
        )
        assert stat.S_IMODE((source / "neurogen.toml").stat().st_mode) == 0o644
        assert stat.S_IMODE((source / "demo").stat().st_mode) == 0o755

    def test_source_manifest_records_the_snapshot(self, tmp_path: Path) -> None:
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
                "files": 4,
                "bytes": 123,
                "sha256": "a" * 64,
                "excluded": ["build", "dist"],
            },
        }

    def test_source_manifest_is_deterministic_and_free_of_paths(
        self, tmp_path: Path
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
        self, tmp_path: Path
    ) -> None:
        plan = _source_plan(tmp_path)

        assert plan.project.wheel is None
        write_image_context(plan, reference=REFERENCE, output=tmp_path / "out")


# --- manifest --------------------------------------------------------------


class TestManifest:
    def test_manifest_records_the_plan_and_digests(self, tmp_path: Path) -> None:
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
        assert framework_wheel is not None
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
                "mode": "source",
                "wheel": None,
                "sha256": None,
                "source": {
                    "path": "source",
                    "files": 4,
                    "bytes": 123,
                    "sha256": "a" * 64,
                    "excluded": ["build", "dist"],
                },
            },
            "requirements": {
                "source": "generated",
                "sha256": hashlib.sha256(REQUIREMENTS_BYTES).hexdigest(),
            },
            "python_version": "3.12",
            "torch_version": "2.6.0+cu124",
            "accelerator": "cu124",
            "cuda": None,
            "mamba": None,
            "base_image": "python:3.12-slim",
            "install_order": list(INSTALL_ORDER),
            "env_keys": ["LOG_LEVEL"],
            "label_keys": ["org.opencontainers.image.title"],
        }

    def test_manifest_keeps_the_fixed_key_order(self, tmp_path: Path) -> None:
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
            "cuda",
            "mamba",
            "base_image",
            "install_order",
            "env_keys",
            "label_keys",
        ]
        assert list(manifest["framework"]) == [
            "source",
            "version",
            "wheel",
            "sha256",
        ]
        assert list(manifest["project"]) == [
            "name",
            "version",
            "mode",
            "wheel",
            "sha256",
            "source",
        ]
        assert list(manifest["requirements"]) == ["source", "sha256"]

    def test_manifest_records_cuda_and_mamba_inputs(
        self, tmp_path: Path
    ) -> None:
        plan = _plan(
            tmp_path,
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
        )
        output = tmp_path / "out"

        write_image_context(plan, reference=REFERENCE, output=output)

        manifest = json.loads(
            (output / MANIFEST_NAME).read_text(encoding="utf-8")
        )
        assert manifest["cuda"] == {
            "version": "12.4",
            "home": "/usr/local/cuda-12.4",
            "architectures": ["8.6", "10.0+PTX"],
            "max_jobs": 4,
            "build_env_keys": [
                "CUDACXX",
                "CUDA_HOME",
                "LD_LIBRARY_PATH",
                "MAX_JOBS",
                "PATH",
                "TORCH_CUDA_ARCH_LIST",
            ],
        }
        assert manifest["mamba"] == {
            "packages": ["causal-conv1d==1.4.0", "mamba-ssm==2.2.4"],
            "no_build_isolation": True,
        }

    def test_pypi_framework_has_no_wheel_or_digest(self, tmp_path: Path) -> None:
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
        self, tmp_path: Path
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
        self, tmp_path: Path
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
        self, tmp_path: Path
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

    def test_render_manifest_records_env_and_label_names(
        self, tmp_path: Path
    ) -> None:
        plan = _full_plan(tmp_path)

        manifest = render_manifest(
            plan,
            REFERENCE,
            env_names=("LOG_LEVEL", "NEUROGEN_IMAGE_FORMAT"),
            label_names=("org.opencontainers.image.title",),
        )

        assert manifest["env_keys"] == ["LOG_LEVEL", "NEUROGEN_IMAGE_FORMAT"]
        assert manifest["label_keys"] == ["org.opencontainers.image.title"]

    def test_render_manifest_matches_the_written_document(
        self, tmp_path: Path
    ) -> None:
        plan = _full_plan(tmp_path)
        output = tmp_path / "out"

        write_image_context(plan, reference=REFERENCE, output=output)

        written = json.loads(
            (output / MANIFEST_NAME).read_text(encoding="utf-8")
        )
        assert render_manifest(plan, REFERENCE) == written


# --- existing roots --------------------------------------------------------


class TestExistingRoots:
    def test_a_non_empty_output_root_requires_force(
        self, tmp_path: Path
    ) -> None:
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

    def test_an_empty_output_root_is_accepted_without_force(
        self, tmp_path: Path
    ) -> None:
        plan = _full_plan(tmp_path)
        output = tmp_path / "out"
        output.mkdir()

        assert (
            write_image_context(plan, reference=REFERENCE, output=output)
            == output
        )
        assert (output / MANIFEST_NAME).is_file()

    def test_force_replaces_a_previous_root(self, tmp_path: Path) -> None:
        plan = _full_plan(tmp_path)
        output = tmp_path / "out"
        output.mkdir()
        (output / "stale.txt").write_text("old", encoding="utf-8")

        write_image_context(
            plan, reference=REFERENCE, output=output, force=True
        )

        assert not (output / "stale.txt").exists()
        assert (output / CONTEXT_DIR / "Dockerfile").is_file()

    def test_an_output_root_that_is_a_file_is_rejected(
        self, tmp_path: Path
    ) -> None:
        plan = _full_plan(tmp_path)
        output = tmp_path / "out"
        output.write_text("not a directory", encoding="utf-8")

        with pytest.raises(ValueError, match="is not a directory"):
            write_image_context(plan, reference=REFERENCE, output=output)

    def test_an_output_of_the_working_directory_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plan = _full_plan(tmp_path)
        monkeypatch.chdir(tmp_path)

        with pytest.raises(
            ValueError, match="--output must name a directory"
        ) as excinfo:
            write_image_context(plan, reference=REFERENCE, output=Path("."))

        assert "not '.'" in str(excinfo.value)
        assert not (tmp_path / CONTEXT_DIR).exists()

    def test_an_output_above_the_working_directory_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plan = _full_plan(tmp_path)
        monkeypatch.chdir(tmp_path)
        parent = tmp_path.parent

        with pytest.raises(
            ValueError, match="--output must name a directory"
        ) as excinfo:
            write_image_context(plan, reference=REFERENCE, output=parent)

        assert str(parent) in str(excinfo.value)


# --- atomicity and missing plan inputs ------------------------------------


class TestAtomicity:
    def test_a_failed_write_leaves_the_previous_root_untouched(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plan = _full_plan(tmp_path)
        output = tmp_path / "out"
        write_image_context(plan, reference=REFERENCE, output=output)
        manifest_before = (output / MANIFEST_NAME).read_bytes()
        dockerfile_before = (
            output / CONTEXT_DIR / "Dockerfile"
        ).read_bytes()

        def _fail_copy(*args: object, **kwargs: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(context_module.shutil, "copyfile", _fail_copy)
        with pytest.raises(OSError, match="disk full"):
            write_image_context(
                plan, reference=REFERENCE, output=output, force=True
            )

        assert (output / MANIFEST_NAME).read_bytes() == manifest_before
        dockerfile_after = (output / CONTEXT_DIR / "Dockerfile").read_bytes()
        assert dockerfile_after == dockerfile_before
        leftovers = [
            path
            for path in tmp_path.iterdir()
            if path.name.startswith(f".{output.name}")
        ]
        assert leftovers == []

    def test_a_colliding_wheel_filename_is_rejected(
        self, tmp_path: Path
    ) -> None:
        first = _write_wheel_file(
            tmp_path / "a", DEPENDENCY_WHEEL_NAME, b"first"
        )
        second = _write_wheel_file(
            tmp_path / "b", DEPENDENCY_WHEEL_NAME, b"second"
        )
        plan = _plan(tmp_path, local_wheels=(first, second))
        output = tmp_path / "out"

        with pytest.raises(ValueError, match="collide"):
            write_image_context(plan, reference=REFERENCE, output=output)

        assert not output.exists()

    def test_a_plan_without_a_source_snapshot_is_rejected(
        self, tmp_path: Path
    ) -> None:
        framework = _plan(tmp_path).framework
        plan = ImagePlan(
            framework=framework,
            project=ProjectSource(
                name="demo", version="0.1.0", root=tmp_path / "project"
            ),
            python_version="3.12",
            base_image="python:3.12-slim",
            platform="linux/amd64",
        )

        with pytest.raises(ValueError, match="has no source snapshot"):
            write_image_context(
                plan, reference=REFERENCE, output=tmp_path / "out"
            )


# --- Dockerfile ------------------------------------------------------------

DOCKERFILE_FRAMEWORK_WHEEL = Path("/tmp/build/neurogen-0.13.0-py3-none-any.whl")
DOCKERFILE_PROJECT_ROOT = Path("/tmp/projects/demo")
DOCKERFILE_DEPENDENCY_WHEEL = Path("/tmp/build/demo_utils-0.2.0-py3-none-any.whl")
TORCH = TorchSpec("2.6.0+cu124", "https://download.pytorch.org/whl/cu124")
CUDA = CudaSpec(
    version="12.4",
    home="/usr/local/cuda",
    architectures=("8.6", "8.9", "10.0+PTX"),
    max_jobs=4,
)
MAMBA = MambaSpec(
    packages=("causal-conv1d==1.4.0", "mamba-ssm==2.2.4")
)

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
        wheel=DOCKERFILE_FRAMEWORK_WHEEL,
    )


def _dockerfile_project(
    local_wheels: tuple[Path, ...] = (),
) -> ProjectSource:
    return ProjectSource(
        name="demo",
        version="0.1.0",
        root=DOCKERFILE_PROJECT_ROOT,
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


def _dockerfile_plan(**overrides: object) -> ImagePlan:
    plan = ImagePlan(
        framework=_pypi_framework(),
        project=_dockerfile_project(),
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


class TestDockerfile:
    def test_install_order_names_every_layer_in_sequence(self) -> None:
        assert INSTALL_ORDER == (
            "base_image",
            "apt_packages",
            "cuda_env",
            "torch",
            "mamba_build",
            "mamba",
            "requirements",
            "framework",
            "local_dependencies",
            "project_source",
            "labels",
            "command",
        )

    def test_full_dockerfile_emits_the_install_order(self) -> None:
        plan = _dockerfile_plan(
            framework=_checkout_framework(),
            project=_dockerfile_project(
                local_wheels=(DOCKERFILE_DEPENDENCY_WHEEL,)
            ),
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
                "RUN apt-get update && apt-get install -y "
                '--no-install-recommends "libgl1" "libglib2.0-0" && rm -rf '
                "/var/lib/apt/lists/*"
            ),
            (
                "RUN --mount=type=cache,target=/root/.cache/pip,"
                'sharing=locked pip install "torch==2.6.0+cu124" '
                '--index-url "https://download.pytorch.org/whl/cu124"'
            ),
            'COPY "requirements.txt" "/tmp/requirements.txt"',
            (
                "RUN --mount=type=cache,target=/root/.cache/pip,"
                'sharing=locked pip install -r "/tmp/requirements.txt"'
            ),
            (
                'COPY "neurogen-0.13.0-py3-none-any.whl" '
                '"/root/wheels/neurogen-0.13.0-py3-none-any.whl"'
            ),
            (
                "RUN --mount=type=cache,target=/root/.cache/pip,"
                'sharing=locked pip install '
                '"/root/wheels/neurogen-0.13.0-py3-none-any.whl"'
            ),
            (
                'COPY "demo_utils-0.2.0-py3-none-any.whl" '
                '"/root/wheels/demo_utils-0.2.0-py3-none-any.whl"'
            ),
            (
                "RUN --mount=type=cache,target=/root/.cache/pip,"
                "sharing=locked pip install --no-deps "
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

    def test_cuda_env_is_emitted_after_apt_and_before_torch(self) -> None:
        plan = _dockerfile_plan(
            apt_packages=("build-essential",), torch=TORCH, cuda=CUDA
        )

        instructions = _instructions(render_dockerfile(plan))

        apt = next(
            index
            for index, line in enumerate(instructions)
            if line.startswith("RUN apt-get update")
        )
        torch_install = next(
            index
            for index, line in enumerate(instructions)
            if "pip install" in line and "torch==2.6.0+cu124" in line
        )
        cuda_env = [
            index
            for index, line in enumerate(instructions)
            if line.startswith("ENV CUDA_HOME=")
            or line.startswith("ENV CUDACXX=")
            or line.startswith("ENV PATH=")
            or line.startswith("ENV LD_LIBRARY_PATH=")
            or line.startswith("ENV TORCH_CUDA_ARCH_LIST=")
            or line.startswith("ENV MAX_JOBS=")
        ]

        assert len(cuda_env) == 6
        assert all(apt < index < torch_install for index in cuda_env)
        assert cuda_env == sorted(cuda_env)

    def test_cuda_env_keeps_docker_variable_expansion(self) -> None:
        dockerfile = render_dockerfile(_dockerfile_plan(cuda=CUDA))

        assert 'ENV PATH="/usr/local/cuda/bin:$PATH"' in dockerfile
        assert (
            'ENV LD_LIBRARY_PATH="/usr/local/cuda/lib64:'
            '/usr/local/cuda/targets/x86_64-linux/lib:$LD_LIBRARY_PATH"'
            in dockerfile
        )
        assert r"\$PATH" not in dockerfile
        assert r"\$LD_LIBRARY_PATH" not in dockerfile

    def test_cuda_home_only_spec_renders_paths_for_that_home(self) -> None:
        plan = _dockerfile_plan(cuda=CudaSpec(version=None, home="/opt/cuda"))

        dockerfile = render_dockerfile(plan)

        assert 'ENV CUDA_HOME="/opt/cuda"' in dockerfile
        assert 'ENV CUDACXX="/opt/cuda/bin/nvcc"' in dockerfile
        assert 'ENV PATH="/opt/cuda/bin:$PATH"' in dockerfile

    def test_cuda_optional_env_keys_are_omitted_when_unset(self) -> None:
        plan = _dockerfile_plan(cuda=CudaSpec(version="12.4"))

        dockerfile = render_dockerfile(plan)

        assert "CUDA_HOME" in dockerfile
        assert "TORCH_CUDA_ARCH_LIST" not in dockerfile
        assert "MAX_JOBS" not in dockerfile

    def test_mamba_layers_follow_torch_and_precede_requirements(self) -> None:
        plan = _dockerfile_plan(
            torch=TORCH,
            mamba=MAMBA,
            requirements=RequirementSource(
                kind="generated", entries=("requests==2.32.3",)
            ),
        )

        instructions = _instructions(render_dockerfile(plan))
        torch_install = next(
            index
            for index, line in enumerate(instructions)
            if "pip install" in line and "torch==2.6.0+cu124" in line
        )
        build_dependencies = instructions.index(
            "RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked "
            'pip install "ninja" "packaging" "wheel" "setuptools"'
        )
        mamba_install = instructions.index(
            "RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked "
            'pip install --no-build-isolation "causal-conv1d==1.4.0" '
            '"mamba-ssm==2.2.4"'
        )
        requirements = next(
            index
            for index, line in enumerate(instructions)
            if "pip install -r" in line
        )

        assert torch_install < build_dependencies < mamba_install < requirements
        assert instructions[mamba_install].index(
            "causal-conv1d==1.4.0"
        ) < instructions[mamba_install].index("mamba-ssm==2.2.4")

    def test_mamba_can_opt_into_build_isolation(self) -> None:
        plan = _dockerfile_plan(
            mamba=MambaSpec(
                packages=("causal-conv1d==1.4.0", "mamba-ssm==2.2.4"),
                no_build_isolation=False,
            )
        )

        dockerfile = render_dockerfile(plan)

        assert "--no-build-isolation" not in dockerfile
        assert "ninja" not in dockerfile
        assert '"causal-conv1d==1.4.0"' in dockerfile

    def test_minimal_dockerfile_installs_the_pypi_framework_and_source(
        self,
    ) -> None:
        assert _instructions(render_dockerfile(_dockerfile_plan())) == [
            "FROM python:3.12-slim",
            (
                "RUN --mount=type=cache,target=/root/.cache/pip,"
                'sharing=locked pip install "neurogen==0.13.0"'
            ),
            'COPY "source/" "/workspace/"',
            'ENV NEUROGEN_PROJECT="/workspace"',
            "WORKDIR /workspace",
            'ENV NEUROGEN_FRAMEWORK_VERSION="0.13.0"',
            'ENV NEUROGEN_IMAGE_FORMAT="1"',
            COMMAND,
        ]

    def test_a_source_plan_installs_local_wheels_before_the_source_copy(
        self,
    ) -> None:
        project = _dockerfile_project(
            local_wheels=(DOCKERFILE_DEPENDENCY_WHEEL,)
        )

        instructions = _instructions(
            render_dockerfile(_dockerfile_plan(project=project))
        )

        local_install = instructions.index(
            "RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked "
            'pip install --no-deps '
            '"/root/wheels/demo_utils-0.2.0-py3-none-any.whl"'
        )
        assert local_install < instructions.index(
            'COPY "source/" "/workspace/"'
        )

    def test_a_source_dockerfile_has_no_generated_marker_project_wheel_or_host_paths(
        self,
    ) -> None:
        dockerfile = render_dockerfile(_dockerfile_plan())

        assert 'COPY "source/" "/workspace/"' in dockerfile
        assert 'COPY "neurogen.toml"' not in dockerfile
        assert "pyproject.toml" not in dockerfile
        assert "config.toml" not in dockerfile
        assert str(DOCKERFILE_PROJECT_ROOT) not in dockerfile
        assert "demo-0.1.0-py3-none-any.whl" not in dockerfile
        assert 'ENV NEUROGEN_PROJECT="/workspace"' in dockerfile
        assert "WORKDIR /workspace" in dockerfile

    def test_layers_without_a_source_are_omitted(self) -> None:
        dockerfile = render_dockerfile(_dockerfile_plan())

        assert "apt-get install" not in dockerfile
        assert "torch==" not in dockerfile
        assert "requirements.txt" not in dockerfile
        assert "--no-deps" not in dockerfile

    def test_torch_without_an_index_url_has_no_index_flag(self) -> None:
        dockerfile = render_dockerfile(
            _dockerfile_plan(torch=TorchSpec("2.6.0"))
        )

        assert (
            "RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked "
            'pip install "torch==2.6.0"'
        ) in _instructions(dockerfile)
        assert "--index-url" not in dockerfile

    def test_the_framework_wheel_installs_with_dependencies(self) -> None:
        dockerfile = render_dockerfile(
            _dockerfile_plan(framework=_checkout_framework())
        )
        framework_install = [
            line
            for line in _instructions(dockerfile)
            if "neurogen-0.13.0-py3-none-any.whl" in line
            and line.startswith("RUN")
        ]

        assert framework_install == [
            "RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked "
            'pip install "/root/wheels/neurogen-0.13.0-py3-none-any.whl"'
        ]

    def test_env_and_labels_are_sorted_by_key(self) -> None:
        plan = _dockerfile_plan(
            env={"ZED": "z", "ALPHA": "a"}, labels={"z": "1", "a": "2"}
        )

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

    def test_the_default_command_never_exits_on_an_argumentless_start(
        self,
    ) -> None:
        dockerfile = render_dockerfile(_dockerfile_plan())

        assert "ENTRYPOINT" not in dockerfile
        assert dockerfile.splitlines()[-1] == COMMAND

    def test_values_are_quoted_and_backslash_escaped(self) -> None:
        plan = _dockerfile_plan(env={"GREETING": 'say "hi" \\ $HOME'})

        assert (
            'ENV GREETING="say \\"hi\\" \\\\ \\$HOME"'
            in _instructions(render_dockerfile(plan))
        )

    def test_requirements_source_adds_the_copy_and_install_lines(
        self,
    ) -> None:
        plan = _dockerfile_plan(
            requirements=RequirementSource(
                kind="explicit",
                path=Path("/tmp/requirements.txt"),
                entries=("requests==2.32.3",),
            )
        )

        assert _instructions(render_dockerfile(plan))[1:3] == [
            'COPY "requirements.txt" "/tmp/requirements.txt"',
            "RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked "
            'pip install -r "/tmp/requirements.txt"',
        ]

    def test_header_records_the_format_and_framework_version(self) -> None:
        header = [
            line
            for line in render_dockerfile(_dockerfile_plan()).splitlines()
            if line.startswith("#")
        ]

        assert f"# image format: {IMAGE_FORMAT}" in header
        assert f"# framework version: {FRAMEWORK_VERSION}" in header
        assert header[0] == "# syntax=docker/dockerfile:1"
        assert header[1].startswith("# Generated by neurogen image export")

    def test_pip_layers_use_a_cache_mount_and_never_no_cache_dir(self) -> None:
        plan = _dockerfile_plan(
            framework=_checkout_framework(),
            requirements=RequirementSource(
                kind="generated", entries=("requests==2.32.3",)
            ),
            torch=TORCH,
            project=_dockerfile_project(
                local_wheels=(DOCKERFILE_DEPENDENCY_WHEEL,)
            ),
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

    def test_a_plan_without_a_framework_wheel_is_rejected(self) -> None:
        framework = FrameworkSource(
            kind="checkout", version=FRAMEWORK_VERSION
        )

        with pytest.raises(ValueError, match="has no wheel"):
            render_dockerfile(_dockerfile_plan(framework=framework))


class TestDockerfileSecrets:
    def test_env_values_render_only_after_the_secret_guard_accepts_them(
        self,
    ) -> None:
        plan = _dockerfile_plan(env={"LOG_LEVEL": "debug"})

        assert check_image_secrets(plan) == (("LOG_LEVEL",), ())
        assert (
            'ENV LOG_LEVEL="debug"' in _instructions(render_dockerfile(plan))
        )

    def test_a_credential_shaped_env_value_is_rejected_before_rendering(
        self,
    ) -> None:
        plan = _dockerfile_plan(env={"GH_TOKEN": "ghp_hidden_value"})

        with pytest.raises(ValueError, match="GH_TOKEN"):
            check_image_secrets(plan)

    def test_a_credential_value_does_not_leak_through_a_label(self) -> None:
        plan = _dockerfile_plan(
            labels={"AWS_SECRET_ACCESS_KEY": "aws_hidden_value"}
        )

        with pytest.raises(ValueError, match="must not carry credentials"):
            check_image_secrets(plan)


class TestDockerignore:
    def test_dockerignore_lines_are_fixed_and_ordered(self) -> None:
        assert DOCKERIGNORE == (
            "*",
            "!*.whl",
            "!requirements.txt",
            "!source/",
            "!source/**",
            "!.dockerignore",
            "!Dockerfile",
        )

    def test_render_dockerignore_is_exact(self) -> None:
        assert render_dockerignore() == (
            "*\n!*.whl\n!requirements.txt\n!source/\n!source/**\n"
            "!.dockerignore\n!Dockerfile\n"
        )


# --- source snapshot -------------------------------------------------------

GOLDEN_SNAPSHOT_DIGEST = (
    "4e9326d5d303231a48a42def8ee5246614934f2af4690ab4d09e0da25ac2dd2f"
)


def _write_project(root: Path, package: str = "demo") -> Project:
    """Write a minimal project tree the snapshot copies."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "neurogen.toml").write_text(
        f'[project]\npackage = "{package}"\n'
        f'experiments = "{package}.experiments"\n',
        encoding="utf-8",
    )
    (root / "pyproject.toml").write_text(
        "[build-system]\n"
        'requires = ["setuptools>=77"]\n'
        'build-backend = "setuptools.build_meta"\n'
        "\n[project]\n"
        'name = "demo"\n'
        'version = "0.1.0"\n',
        encoding="utf-8",
    )
    (root / "config.toml").write_text("[runtime]\n", encoding="utf-8")
    config = root / "config"
    config.mkdir()
    (config / "instance.toml").write_text("[train]\n", encoding="utf-8")
    package_dir = root / package
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    return Project(
        root=root,
        package=package,
        experiments=f"{package}.experiments",
        marker=root / "neurogen.toml",
    )


def _snapshot_files(root: Path) -> list[str]:
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    )


PAYLOAD_FILES = [
    "config.toml",
    "config/instance.toml",
    "demo/__init__.py",
    "neurogen.toml",
    "pyproject.toml",
]


class TestSourceSnapshotPayload:
    def test_snapshot_copies_the_project_payload(self, tmp_path: Path) -> None:
        project = _write_project(tmp_path / "demo")

        snapshot = snapshot_project(project, tmp_path / "snapshot")

        assert isinstance(snapshot, ProjectSnapshot)
        assert snapshot.root == (tmp_path / "snapshot").resolve()
        assert _snapshot_files(snapshot.root) == PAYLOAD_FILES
        assert snapshot.files == 5
        assert snapshot.bytes == sum(
            path.stat().st_size
            for path in (tmp_path / "demo").rglob("*")
            if path.is_file()
        )
        assert len(snapshot.digest) == 64

    def test_snapshot_accepts_a_project_root_and_a_marker(
        self, tmp_path: Path
    ) -> None:
        project = _write_project(tmp_path / "demo")

        from_root = snapshot_project(project.root, tmp_path / "from-root")
        from_marker = snapshot_project(project.marker, tmp_path / "from-marker")

        assert from_root.digest == from_marker.digest
        assert from_root.files == from_marker.files

    def test_snapshot_copies_empty_directories(self, tmp_path: Path) -> None:
        project = _write_project(tmp_path / "demo")
        (project.root / "empty").mkdir()

        snapshot = snapshot_project(project, tmp_path / "snapshot")

        assert (snapshot.root / "empty").is_dir()
        assert snapshot.files == 5


class TestSourceSnapshotExcludes:
    def test_default_excludes_drop_caches_and_secrets(
        self, tmp_path: Path
    ) -> None:
        project = _write_project(tmp_path / "demo")
        root = project.root
        (root / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (root / ".env.local").write_text("SECRET=2\n", encoding="utf-8")
        (root / "demo" / "__pycache__").mkdir()
        (root / "demo" / "__pycache__" / "module.pyc").write_bytes(b"")
        (root / ".git").mkdir()
        (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
        (root / "logs").mkdir()
        (root / "logs" / "run.log").write_text("line\n", encoding="utf-8")
        (root / "nested" / "dist").mkdir(parents=True)
        (root / "nested" / "dist" / "wheel.whl").write_bytes(b"")
        (root / "key.pem").write_text("key\n", encoding="utf-8")

        snapshot = snapshot_project(project, tmp_path / "snapshot")

        assert _snapshot_files(snapshot.root) == PAYLOAD_FILES
        assert snapshot.excluded == tuple(sorted(DEFAULT_EXCLUDES))

    def test_user_excludes_add_patterns(self, tmp_path: Path) -> None:
        project = _write_project(tmp_path / "demo")
        (project.root / "data").mkdir()
        (project.root / "data" / "big.csv").write_text("a\n", encoding="utf-8")
        (project.root / "notes.txt").write_text("notes\n", encoding="utf-8")

        snapshot = snapshot_project(
            project,
            tmp_path / "snapshot",
            excludes=("data", "*.txt", ".env.*"),
        )

        assert _snapshot_files(snapshot.root) == PAYLOAD_FILES
        assert "data" in snapshot.excluded
        assert "*.txt" in snapshot.excluded
        assert snapshot.excluded == tuple(sorted(snapshot.excluded))


class TestSourceSnapshotDigest:
    def test_digest_matches_the_pinned_golden_value(
        self, tmp_path: Path
    ) -> None:
        project = _write_project(tmp_path / "demo")
        script = project.root / "run.sh"
        script.write_bytes(b"#!/bin/sh\n")
        script.chmod(0o755)

        snapshot = snapshot_project(project, tmp_path / "snapshot")

        assert snapshot.digest == GOLDEN_SNAPSHOT_DIGEST

    def test_digest_is_deterministic_across_destinations(
        self, tmp_path: Path
    ) -> None:
        project = _write_project(tmp_path / "demo")

        first = snapshot_project(project, tmp_path / "one")
        second = snapshot_project(project, tmp_path / "two")

        assert first.digest == second.digest
        assert first.files == second.files
        assert first.bytes == second.bytes

    def test_large_file_digest_is_deterministic(self, tmp_path: Path) -> None:
        project = _write_project(tmp_path / "demo")
        payload = bytes(range(256)) * 32768  # 8 MiB, well past one hash chunk.
        (project.root / "demo" / "payload.bin").write_bytes(payload)

        first = snapshot_project(project, tmp_path / "one")
        second = snapshot_project(project, tmp_path / "two")

        source_bytes = sum(
            path.stat().st_size
            for path in project.root.rglob("*")
            if path.is_file()
        )
        assert first.digest == second.digest
        assert first.bytes == second.bytes == source_bytes
        assert first.files == second.files == 6
        assert (first.root / "demo" / "payload.bin").read_bytes() == payload

    def test_digest_changes_with_content(self, tmp_path: Path) -> None:
        project = _write_project(tmp_path / "demo")
        before = snapshot_project(project, tmp_path / "before")
        (project.root / "demo" / "__init__.py").write_text(
            "x = 1\n", encoding="utf-8"
        )
        after = snapshot_project(project, tmp_path / "after")

        assert before.digest != after.digest


class TestSourceSnapshotModes:
    def test_executable_bit_is_preserved_and_modes_normalised(
        self, tmp_path: Path
    ) -> None:
        project = _write_project(tmp_path / "demo")
        script = project.root / "run.sh"
        script.write_text("#!/bin/sh\n", encoding="utf-8")
        script.chmod(0o755)
        data = project.root / "data.txt"
        data.write_text("data\n", encoding="utf-8")
        data.chmod(0o600)

        snapshot = snapshot_project(project, tmp_path / "snapshot")

        assert stat.S_IMODE((snapshot.root / "run.sh").stat().st_mode) == 0o755
        assert (
            stat.S_IMODE((snapshot.root / "data.txt").stat().st_mode) == 0o644
        )
        assert stat.S_IMODE((snapshot.root / "demo").stat().st_mode) == 0o755
        assert all(
            (snapshot.root / name).stat().st_mtime == 315532800
            for name in ("run.sh", "data.txt", "demo", "config")
        )


class TestSourceSnapshotSymlinksAndSpecialFiles:
    def test_symlink_inside_the_project_is_copied(self, tmp_path: Path) -> None:
        project = _write_project(tmp_path / "demo")
        (project.root / "linked.py").symlink_to(
            project.root / "demo" / "__init__.py"
        )

        snapshot = snapshot_project(project, tmp_path / "snapshot")

        linked = snapshot.root / "linked.py"
        assert linked.is_file() and not linked.is_symlink()
        assert linked.read_bytes() == (
            project.root / "demo" / "__init__.py"
        ).read_bytes()

    def test_symlink_outside_the_project_is_rejected(
        self, tmp_path: Path
    ) -> None:
        project = _write_project(tmp_path / "demo")
        outside = tmp_path / "outside.txt"
        outside.write_text("outside\n", encoding="utf-8")
        (project.root / "escape.txt").symlink_to(outside)

        with pytest.raises(ValueError, match="resolves outside the project root"):
            snapshot_project(project, tmp_path / "snapshot")

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires os.mkfifo")
    def test_fifo_is_rejected(self, tmp_path: Path) -> None:
        project = _write_project(tmp_path / "demo")
        os.mkfifo(project.root / "pipe")

        with pytest.raises(ValueError, match="is a FIFO"):
            snapshot_project(project, tmp_path / "snapshot")

    def test_socket_is_rejected(self, tmp_path: Path) -> None:
        project = _write_project(tmp_path / "demo")
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            server.bind(str(project.root / "sock"))
            with pytest.raises(ValueError, match="is a socket"):
                snapshot_project(project, tmp_path / "snapshot")
        finally:
            server.close()

    def test_destination_inside_the_project_is_rejected(
        self, tmp_path: Path
    ) -> None:
        project = _write_project(tmp_path / "demo")

        with pytest.raises(ValueError, match="overlaps the project root"):
            snapshot_project(project, project.root / "snapshot")


class TestSourceSnapshotDiscovery:
    def test_snapshot_supports_cli_discovery_and_a_bare_experiment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        package = "snapshot_demo"
        root = tmp_path / "project"
        root.mkdir()
        (root / "neurogen.toml").write_text(
            f'[project]\npackage = "{package}"\n'
            f'experiments = "{package}.experiments"\n',
            encoding="utf-8",
        )
        package_dir = root / package
        package_dir.mkdir()
        (package_dir / "__init__.py").write_text("", encoding="utf-8")
        experiments = package_dir / "experiments"
        experiments.mkdir()
        (experiments / "__init__.py").write_text("", encoding="utf-8")
        (experiments / "example.py").write_text(
            'experiment_name = "snapshot-example"\n', encoding="utf-8"
        )

        snapshot = snapshot_project(root, tmp_path / "snapshot")
        monkeypatch.chdir(snapshot.root)
        monkeypatch.setattr(sys, "path", list(sys.path))
        for name in list(sys.modules):
            if name == package or name.startswith(f"{package}."):
                sys.modules.pop(name, None)
        try:
            project = resolve_project()
            assert project is not None
            assert project.root == snapshot.root
            assert project.package == package

            ensure_importable(project)
            imported = importlib.import_module(package)
            assert Path(imported.__file__).resolve() == (
                snapshot.root / package / "__init__.py"
            )

            from neurogen.config.loader import resolve_experiment

            ref = resolve_experiment("example", project=project)
            assert ref.module == f"{package}.experiments.example"
            assert ref.source == (
                snapshot.root / package / "experiments" / "example.py"
            )
        finally:
            for name in list(sys.modules):
                if name == package or name.startswith(f"{package}."):
                    sys.modules.pop(name, None)
