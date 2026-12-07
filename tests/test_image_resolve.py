"""Tests for the image plan resolver (0.13.0)."""

from __future__ import annotations

import dataclasses
import inspect
import logging
import zipfile
from pathlib import Path

import pytest

from neurogen import __version__
from neurogen.image import build as build_mod
from neurogen.image import resolve as resolve_mod
from neurogen.image.context import CONTEXT_DIR, write_image_context
from neurogen.image.dockerfile import render_dockerfile
from neurogen.image.plan import (
    FRAMEWORK_VERSION_ENV,
    IMAGE_FORMAT,
    IMAGE_FORMAT_ENV,
    ImageConfig,
    TorchSpec,
)
from neurogen.image.resolve import resolve_image_plan
from neurogen.project import Project

MISSING_PROJECT = (
    "neurogen image export requires a project. Run it inside a project (one "
    "with neurogen.toml or a [tool.neurogen] pyproject table), or pass the "
    "root --project option."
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


# --- failure modes ---------------------------------------------------------


def test_requires_a_project(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as excinfo:
        resolve_image_plan(_config(), work_dir=tmp_path / "work")
    assert str(excinfo.value) == MISSING_PROJECT


def test_rejects_an_unknown_framework_option(tmp_path: Path) -> None:
    project = _demo_project(tmp_path, version="0.1.0")
    with pytest.raises(ValueError, match="--framework"):
        resolve_image_plan(
            _config(),
            project=project,
            framework="pypi",
            work_dir=tmp_path / "work",
        )


def test_requires_a_work_dir(tmp_path: Path) -> None:
    project = _demo_project(tmp_path)
    with pytest.raises(ValueError, match="work_dir"):
        resolve_image_plan(_config(), project=project)


@pytest.mark.parametrize(
    ("config", "pattern"),
    [
        (
            ImageConfig(base_image="", python_version="3.12"),
            r"\[image\].base_image must be a non-empty string",
        ),
        (
            ImageConfig(base_image="python:3.12-slim", python_version="py3.12"),
            r"\[image\].python_version must look like '3.12'",
        ),
    ],
)
def test_rejects_an_invalid_config_before_resolving(
    tmp_path: Path, config: ImageConfig, pattern: str
) -> None:
    project = _demo_project(tmp_path)

    with pytest.raises(ValueError, match=pattern):
        resolve_image_plan(config, project=project, work_dir=tmp_path / "work")


def test_missing_explicit_framework_wheel(tmp_path: Path) -> None:
    project = _demo_project(tmp_path)
    with pytest.raises(ValueError, match="Framework wheel not found"):
        resolve_image_plan(
            _config(),
            project=project,
            framework_wheel=tmp_path / "missing.whl",
            work_dir=tmp_path / "work",
        )


def test_explicit_framework_wheel_version_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _demo_project(tmp_path)
    _stub_local_dependencies(monkeypatch)
    wheel = _write_wheel(
        tmp_path / "wheels" / "neurogen-9.9.9-py3-none-any.whl",
        name="neurogen",
        version="9.9.9",
        packages=("neurogen",),
    )

    with pytest.raises(ValueError, match="client is"):
        resolve_image_plan(
            _config(),
            project=project,
            framework_wheel=wheel,
            work_dir=tmp_path / "work",
        )


def test_explicit_framework_wheel_must_be_neurogen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _demo_project(tmp_path)
    _stub_local_dependencies(monkeypatch)
    wheel = _write_wheel(
        tmp_path / "wheels" / "other-0.1.0-py3-none-any.whl", name="other"
    )

    with pytest.raises(ValueError, match="framework wheel"):
        resolve_image_plan(
            _config(),
            project=project,
            framework_wheel=wheel,
            work_dir=tmp_path / "work",
        )


# --- framework selection ---------------------------------------------------


def test_checkout_framework_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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


# --- project wheels and requirements --------------------------------------


def test_generated_requirements_exclude_framework_torch_and_local_deps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    assert "pip install --no-cache-dir -r" not in dockerfile

    output = tmp_path / "out"
    write_image_context(plan, reference="demo-image:0.1.0-py3.12", output=output)
    assert not (output / CONTEXT_DIR / "requirements.txt").exists()


def test_explicit_requirements_with_no_entries_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _demo_project(tmp_path)
    _stub_local_dependencies(monkeypatch, external=("generated==3",))
    _stub_framework_pypi(monkeypatch)
    _write_requirements(
        project.root / "requirements-dev.txt", "# pinned\n", "config-dep==1", ""
    )

    plan = resolve_image_plan(
        _config(requirements="requirements-dev.txt"),
        project=project,
        work_dir=tmp_path / "work",
    )

    assert plan.requirements is not None
    assert plan.requirements.kind == "explicit"
    assert plan.requirements.path == (project.root / "requirements-dev.txt").resolve()
    assert plan.requirements.entries == ("config-dep==1",)


def test_missing_config_requirements_file_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
        ("-e ./local", "editable"),
        ("--editable=./local", "editable"),
        ("local-dep @ file:///tmp/local", "direct reference"),
        ("dep @ git+https://example.invalid/repo@abc1234", "git reference"),
        ("./vendor/dep-1.0-py3-none-any.whl", "local path"),
        ("https://example.invalid/dep-1.0-py3-none-any.whl", "direct reference"),
        ("-r base.txt", "option line"),
        ("-c constraints.txt", "option line"),
        ("--index-url https://example.invalid/simple", "option line"),
    ],
)
def test_rejects_uninstallable_requirements_entries(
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _demo_project(tmp_path)
    _stub_local_dependencies(monkeypatch)
    _stub_framework_pypi(monkeypatch)
    sha = "b" * 40
    fragment = (
        f"dep @ git+https://example.invalid/repo@{sha}#subdirectory=pkg"
    )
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


# --- project source snapshot ---------------------------------------------


def test_resolve_has_no_project_wheel_option() -> None:
    assert "project_wheel" not in inspect.signature(
        resolve_image_plan
    ).parameters


def test_project_source_snapshot_is_the_project_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _demo_project(tmp_path)
    generated = project.root / "out" / "demo-image"
    (generated / "context").mkdir(parents=True)
    (generated / "context" / "Dockerfile").write_text(
        "FROM scratch\n", encoding="utf-8"
    )
    (generated / "image.manifest.json").write_text("{}\n", encoding="utf-8")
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    assert dockerfile.count("pip install --no-cache-dir --no-deps") == 1


# --- torch, env, labels, secrets ------------------------------------------


def test_defaults_carry_fixed_env_and_project_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _demo_project(tmp_path)
    _stub_local_dependencies(monkeypatch)
    _stub_framework_pypi(monkeypatch)

    plan = resolve_image_plan(
        _config(),
        project=project,
        work_dir=tmp_path / "work",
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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


# --- logging ---------------------------------------------------------------


def test_logs_one_info_line_per_check_without_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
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
    assert "tag check:" in text
    assert "secret check:" in text
    assert "https://example.invalid/data" not in text
    assert "polars==1" not in text
