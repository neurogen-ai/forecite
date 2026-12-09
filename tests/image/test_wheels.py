"""Wheel inspection, packaging metadata, and project wheel staging.

Covers ``wheels.py`` (core metadata, package discovery, digests, the ``python
-m build`` frontend), ``manifest.py`` (strict packaging metadata), local
dependency discovery, and the project/dependency wheel staging in ``build.py``.
Wheels are written as small zip archives here, so nothing needs a real build.
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from neurogen.image import (
    ProjectWheels,
    build_project_wheels,
    clean_project_wheels,
    discover_dependency_closure,
    discover_local_dependencies,
    find_project_wheel,
    normalize_distribution,
    read_project_manifest,
    read_wheel_metadata,
    stage_project_wheel,
    wheel_contains_package,
    wheel_sha256,
)
from neurogen.image import build as build_mod
from neurogen.image import wheels as wheels_mod
from neurogen.project import Project


def _write_pyproject(
    root: Path,
    name: str,
    *,
    version: str = "0.1.0",
    dependencies: tuple[str, ...] = (),
    uv_sources: str = "",
    backend: str | None = "setuptools.build_meta",
    dynamic: str = "",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    build = (
        '[build-system]\nrequires = ["setuptools>=77"]\n'
        f'build-backend = "{backend}"\n'
        if backend is not None
        else ""
    )
    dynamic_line = f"dynamic = {dynamic}\n" if dynamic else ""
    deps = "[" + ", ".join(repr(dep) for dep in dependencies) + "]"
    text = (
        f"{build}\n[project]\nname = {name!r}\nversion = {version!r}\n"
        f"dependencies = {deps}\n{dynamic_line}"
    )
    if uv_sources:
        text += f"\n[tool.uv.sources]\n{uv_sources}\n"
    (root / "pyproject.toml").write_text(text, encoding="utf-8")
    return root


def _project(root: Path, package: str = "demo") -> Project:
    (root / "neurogen.toml").write_text(
        f'[project]\npackage = "{package}"\n'
        f'experiments = "{package}.experiments"\n',
        encoding="utf-8",
    )
    return Project(
        root=root,
        package=package,
        experiments=f"{package}.experiments",
        marker=root / "neurogen.toml",
    )


def _write_wheel(
    path: Path,
    *,
    name: str = "demo",
    version: str = "0.1.0",
    packages: tuple[str, ...] = ("demo",),
    top_level: bool = True,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dist = f"{name.replace('-', '_')}-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{dist}/METADATA", metadata)
        if top_level:
            archive.writestr(f"{dist}/top_level.txt", "\n".join(packages))
        for package in packages:
            archive.writestr(f"{package}/__init__.py", "")
        archive.writestr(
            f"{dist}/RECORD",
            "\n".join(f"{p}/__init__.py,," for p in packages),
        )
    return path


# --- wheel metadata --------------------------------------------------------


class TestWheelMetadata:
    def test_reads_metadata_packages_and_digest(self, tmp_path: Path) -> None:
        wheel = _write_wheel(
            tmp_path / "demo-1.2.3-py3-none-any.whl",
            name="Demo",
            version="1.2.3",
            packages=("demo", "demo_extra"),
        )
        metadata = read_wheel_metadata(wheel)

        assert metadata.name == "Demo"
        assert metadata.version == "1.2.3"
        assert metadata.packages == ("demo", "demo_extra")
        assert metadata.filename == wheel.name
        assert len(wheel_sha256(wheel)) == 64

    def test_infers_packages_without_top_level(self, tmp_path: Path) -> None:
        wheel = _write_wheel(
            tmp_path / "demo-0.1.0-py3-none-any.whl",
            packages=("demo",),
            top_level=False,
        )

        assert "demo" in read_wheel_metadata(wheel).packages

    def test_wheel_contains_package_handles_modules(self, tmp_path: Path) -> None:
        wheel = tmp_path / "demo-0.1.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr(
                "demo-0.1.0.dist-info/METADATA",
                "Name: demo\nVersion: 0.1.0\n",
            )
            archive.writestr("single.py", "")

        assert wheel_contains_package(wheel, "single")
        assert not wheel_contains_package(wheel, "missing")

    @pytest.mark.parametrize(
        ("contents", "message"),
        [
            pytest.param(
                {"README.txt": "not a wheel"},
                "well-formed wheel",
                id="no-metadata",
            ),
            pytest.param(
                {"demo-0.1.0.dist-info/METADATA": "Version: 0.1.0\n"},
                "missing Name or Version",
                id="missing-name",
            ),
        ],
    )
    def test_rejects_a_malformed_wheel(
        self,
        tmp_path: Path,
        contents: dict[str, str],
        message: str,
    ) -> None:
        wheel = tmp_path / "demo-0.1.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            for name, text in contents.items():
                archive.writestr(name, text)

        with pytest.raises(ValueError, match=message):
            read_wheel_metadata(wheel)


class TestBuildWheel:
    def test_build_wheel_runs_python_m_build(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = tmp_path / "source"
        source.mkdir()
        out_dir = tmp_path / "dist"
        seen: list[tuple[list[str], dict]] = []

        def fake_run(
            command: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            seen.append((command, kwargs))
            _write_wheel(
                Path(command[command.index("--outdir") + 1])
                / "demo-0.1.0-py3-none-any.whl"
            )
            return subprocess.CompletedProcess(command, 0, "", "")

        monkeypatch.setattr(wheels_mod.subprocess, "run", fake_run)
        built = wheels_mod.build_wheel(source, out_dir)

        assert built == out_dir / "demo-0.1.0-py3-none-any.whl"
        assert seen[0][0] == [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--outdir",
            str(out_dir),
        ]
        assert seen[0][1]["cwd"] == source

    def test_build_wheel_reports_a_missing_frontend(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_run(
            command: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                command, 1, "", "No module named build"
            )

        monkeypatch.setattr(wheels_mod.subprocess, "run", fake_run)

        with pytest.raises(ValueError, match="pip install build"):
            wheels_mod.build_wheel(tmp_path, tmp_path / "dist")


# --- strict manifest -------------------------------------------------------


class TestProjectManifest:
    def test_manifest_reads_base_fields(self, tmp_path: Path) -> None:
        root = _write_pyproject(
            tmp_path, "demo", dependencies=("polars==1", "torch")
        )

        manifest = read_project_manifest(root)

        assert manifest.name == "demo"
        assert manifest.version == "0.1.0"
        assert manifest.dependencies == ("polars==1", "torch")
        assert manifest.build_backend == "setuptools.build_meta"

    def test_manifest_requires_pyproject(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="no pyproject.toml"):
            read_project_manifest(tmp_path)

    def test_manifest_rejects_dynamic_version(self, tmp_path: Path) -> None:
        _write_pyproject(tmp_path, "demo", dynamic='["version"]')

        with pytest.raises(ValueError, match="dynamic version"):
            read_project_manifest(tmp_path)

    def test_manifest_rejects_missing_backend(self, tmp_path: Path) -> None:
        _write_pyproject(tmp_path, "demo", backend=None)

        with pytest.raises(ValueError, match="build backend"):
            read_project_manifest(tmp_path)


# --- local dependency discovery -------------------------------------------


class TestLocalDependencies:
    def test_direct_reference_is_local(self, tmp_path: Path) -> None:
        local = _write_pyproject(tmp_path / "local", "local-dep")
        root = _write_pyproject(
            tmp_path / "demo",
            "demo",
            dependencies=(
                f"local-dep @ {local.as_uri()}",
                "polars==1",
                "neurogen",
                "torch",
            ),
        )

        deps, external = discover_dependency_closure(root)

        assert [d.name for d in deps] == ["local-dep"]
        assert deps[0].root == local.resolve()
        assert external == ("polars==1",)

    def test_tool_uv_sources_path_is_local(self, tmp_path: Path) -> None:
        _write_pyproject(tmp_path / "local", "local-dep")
        root = _write_pyproject(
            tmp_path / "demo",
            "demo",
            dependencies=("local-dep",),
            uv_sources='local-dep = { path = "../local" }\n',
        )

        deps = discover_local_dependencies(root)

        assert [d.name for d in deps] == ["local-dep"]

    def test_local_dependencies_are_recursive(self, tmp_path: Path) -> None:
        _write_pyproject(
            tmp_path / "deep", "deep-dep", dependencies=("requests",)
        )
        _write_pyproject(
            tmp_path / "middle",
            "middle-dep",
            dependencies=("deep-dep @ " + (tmp_path / "deep").as_uri(),),
        )
        root = _write_pyproject(
            tmp_path / "demo",
            "demo",
            dependencies=("middle-dep @ " + (tmp_path / "middle").as_uri(),),
        )

        deps, external = discover_dependency_closure(root)

        assert [d.name for d in deps] == ["deep-dep", "middle-dep"]
        assert external == ("requests",)

    def test_cycle_is_rejected(self, tmp_path: Path) -> None:
        a = tmp_path / "a"
        b = tmp_path / "b"
        _write_pyproject(a, "a", dependencies=("b @ " + b.as_uri(),))
        _write_pyproject(b, "b", dependencies=("a @ " + a.as_uri(),))
        root = _write_pyproject(
            tmp_path / "demo", "demo", dependencies=("a @ " + a.as_uri(),)
        )

        with pytest.raises(ValueError, match="cycle"):
            discover_local_dependencies(root)

    def test_editable_and_git_are_rejected(self, tmp_path: Path) -> None:
        root = _write_pyproject(
            tmp_path / "demo",
            "demo",
            dependencies=("local-dep",),
            uv_sources='local-dep = { path = "../local", editable = true }\n',
        )

        with pytest.raises(ValueError, match="editable"):
            discover_local_dependencies(root)

        git_root = _write_pyproject(
            tmp_path / "gitdemo",
            "gitdemo",
            dependencies=("gitdep @ git+https://example.invalid/repo",),
        )

        with pytest.raises(ValueError, match="git dependency"):
            discover_local_dependencies(git_root)

    def test_duplicate_names_from_different_roots_fail(
        self, tmp_path: Path
    ) -> None:
        _write_pyproject(tmp_path / "one", "same")
        _write_pyproject(tmp_path / "two", "same")
        root = _write_pyproject(
            tmp_path / "demo",
            "demo",
            dependencies=(
                "same @ " + (tmp_path / "one").as_uri(),
                "same @ " + (tmp_path / "two").as_uri(),
            ),
        )

        with pytest.raises(ValueError, match="Duplicate"):
            discover_local_dependencies(root)


# --- project wheel staging -------------------------------------------------


def _fake_builder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_build(source_root: Path, out_dir: Path) -> Path:
        name = read_project_manifest(source_root).name
        filename = name.replace("-", "_")
        return _write_wheel(
            Path(out_dir) / f"{filename}-0.1.0-py3-none-any.whl",
            name=name,
            version="0.1.0",
            packages=(source_root.name,),
        )

    monkeypatch.setattr(build_mod, "build_wheel", fake_build)


class TestBuildProjectWheels:
    def test_build_project_wheels_uses_dist_and_keeps_unrelated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _fake_builder(tmp_path, monkeypatch)
        root = _write_pyproject(tmp_path / "demo", "demo")
        project = _project(root, package="demo")
        dist = root / "dist"
        _write_wheel(dist / "other-0.1.0-py3-none-any.whl", name="other")
        _write_wheel(
            dist / "demo-9.9.9-py3-none-any.whl", name="demo", version="9.9.9"
        )

        result = build_project_wheels(project)

        assert isinstance(result, ProjectWheels)
        assert result.project == dist / "demo-0.1.0-py3-none-any.whl"
        assert result.project_wheel == result.project
        assert result.dependency_wheels == ()
        assert (dist / "other-0.1.0-py3-none-any.whl").is_file()
        assert not (dist / "demo-9.9.9-py3-none-any.whl").exists()

    def test_build_project_wheels_builds_local_dependencies(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _fake_builder(tmp_path, monkeypatch)
        local = _write_pyproject(
            tmp_path / "local", "local-dep", dependencies=("requests",)
        )
        root = _write_pyproject(
            tmp_path / "demo",
            "demo",
            dependencies=("local-dep @ " + local.as_uri(), "polars==1"),
        )
        project = _project(root)

        result = build_project_wheels(project)

        assert result.external == ("polars==1", "requests")
        assert len(result.local) == 1
        assert result.local[0].name.startswith("local_dep-")

    def test_project_wheel_must_contain_the_marked_package(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _fake_builder(tmp_path, monkeypatch)
        root = _write_pyproject(tmp_path / "demo", "demo")
        project = _project(root, package="missing")

        with pytest.raises(ValueError, match="does not contain the package"):
            build_project_wheels(project)


class TestStageProjectWheel:
    def test_stage_and_find_project_wheel(self, tmp_path: Path) -> None:
        root = _write_pyproject(tmp_path / "demo", "demo")
        project = _project(root)
        source = _write_wheel(
            tmp_path / "incoming" / "demo-0.1.0-py3-none-any.whl",
            name="demo",
            packages=("demo",),
        )

        staged = stage_project_wheel(project, source)

        assert staged == (root / "dist" / source.name).resolve()
        assert find_project_wheel(project) == staged

    def test_stage_rejects_version_mismatch(self, tmp_path: Path) -> None:
        root = _write_pyproject(tmp_path / "demo", "demo", version="0.2.0")
        project = _project(root)
        source = _write_wheel(
            tmp_path / "incoming" / "demo-0.1.0-py3-none-any.whl",
            name="demo",
            version="0.1.0",
        )

        with pytest.raises(ValueError, match="declares"):
            stage_project_wheel(project, source)

    def test_clean_only_removes_the_project_distribution(
        self, tmp_path: Path
    ) -> None:
        root = _write_pyproject(tmp_path / "demo", "demo")
        project = _project(root)
        dist = root / "dist"
        _write_wheel(dist / "demo-0.1.0-py3-none-any.whl", name="demo")
        _write_wheel(dist / "other-0.1.0-py3-none-any.whl", name="other")

        clean_project_wheels(project)

        assert not (dist / "demo-0.1.0-py3-none-any.whl").exists()
        assert (dist / "other-0.1.0-py3-none-any.whl").is_file()

    def test_normalize_distribution_is_pep503(self) -> None:
        assert normalize_distribution("My_Project.Name") == "my-project-name"
