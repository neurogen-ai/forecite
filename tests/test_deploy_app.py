"""``neurogen deploy`` command tests (0.10.0 project-wheel deployment).

Mock-based: the Modal CLI, framework build, and project build are faked so the
tests pin project auto-detection, the shim environment, the app-name rule, and
the auth preflight without a Modal account or a network. A real remote smoke
run stays an owner action.
"""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from neurogen import __version__
from neurogen.apps import deploy
from neurogen.cli import app as cli_app
from neurogen.image import ProjectWheels
from neurogen.project import Project

runner = CliRunner()

PROJECT_NAME = "demo"
PROJECT_VERSION = "1.2.3"


def _write_wheel(
    directory: Path,
    *,
    name: str = "neurogen",
    version: str = __version__,
    package: str = "neurogen",
) -> Path:
    """Write a minimal but well-formed wheel with a package and metadata."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{name}-{version}"
    wheel = directory / f"{stem}-py3-none-any.whl"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(f"{stem}.dist-info/METADATA", metadata)
        archive.writestr(f"{stem}.dist-info/top_level.txt", f"{package}\n")
        archive.writestr(f"{package}/__init__.py", "")
    return wheel


def _project(
    tmp_path: Path,
    *,
    version: str = PROJECT_VERSION,
    build_backend: str | None = "setuptools.build_meta",
    dynamic: str = "",
    dependencies: str = "",
) -> Path:
    """Write a minimal project marker and static pyproject manifest."""
    root = tmp_path / "demo"
    root.mkdir()
    (root / "neurogen.toml").write_text(
        '[project]\npackage = "demo"\nexperiments = "demo.experiments"\n',
        encoding="utf-8",
    )
    build = (
        "[build-system]\n"
        'requires = ["setuptools>=77"]\n'
        f'build-backend = "{build_backend}"\n\n'
        if build_backend is not None
        else ""
    )
    version_line = "" if dynamic == "version" else f'version = "{version}"\n'
    dependency_line = (
        "dynamic = [\"version\"]\n"
        if dynamic == "version"
        else (
            'dynamic = ["dependencies"]\n'
            if dynamic == "dependencies"
            else f"dependencies = [{dependencies}]\n"
        )
    )
    (root / "pyproject.toml").write_text(
        build
        + "[project]\n"
        + 'name = "demo"\n'
        + version_line
        + dependency_line
        + "\n[tool.neurogen]\n"
        + 'package = "demo"\n'
        + 'experiments = "demo.experiments"\n',
        encoding="utf-8",
    )
    return root


def _add_config(root: Path, body: str) -> None:
    (root / "config.toml").write_text(body, encoding="utf-8")


class _FakeRun:
    """Records subprocess invocations and answers token/deploy calls."""

    def __init__(self, *, token_code: int = 0, deploy_code: int = 0) -> None:
        self.commands: list[tuple[list[str], dict]] = []
        self._token_code = token_code
        self._deploy_code = deploy_code

    def __call__(
        self, command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        self.commands.append((command, kwargs))
        if "token" in command:
            return subprocess.CompletedProcess(
                command,
                self._token_code,
                "Token: ak-abc\n" if self._token_code == 0 else "",
                "" if self._token_code == 0 else "Token not found",
            )
        return subprocess.CompletedProcess(
            command, self._deploy_code, "deploy output", ""
        )

    def deploy_command(self) -> list[str]:
        return next(command for command, _ in self.commands if "deploy" in command)

    def token_commands(self) -> list[list[str]]:
        return [command for command, _ in self.commands if "token" in command]


def _install_fake(
    monkeypatch: pytest.MonkeyPatch, fake: _FakeRun, *, modal_binary: str | None
) -> None:
    monkeypatch.setattr(deploy.subprocess, "run", fake)
    monkeypatch.setattr(deploy.shutil, "which", lambda name: modal_binary)


def _install_builders(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    framework_version: str = __version__,
    project_version: str = PROJECT_VERSION,
    project_name: str = PROJECT_NAME,
) -> dict[str, list[object]]:
    """Fake the framework and project builds and record their calls."""
    calls: dict[str, list[object]] = {"framework": [], "project": []}
    checkout = tmp_path / "checkout"
    local_wheel = _write_wheel(
        checkout / "dist", name="localdep", version="0.1.0", package="localdep"
    )

    def fake_framework(source_root: Path, out_dir: Path) -> Path:
        calls["framework"].append((source_root, out_dir))
        return _write_wheel(out_dir, version=framework_version)

    def fake_project(project: Project) -> ProjectWheels:
        calls["project"].append(project)
        dist = project.root / "dist"
        project_wheel = _write_wheel(
            dist,
            name=project_name,
            version=project_version,
            package="demo",
        )
        return ProjectWheels(
            project=project_wheel,
            local=(local_wheel,),
            external=("pandas>=2.0", "requests==2.32.0"),
        )

    monkeypatch.setattr(deploy, "distribution_source_root", lambda: checkout)
    monkeypatch.setattr(deploy, "build_wheel", fake_framework)
    monkeypatch.setattr(deploy, "build_project_wheels", fake_project)
    return calls


def _shim(root: Path) -> Path:
    return (root / deploy.SHIM_NAME).resolve()


# --- pure helpers ----------------------------------------------------------


def test_shim_path_is_rooted_in_the_resolved_project(tmp_path: Path) -> None:
    root = _project(tmp_path)
    project = Project(
        root=root,
        package="demo",
        experiments="demo.experiments",
        marker=root / "neurogen.toml",
    )
    assert deploy.shim_path(project) == (root / deploy.SHIM_NAME).resolve()


def test_shim_path_falls_back_to_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert deploy.shim_path(None) == (tmp_path / deploy.SHIM_NAME).resolve()


def test_render_shim_with_only_a_framework_wheel_keeps_the_old_shape(
    tmp_path: Path,
) -> None:
    wheel = _write_wheel(tmp_path)
    source = deploy.render_shim(wheel)

    assert f"os.environ[{deploy.MODAL_WHEEL_ENV_VAR!r}] = {str(wheel)!r}" in source
    assert "from neurogen.runtime.modal_runtime import app" in source
    assert source.index("os.environ[") < source.index("import app")


def test_render_shim_pins_every_deployment_input_before_the_import(
    tmp_path: Path,
) -> None:
    framework = _write_wheel(tmp_path / "framework")
    project = _write_wheel(
        tmp_path / "project", name="demo", version=PROJECT_VERSION, package="demo"
    )
    local = _write_wheel(
        tmp_path / "local", name="localdep", version="0.1.0", package="localdep"
    )
    source = deploy.render_shim(
        framework,
        project_wheel=project,
        dependency_wheels=(local,),
        external_dependencies=("pandas>=2.0",),
        project_name="demo",
        project_version=PROJECT_VERSION,
        project_sha256="a" * 64,
        app_name="custom-app",
    )

    assert source.index("os.environ[") < source.index("import app")
    assert (
        f"os.environ[{deploy.MODAL_PROJECT_WHEEL_ENV_VAR!r}] = {str(project)!r}"
        in source
    )
    assert (
        f"os.environ[{deploy.MODAL_DEPENDENCY_WHEELS_ENV_VAR!r}] = "
        f"{json.dumps([str(local)])!r}"
    ) in source
    assert (
        f"os.environ[{deploy.MODAL_EXTERNAL_DEPENDENCIES_ENV_VAR!r}] = "
        f"{json.dumps(['pandas>=2.0'])!r}"
    ) in source
    assert f"os.environ[{deploy.MODAL_APP_NAME_ENV_VAR!r}] = 'custom-app'" in source


def test_wheel_version_reads_the_core_metadata(tmp_path: Path) -> None:
    assert deploy.wheel_version(_write_wheel(tmp_path, version="2.3.4")) == "2.3.4"


def test_wheel_version_rejects_a_non_wheel(tmp_path: Path) -> None:
    path = tmp_path / "neurogen-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("README.txt", "not a wheel")
    with pytest.raises(ValueError, match="well-formed wheel"):
        deploy.wheel_version(path)


def test_distribution_source_root_finds_the_checkout() -> None:
    root = deploy.distribution_source_root()
    assert root is not None
    assert (root / "pyproject.toml").is_file()
    assert (root / "src" / "neurogen" / "__init__.py").is_file()


def test_shim_name_is_gitignored_by_init_and_the_checkout(tmp_path: Path) -> None:
    from neurogen.apps.init import _gitignore_block

    assert deploy.SHIM_NAME in _gitignore_block("demo")
    repo_gitignore = Path(__file__).resolve().parents[1] / ".gitignore"
    assert deploy.SHIM_NAME in repo_gitignore.read_text(encoding="utf-8")


# --- CLI end-to-end with a faked CLI and builds ---------------------------


def test_deploy_outside_a_project_fails_before_the_modal_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(cli_app, ["deploy"])

    assert result.exit_code != 0
    assert "requires a project" in result.output
    assert fake.commands == []


def test_deploy_auto_detects_the_project_and_pins_both_wheels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")
    calls = _install_builders(monkeypatch, tmp_path)

    result = runner.invoke(
        cli_app, ["--project", str(root), "deploy", "--tag", "v1"]
    )

    assert result.exit_code == 0, result.output
    shim = _shim(root)
    assert shim.is_file()
    assert fake.deploy_command() == [
        "/usr/bin/modal",
        "deploy",
        str(shim),
        "--strategy",
        "rolling",
        "--tag",
        "v1",
    ]
    # The shim is the only project-root path handed to the Modal CLI.
    for arg in fake.deploy_command():
        if arg.startswith(str(root)):
            assert arg == str(shim)
    assert fake.deploy_command().count(str(shim)) == 1
    assert calls["framework"] and calls["project"]

    source = shim.read_text(encoding="utf-8")
    project_wheel = root / "dist" / f"demo-{PROJECT_VERSION}-py3-none-any.whl"
    assert f"os.environ[{deploy.MODAL_PROJECT_WHEEL_ENV_VAR!r}] = {str(project_wheel)!r}" in source
    assert f"os.environ[{deploy.MODAL_PROJECT_NAME_ENV_VAR!r}] = 'demo'" in source
    assert f"os.environ[{deploy.MODAL_PROJECT_VERSION_ENV_VAR!r}] = '{PROJECT_VERSION}'" in source
    assert f"os.environ[{deploy.MODAL_APP_NAME_ENV_VAR!r}] = 'demo'" in source
    assert "Deploying to Modal app 'demo'" in result.output
    assert "local_dependencies=1" in result.output
    assert "external_dependencies=2" in result.output


def test_deploy_uses_the_explicit_framework_wheel_without_building(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    wheel = _write_wheel(tmp_path)
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")
    calls = _install_builders(monkeypatch, tmp_path)

    result = runner.invoke(
        cli_app, ["--project", str(root), "deploy", "--wheel", str(wheel)]
    )

    assert result.exit_code == 0, result.output
    assert calls["framework"] == []
    assert str(wheel) in _shim(root).read_text(encoding="utf-8")


def test_project_wheel_stages_into_dist_without_building_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    framework = _write_wheel(tmp_path / "framework")
    project_wheel = _write_wheel(
        tmp_path / "prebuilt",
        name=PROJECT_NAME,
        version=PROJECT_VERSION,
        package="demo",
    )
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    def _fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("must not build the project wheel")

    monkeypatch.setattr(deploy, "build_project_wheels", _fail)

    result = runner.invoke(
        cli_app,
        [
            "--project",
            str(root),
            "deploy",
            "--wheel",
            str(framework),
            "--project-wheel",
            str(project_wheel),
        ],
    )

    assert result.exit_code == 0, result.output
    canonical = root / "dist" / project_wheel.name
    assert canonical.is_file()
    assert str(canonical) in _shim(root).read_text(encoding="utf-8")


def test_deploy_fails_without_a_project_pyproject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / "neurogen.toml").write_text(
        '[project]\npackage = "demo"\n', encoding="utf-8"
    )
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    result = runner.invoke(cli_app, ["--project", str(root), "deploy"])

    assert result.exit_code != 0
    assert "no pyproject.toml" in result.output
    assert fake.commands == []


def test_deploy_fails_without_a_build_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path, build_backend=None)
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    result = runner.invoke(cli_app, ["--project", str(root), "deploy"])

    assert result.exit_code != 0
    assert "[build-system]" in result.output
    assert fake.commands == []


def test_deploy_rejects_a_dynamic_project_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path, dynamic="version")
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    result = runner.invoke(cli_app, ["--project", str(root), "deploy"])

    assert result.exit_code != 0
    assert "dynamic version" in result.output
    assert fake.commands == []


def test_deploy_rejects_dynamic_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path, dynamic="dependencies")
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    result = runner.invoke(cli_app, ["--project", str(root), "deploy"])

    assert result.exit_code != 0
    assert "dynamic dependencies" in result.output
    assert fake.commands == []


def test_deploy_rejects_a_project_wheel_passed_as_the_framework_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    project_wheel = _write_wheel(
        tmp_path / "prebuilt",
        name=PROJECT_NAME,
        version=PROJECT_VERSION,
        package="demo",
    )
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    result = runner.invoke(
        cli_app, ["--project", str(root), "deploy", "--wheel", str(project_wheel)]
    )

    assert result.exit_code != 0
    assert "--wheel expects the neurogen framework wheel" in result.output
    assert "--project-wheel" in result.output
    assert fake.commands == []


def test_deploy_rejects_a_framework_wheel_version_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    wheel = _write_wheel(tmp_path, version="0.0.1")
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    result = runner.invoke(
        cli_app, ["--project", str(root), "deploy", "--wheel", str(wheel)]
    )

    assert result.exit_code != 0
    assert "must run the client version" in result.output
    assert "deploy" not in [command[1] for command, _ in fake.commands]


def test_deploy_rejects_a_project_wheel_version_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    framework = _write_wheel(tmp_path / "framework")
    project_wheel = _write_wheel(
        tmp_path / "prebuilt",
        name=PROJECT_NAME,
        version="9.9.9",
        package="demo",
    )
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    result = runner.invoke(
        cli_app,
        [
            "--project",
            str(root),
            "deploy",
            "--wheel",
            str(framework),
            "--project-wheel",
            str(project_wheel),
        ],
    )

    assert result.exit_code != 0
    assert PROJECT_VERSION in result.output
    assert "deploy" not in [command[1] for command, _ in fake.commands]


def test_deploy_rejects_a_missing_project_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    framework = _write_wheel(tmp_path / "framework")
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    result = runner.invoke(
        cli_app,
        [
            "--project",
            str(root),
            "deploy",
            "--wheel",
            str(framework),
            "--project-wheel",
            str(tmp_path / "missing.whl"),
        ],
    )

    assert result.exit_code != 0
    assert "Project wheel not found" in result.output
    assert "deploy" not in [command[1] for command, _ in fake.commands]


def test_project_app_name_comes_from_config_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    _add_config(root, '[runtime.modal]\napp_name = "custom-app"\n')
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")
    _install_builders(monkeypatch, tmp_path)

    result = runner.invoke(cli_app, ["--project", str(root), "deploy"])

    assert result.exit_code == 0, result.output
    source = _shim(root).read_text(encoding="utf-8")
    assert f"os.environ[{deploy.MODAL_APP_NAME_ENV_VAR!r}] = 'custom-app'" in source


def test_project_app_name_falls_back_to_the_distribution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")
    _install_builders(monkeypatch, tmp_path)

    result = runner.invoke(cli_app, ["--project", str(root), "deploy"])

    assert result.exit_code == 0, result.output
    source = _shim(root).read_text(encoding="utf-8")
    assert f"os.environ[{deploy.MODAL_APP_NAME_ENV_VAR!r}] = 'demo'" in source


def test_deploy_rejects_a_local_tagged_torch_without_an_index_before_modal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    _add_config(
        root,
        "[runtime.modal]\n"
        'torch_version = "2.6.0+cu124"\n'
        'torch_index_url = ""\n',
    )
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    result = runner.invoke(cli_app, ["--project", str(root), "deploy"])

    assert result.exit_code != 0
    assert "torch_index_url" in result.output
    assert fake.commands == []


def test_deploy_rejects_unknown_modal_config_before_modal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    _add_config(root, "[runtime.modal]\ngpus = 8\n")
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    result = runner.invoke(cli_app, ["--project", str(root), "deploy"])

    assert result.exit_code != 0
    assert "Unknown keys" in result.output
    assert fake.commands == []


def test_deploy_fails_without_the_modal_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary=None)

    result = runner.invoke(cli_app, ["--project", str(root), "deploy"])

    assert result.exit_code != 0
    assert "modal CLI not found on PATH" in result.output
    assert fake.commands == []


def test_deploy_fails_when_modal_is_not_authenticated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    fake = _FakeRun(token_code=1)
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")
    calls = _install_builders(monkeypatch, tmp_path)

    result = runner.invoke(cli_app, ["--project", str(root), "deploy"])

    assert result.exit_code != 0
    assert "Modal is not authenticated" in result.output
    assert calls["framework"] == []
    assert not _shim(root).exists()


def test_deploy_falls_back_to_modal_token_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Modal 1.6 renamed ``token current`` to ``token info``."""
    root = _project(tmp_path)
    framework = _write_wheel(tmp_path / "framework")
    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command[2] == "current":
            return subprocess.CompletedProcess(
                command, 2, "", "Error: No such command 'current'."
            )
        return subprocess.CompletedProcess(command, 0, "Token: ak-abc\n", "")

    monkeypatch.setattr(deploy.subprocess, "run", run)
    monkeypatch.setattr(deploy.shutil, "which", lambda name: "/usr/bin/modal")
    _install_builders(monkeypatch, tmp_path)

    result = runner.invoke(
        cli_app,
        [
            "--project",
            str(root),
            "deploy",
            "--wheel",
            str(framework),
        ],
    )

    assert result.exit_code == 0, result.output
    assert [command[2] for command in calls if command[1] == "token"] == [
        "current",
        "info",
    ]


def test_deploy_seeds_the_token_from_the_project_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    (root / ".env").write_text(
        "MODAL_TOKEN_ID=ak-from-dotenv\nMODAL_TOKEN_SECRET=as-from-dotenv\n",
        encoding="utf-8",
    )
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")
    _install_builders(monkeypatch, tmp_path)
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)

    result = runner.invoke(cli_app, ["--project", str(root), "deploy"])

    assert result.exit_code == 0, result.output
    for command, kwargs in fake.commands:
        assert kwargs["env"]["MODAL_TOKEN_ID"] == "ak-from-dotenv"
        assert kwargs["env"]["MODAL_TOKEN_SECRET"] == "as-from-dotenv"


def test_deploy_does_not_override_an_exported_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    (root / ".env").write_text("MODAL_TOKEN_ID=ak-from-dotenv\n", encoding="utf-8")
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")
    _install_builders(monkeypatch, tmp_path)
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-from-shell")

    result = runner.invoke(cli_app, ["--project", str(root), "deploy"])

    assert result.exit_code == 0, result.output
    assert fake.commands[0][1]["env"]["MODAL_TOKEN_ID"] == "ak-from-shell"


def test_deploy_reports_a_failed_modal_deploy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    framework = _write_wheel(tmp_path / "framework")
    fake = _FakeRun(deploy_code=1)
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")
    _install_builders(monkeypatch, tmp_path)

    result = runner.invoke(
        cli_app,
        ["--project", str(root), "deploy", "--wheel", str(framework)],
    )

    assert result.exit_code == 1
    assert fake.deploy_command()[-2:] == ["--strategy", "rolling"]


def test_deploy_passes_the_requested_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    framework = _write_wheel(tmp_path / "framework")
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")
    _install_builders(monkeypatch, tmp_path)

    result = runner.invoke(
        cli_app,
        [
            "--project",
            str(root),
            "deploy",
            "--wheel",
            str(framework),
            "--env",
            "staging",
        ],
    )

    assert result.exit_code == 0, result.output
    assert fake.deploy_command()[-2:] == ["--env", "staging"]


def test_framework_and_project_builders_are_the_shared_image_helpers() -> None:
    import neurogen.image as image

    assert deploy.build_wheel is image.build_wheel
    assert deploy.build_project_wheels is image.build_project_wheels
    assert deploy.distribution_source_root is image.distribution_source_root


def test_deploy_command_is_registered() -> None:
    result = runner.invoke(cli_app, ["--help"])
    assert result.exit_code == 0, result.output
    assert "deploy" in result.output
