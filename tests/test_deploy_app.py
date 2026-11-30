"""``neurogen deploy`` command tests (plan section 8).

Mock-based: the Modal CLI and ``python -m build`` are faked so the tests pin
the command line, the shim, the auth preflight and the wheel handling without
a Modal account or a network. A real remote smoke run stays an owner action.
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from neurogen import __version__
from neurogen.apps import deploy
from neurogen.cli import app as cli_app
from neurogen.project import Project

runner = CliRunner()

WHEEL_NAME = f"neurogen-{__version__}-py3-none-any.whl"


def _write_wheel(directory: Path, version: str = __version__) -> Path:
    """Write a minimal wheel whose core metadata names ``version``."""
    directory.mkdir(parents=True, exist_ok=True)
    wheel = directory / f"neurogen-{version}-py3-none-any.whl"
    metadata = f"Metadata-Version: 2.1\nName: neurogen\nVersion: {version}\n"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(f"neurogen-{version}.dist-info/METADATA", metadata)
    return wheel


def _project(tmp_path: Path) -> Path:
    """Write a minimal neurogen project marker and return its root."""
    root = tmp_path / "demo"
    root.mkdir()
    (root / "neurogen.toml").write_text(
        '[project]\npackage = "demo"\nexperiments = "demo.experiments"\n',
        encoding="utf-8",
    )
    return root


class _FakeRun:
    """Records subprocess invocations and answers them from a script."""

    def __init__(
        self,
        *,
        wheel: Path | None = None,
        token_code: int = 0,
        deploy_code: int = 0,
    ) -> None:
        self.commands: list[tuple[list[str], dict]] = []
        self._wheel = wheel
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
        if "build" in command and "-m" in command:
            out_dir = Path(command[command.index("--outdir") + 1])
            if self._wheel is not None:
                self._wheel.replace(out_dir / self._wheel.name)
            return subprocess.CompletedProcess(command, 0, "built", "")
        return subprocess.CompletedProcess(
            command, self._deploy_code, "deploy output", ""
        )

    def deploy_command(self) -> list[str]:
        return next(command for command, _ in self.commands if "deploy" in command)

    def build_commands(self) -> list[list[str]]:
        return [
            command
            for command, _ in self.commands
            if "build" in command and "-m" in command
        ]


def _install_fake(
    monkeypatch: pytest.MonkeyPatch, fake: _FakeRun, *, modal_binary: str | None
) -> None:
    monkeypatch.setattr(deploy.subprocess, "run", fake)
    monkeypatch.setattr(deploy.shutil, "which", lambda name: modal_binary)


def _source_root(tmp_path: Path) -> Path:
    """A fake checkout root holding the wheel ``_FakeRun`` will emit."""
    root = tmp_path / "checkout"
    root.mkdir()
    return root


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


def test_render_shim_pins_the_absolute_wheel_and_reexports_the_app(
    tmp_path: Path,
) -> None:
    wheel = _write_wheel(tmp_path)
    source = deploy.render_shim(wheel)

    assert f"os.environ[{deploy.MODAL_WHEEL_ENV_VAR!r}] = {str(wheel)!r}" in source
    assert "from neurogen.runtime.modal_runtime import app" in source
    # The environment assignment must precede the import that builds the image.
    assert source.index("os.environ[") < source.index("import app")


def test_shim_name_is_gitignored_by_init_and_the_checkout(tmp_path: Path) -> None:
    from neurogen.apps.init import _gitignore_block

    assert deploy.SHIM_NAME in _gitignore_block("demo")
    repo_gitignore = Path(__file__).resolve().parents[1] / ".gitignore"
    assert deploy.SHIM_NAME in repo_gitignore.read_text(encoding="utf-8")


def test_wheel_version_reads_the_core_metadata(tmp_path: Path) -> None:
    assert deploy.wheel_version(_write_wheel(tmp_path, "2.3.4")) == "2.3.4"


def test_wheel_version_rejects_a_non_wheel(tmp_path: Path) -> None:
    path = tmp_path / "neurogen-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("README.txt", "not a wheel")
    with pytest.raises(Exception, match="well-formed wheel"):
        deploy.wheel_version(path)


def test_distribution_source_root_finds_the_checkout() -> None:
    """The running checkout is derived from the package location, not the cwd."""
    root = deploy.distribution_source_root()
    assert root is not None
    assert (root / "pyproject.toml").is_file()
    assert (root / "src" / "neurogen" / "__init__.py").is_file()


# --- CLI end-to-end with a faked CLI and build -----------------------------


def test_deploy_builds_the_wheel_and_shells_out_to_modal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    wheel = _write_wheel(_source_root(tmp_path))
    fake = _FakeRun(wheel=wheel)
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    result = runner.invoke(cli_app, ["--project", str(root), "deploy", "--tag", "v1"])

    assert result.exit_code == 0, result.output

    shim = (root / deploy.SHIM_NAME).resolve()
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
    # No user project file is ever handed to the CLI: the shim is the only
    # argument under the project root, and the wheel travels via the shim's
    # environment, not as a CLI argument.
    for arg in fake.deploy_command():
        if arg.startswith(str(root)):
            assert arg == str(shim)
    assert fake.deploy_command().count(str(shim)) == 1

    build = fake.build_commands()[0]
    assert build[:4] == [sys.executable, "-m", "build", "--wheel"]
    assert WHEEL_NAME in shim.read_text(encoding="utf-8")


def test_deploy_uses_the_explicit_wheel_without_building(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    wheel = _write_wheel(tmp_path)
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    result = runner.invoke(
        cli_app, ["--project", str(root), "deploy", "--wheel", str(wheel)]
    )

    assert result.exit_code == 0, result.output
    assert fake.build_commands() == []
    shim = (root / deploy.SHIM_NAME).resolve()
    assert str(wheel) in shim.read_text(encoding="utf-8")


def test_deploy_fails_without_the_modal_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary=None)

    result = runner.invoke(cli_app, ["deploy"])

    assert result.exit_code != 0
    assert "modal CLI not found on PATH" in result.output
    assert fake.commands == []


def test_deploy_fails_when_modal_is_not_authenticated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeRun(token_code=1)
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(cli_app, ["deploy"])

    assert result.exit_code != 0
    assert "Modal is not authenticated" in result.output
    assert fake.build_commands() == []
    assert not (tmp_path / deploy.SHIM_NAME).exists()


def test_deploy_falls_back_to_modal_token_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Modal 1.6 renamed ``token current`` to ``token info``."""
    root = _project(tmp_path)
    wheel = _write_wheel(tmp_path)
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

    result = runner.invoke(
        cli_app, ["--project", str(root), "deploy", "--wheel", str(wheel)]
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
    wheel = _write_wheel(tmp_path)
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)

    result = runner.invoke(
        cli_app, ["--project", str(root), "deploy", "--wheel", str(wheel)]
    )

    assert result.exit_code == 0, result.output
    for command, kwargs in fake.commands:
        assert kwargs["env"]["MODAL_TOKEN_ID"] == "ak-from-dotenv"
        assert kwargs["env"]["MODAL_TOKEN_SECRET"] == "as-from-dotenv"


def test_deploy_does_not_override_an_exported_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    (root / ".env").write_text("MODAL_TOKEN_ID=ak-from-dotenv\n", encoding="utf-8")
    wheel = _write_wheel(tmp_path)
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-from-shell")

    result = runner.invoke(
        cli_app, ["--project", str(root), "deploy", "--wheel", str(wheel)]
    )

    assert result.exit_code == 0, result.output
    assert fake.commands[0][1]["env"]["MODAL_TOKEN_ID"] == "ak-from-shell"


def test_deploy_requires_a_wheel_when_installed_without_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")
    monkeypatch.setattr(deploy, "distribution_source_root", lambda: None)
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(cli_app, ["deploy"])

    assert result.exit_code != 0
    assert "no source checkout" in result.output
    assert "--wheel" in result.output
    assert fake.build_commands() == []


def test_deploy_rejects_a_wheel_version_mismatch(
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


def test_deploy_reports_a_failed_modal_deploy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    wheel = _write_wheel(tmp_path)
    fake = _FakeRun(deploy_code=1)
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    result = runner.invoke(
        cli_app, ["--project", str(root), "deploy", "--wheel", str(wheel)]
    )

    assert result.exit_code == 1
    assert fake.deploy_command()[-2:] == ["--strategy", "rolling"]


def test_deploy_passes_the_requested_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path)
    wheel = _write_wheel(tmp_path)
    fake = _FakeRun()
    _install_fake(monkeypatch, fake, modal_binary="/usr/bin/modal")

    result = runner.invoke(
        cli_app,
        ["--project", str(root), "deploy", "--wheel", str(wheel), "--env", "staging"],
    )

    assert result.exit_code == 0, result.output
    assert fake.deploy_command()[-2:] == ["--env", "staging"]


def test_build_wheel_runs_python_m_build_in_the_source_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _source_root(tmp_path)
    out_dir = tmp_path / "dist"
    wheel = _write_wheel(out_dir)
    seen: list[tuple[list[str], dict]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(deploy.subprocess, "run", run)
    built = deploy.build_wheel(source, out_dir)

    assert built == wheel
    assert seen[0][0] == [
        sys.executable,
        "-m",
        "build",
        "--wheel",
        "--outdir",
        str(out_dir),
    ]
    assert seen[0][1]["cwd"] == source


def test_build_wheel_reports_a_missing_build_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", "No module named build")

    monkeypatch.setattr(deploy.subprocess, "run", run)
    with pytest.raises(Exception, match="pip install build"):
        deploy.build_wheel(_source_root(tmp_path), tmp_path / "dist")


def test_deploy_command_is_registered() -> None:
    result = runner.invoke(cli_app, ["--help"])
    assert result.exit_code == 0, result.output
    assert "deploy" in result.output
