"""``neurogen image export`` end to end: discovery, options, tags, summary.

The resolver is faked so the CLI surface is pinned without a wheel build: the
project and settings preamble, every option, the ``[image]`` overrides, the
generated output excludes, tag handling, and the echoed summary. One case runs
the real context writer so a successful export writes the tree it describes.
"""

from __future__ import annotations

import dataclasses
import importlib
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from neurogen import __version__
from neurogen.cli import app as cli_app
from neurogen.image.context import CONTEXT_DIR, MANIFEST_NAME
from neurogen.image.dockerfile import render_dockerfile
from neurogen.image.plan import (
    CudaSpec,
    FrameworkSource,
    ImagePlan,
    MambaSpec,
    ProjectSource,
    RequirementSource,
    TorchSpec,
    validate_image_config,
)
from neurogen.image.source import ProjectSnapshot, snapshot_project

runner = CliRunner()

# ``neurogen.apps`` exports the Typer app as ``image``; import the module to
# reach the resolver the CLI calls.
image = importlib.import_module("neurogen.apps.image")

PROJECT_NAME = "demo"
PROJECT_VERSION = "0.1.0"

PYPROJECT = """\
[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "demo"
version = "0.1.0"
dependencies = ["requests==2.32.3"]

[tool.neurogen]
package = "demo"
experiments = "demo.experiments"
"""

NEUROGEN_TOML = """\
[project]
package = "demo"
experiments = "demo.experiments"
"""

CONFIG_WITHOUT_IMAGE = """\
[env]
tracking_uri = "sqlite:///mlflow.db"
"""

CONFIG_WITH_IMAGE = """\
[image]
base_image = "python:3.12-slim"
python_version = "3.12"
platform = "linux/amd64"
torch_version = "2.6.0+cu124"
torch_index_url = "https://download.pytorch.org/whl/cu124"
apt_packages = ["git"]
exclude = ["docs"]

[image.cuda]
version = "12.4"
home = "/usr/local/cuda-12.4"
architectures = ["8.6", "8.9"]
max_jobs = 4

[image.mamba]
packages = ["causal-conv1d==1.4.0", "mamba-ssm==2.2.4"]
no_build_isolation = false

[image.env]
LOG_LEVEL = "info"
SHARED = "section"

[image.labels]
"org.opencontainers.image.source" = "https://example.invalid/project"
SHARED = "section"
"""

CONFIG_WITHOUT_TORCH_INDEX = """\
[image]
base_image = "python:3.12-slim"
python_version = "3.12"
"""

#: Snapshot excludes the command adds for an output parent inside the project.
GENERATED_EXCLUDES = (
    "dist/images/*/context",
    "dist/images/*/image.manifest.json",
    "dist/images/.*.tmp-*",
    "dist/images/.*.replaced-*",
)


def _write_project(
    root: Path, *, config: str = CONFIG_WITH_IMAGE
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    (root / "neurogen.toml").write_text(NEUROGEN_TOML, encoding="utf-8")
    package = root / "demo"
    package.mkdir(exist_ok=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (root / "config.toml").write_text(config, encoding="utf-8")
    return root


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A minimal project with an ``[image]`` section, as the CLI cwd."""
    root = _write_project(tmp_path / "demo")
    monkeypatch.chdir(root)
    return root


def _plan(
    *, torch: TorchSpec | None = None, platform: str = "linux/amd64"
) -> ImagePlan:
    return ImagePlan(
        framework=FrameworkSource(
            kind="pypi",
            version=__version__,
            requirement=f"neurogen=={__version__}",
        ),
        project=ProjectSource(
            name=PROJECT_NAME,
            version=PROJECT_VERSION,
            root=Path("/project"),
            snapshot=ProjectSnapshot(
                root=Path("/snapshot"),
                digest="a" * 64,
                files=7,
                bytes=99,
                excluded=("build",),
            ),
            mode="source",
        ),
        python_version="3.12",
        base_image="python:3.12-slim",
        platform=platform,
        torch=torch,
        requirements=RequirementSource(
            kind="generated", entries=("requests==2.32.3",)
        ),
        env={"NEUROGEN_IMAGE_FORMAT": "1"},
        labels={"org.opencontainers.image.title": PROJECT_NAME},
    )


def _install_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    plan: ImagePlan | None = None,
    resolve_calls: list[dict[str, object]] | None = None,
) -> dict[str, dict[str, object]]:
    """Fake the resolver and the context writer, recording their arguments."""
    resolved = plan or _plan()
    calls: dict[str, dict[str, object]] = {}

    def fake_resolve(config: object, **kwargs: object) -> ImagePlan:
        calls["resolve"] = {"config": config, **kwargs}
        if resolve_calls is not None:
            resolve_calls.append(calls["resolve"])
        return resolved

    def fake_write(plan_arg: ImagePlan, **kwargs: object) -> Path:
        calls["write"] = {"plan": plan_arg, **kwargs}
        return kwargs["output"]  # type: ignore[return-value]

    monkeypatch.setattr(image, "resolve_image_plan", fake_resolve)
    monkeypatch.setattr(image, "write_image_context", fake_write)
    return calls


def _invoke(*args: str) -> Result:
    return runner.invoke(cli_app, ["image", "export", *args])


def _generated_excludes(calls: dict[str, dict[str, object]]) -> tuple[str, ...]:
    """Return the snapshot excludes the command added beyond a ``docs`` row."""
    exclude = calls["resolve"]["config"].exclude  # type: ignore[union-attr]
    return tuple(pattern for pattern in exclude if pattern != "docs")


# --- registration ----------------------------------------------------------


class TestRegistration:
    def test_image_command_is_registered(self) -> None:
        result = runner.invoke(cli_app, ["--help"])

        assert result.exit_code == 0, result.output
        assert "image" in result.output

    def test_bare_image_prints_help(self) -> None:
        result = runner.invoke(cli_app, ["image"])

        assert "Usage" in result.output
        assert "export" in result.output

    def test_image_sub_app_is_the_package_export(self) -> None:
        from neurogen.apps import image as exported

        assert exported is image.app


# --- project and settings preamble ----------------------------------------


class TestProjectAndSettings:
    def test_build_outside_a_project_fails_before_resolving(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        resolve_calls: list[dict[str, object]] = []
        calls = _install_fakes(monkeypatch, resolve_calls=resolve_calls)

        result = _invoke("--output", str(tmp_path / "out"))

        assert result.exit_code != 0
        assert "requires a project" in result.output
        assert not resolve_calls
        assert "resolve" not in calls
        assert "write" not in calls

    def test_build_fails_without_an_image_section(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = _write_project(tmp_path / "demo", config=CONFIG_WITHOUT_IMAGE)
        monkeypatch.chdir(root)
        resolve_calls: list[dict[str, object]] = []
        _install_fakes(monkeypatch, resolve_calls=resolve_calls)

        result = _invoke("--output", str(tmp_path / "out"))

        assert result.exit_code != 0
        assert "[image]" in result.output
        assert "resolve_image_plan" not in result.output
        assert not resolve_calls

    def test_build_succeeds_with_an_image_section(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)
        output = tmp_path / "out"

        result = _invoke("--output", str(output))

        assert result.exit_code == 0, result.output
        assert calls["resolve"]["config"].base_image == "python:3.12-slim"
        assert calls["write"]["output"] == output / f"{__version__}-py3.12"

    def test_invalid_python_override_is_rejected_before_writing(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        writes: list[dict[str, object]] = []

        def fake_write(*args: object, **kwargs: object) -> Path:
            writes.append(kwargs)
            return kwargs["output"]  # type: ignore[return-value]

        monkeypatch.setattr(image, "write_image_context", fake_write)

        result = _invoke(
            "--output", str(tmp_path / "out"), "--python", "py3.12"
        )

        assert result.exit_code != 0
        assert "[image].python_version must look like '3.12'" in result.output
        assert not writes

    def test_torch_override_needs_the_section_index_url(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = _write_project(
            tmp_path / "demo", config=CONFIG_WITHOUT_TORCH_INDEX
        )
        monkeypatch.chdir(root)
        writes: list[dict[str, object]] = []

        def fake_write(*args: object, **kwargs: object) -> Path:
            writes.append(kwargs)
            return kwargs["output"]  # type: ignore[return-value]

        monkeypatch.setattr(image, "write_image_context", fake_write)

        result = _invoke(
            "--output", str(tmp_path / "out"), "--torch", "2.6.0+cu124"
        )

        assert result.exit_code != 0
        assert "[image].torch_index_url" in result.output
        assert not writes

    def test_secret_name_lists_reach_the_context_writer(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        result = _invoke("--output", str(tmp_path / "out"))

        assert result.exit_code == 0, result.output
        assert calls["write"]["env_names"] == ("NEUROGEN_IMAGE_FORMAT",)
        assert calls["write"]["label_names"] == (
            "org.opencontainers.image.title",
        )

    def test_project_wheel_option_is_gone(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_fakes(monkeypatch)

        result = _invoke(
            "--output", str(tmp_path / "out"), "--project-wheel", "demo.whl"
        )

        assert result.exit_code != 0
        assert "No such option" in result.output

    def test_output_defaults_to_dist_images(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        result = _invoke()

        assert result.exit_code == 0, result.output
        assert calls["write"]["output"] == (
            Path("dist/images") / f"{__version__}-py3.12"
        )

    def test_output_equal_to_the_project_root_is_rejected(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)
        outside = tmp_path / "outside"
        outside.mkdir()
        monkeypatch.chdir(outside)

        result = runner.invoke(
            cli_app,
            [
                "--project",
                str(project),
                "image",
                "export",
                "--output",
                str(project),
            ],
        )

        assert result.exit_code != 0
        assert "--output must not be the project root" in result.output
        assert "resolve" not in calls
        assert "write" not in calls


# --- generated output excludes ---------------------------------------------


class TestGeneratedOutputExcludes:
    def test_output_parent_outside_the_project_adds_no_generated_excludes(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        result = _invoke("--output", str(tmp_path / "out"))

        assert result.exit_code == 0, result.output
        assert calls["resolve"]["config"].exclude == ("docs",)
        assert _generated_excludes(calls) == ()

    def test_in_project_output_adds_only_scoped_generated_excludes(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        result = _invoke("--output", "dist/images")

        assert result.exit_code == 0, result.output
        assert calls["resolve"]["config"].exclude == (
            "docs",
            *GENERATED_EXCLUDES,
        )

    def test_generated_excludes_do_not_duplicate_existing_patterns(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        result = _invoke(
            "--output",
            "dist/images",
            "--exclude",
            "dist/images/*/context",
            "--exclude",
            "docs",
        )

        assert result.exit_code == 0, result.output
        assert calls["resolve"]["config"].exclude == (
            "dist/images/*/context",
            "docs",
            "dist/images/*/image.manifest.json",
            "dist/images/.*.tmp-*",
            "dist/images/.*.replaced-*",
        )

    def test_generated_output_excludes_are_scoped_to_the_output_parent(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        assert _invoke("--output", str(project.parent / "out")).exit_code == 0
        assert _generated_excludes(calls) == ()

        assert _invoke("--output", "out/images").exit_code == 0
        assert _generated_excludes(calls) == (
            "out/images/*/context",
            "out/images/*/image.manifest.json",
            "out/images/.*.tmp-*",
            "out/images/.*.replaced-*",
        )

    def test_generated_output_excludes_escape_glob_characters(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)
        output_parent = project / "out[1]" / "images"
        generated = output_parent / "custom"
        (generated / "context").mkdir(parents=True)
        (generated / "context" / "Dockerfile").write_text(
            "FROM scratch\n", encoding="utf-8"
        )
        (generated / "image.manifest.json").write_text("{}\n", encoding="utf-8")

        result = _invoke("--output", "out[1]/images")
        assert result.exit_code == 0, result.output

        patterns = _generated_excludes(calls)
        snapshot = snapshot_project(
            project, tmp_path / "snapshot", excludes=patterns
        )
        kept = {
            path.relative_to(snapshot.root).as_posix()
            for path in snapshot.root.rglob("*")
            if path.is_file()
        }

        assert "out[[]1]/images/*/context" in patterns
        assert "out[1]/images/custom/context/Dockerfile" not in kept
        assert "out[1]/images/custom/image.manifest.json" not in kept

    def test_scoped_generated_excludes_keep_same_named_project_entries(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (project / "context").mkdir()
        (project / "context" / "notes.txt").write_text(
            "keep", encoding="utf-8"
        )
        (project / "image.manifest.json").write_text("{}", encoding="utf-8")
        other_staging = project / "other" / ".fake.tmp-deadbeef"
        other_staging.mkdir(parents=True)
        (other_staging / "keep.txt").write_text("keep", encoding="utf-8")

        output_parent = project / "out/images"
        generated = output_parent / "custom"
        (generated / "context").mkdir(parents=True)
        (generated / "context" / "Dockerfile").write_text(
            "FROM scratch\n", encoding="utf-8"
        )
        (generated / "image.manifest.json").write_text("{}", encoding="utf-8")
        staging = output_parent / ".custom.tmp-deadbeef"
        staging.mkdir()
        (staging / "partial.txt").write_text("partial", encoding="utf-8")
        replacement = output_parent / ".custom.replaced-deadbeef"
        replacement.mkdir()
        (replacement / "old.txt").write_text("old", encoding="utf-8")

        calls = _install_fakes(monkeypatch)
        result = _invoke("--output", "out/images")
        assert result.exit_code == 0, result.output

        snapshot = snapshot_project(
            project, tmp_path / "snapshot", excludes=_generated_excludes(calls)
        )
        kept = {
            path.relative_to(snapshot.root).as_posix()
            for path in snapshot.root.rglob("*")
            if path.is_file()
        }

        assert "context/notes.txt" in kept
        assert "image.manifest.json" in kept
        assert "other/.fake.tmp-deadbeef/keep.txt" in kept
        assert "out/images/custom/context/Dockerfile" not in kept
        assert "out/images/custom/image.manifest.json" not in kept
        assert not any("out/images/.custom.tmp-" in path for path in kept)
        assert not any("out/images/.custom.replaced-" in path for path in kept)


# --- option plumbing -------------------------------------------------------


class TestOptionPlumbing:
    def test_every_flag_reaches_the_resolved_config(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        result = _invoke(
            "--output",
            str(tmp_path / "out"),
            "--python",
            "3.13",
            "--base-image",
            "python:3.13-slim",
            "--torch",
            "2.7.0+cu128",
            "--torch-index-url",
            "https://download.pytorch.org/whl/cu128",
            "--platform",
            "linux/arm64",
            "--cuda-version",
            "12.6",
            "--cuda-home",
            "/opt/cuda",
            "--cuda-arch",
            "8.0",
            "--cuda-arch",
            "9.0+PTX",
            "--cuda-max-jobs",
            "2",
            "--mamba-package",
            "causal-conv1d==1.4.0",
            "--mamba-package",
            "mamba-ssm==2.2.4",
            "--mamba-build-isolation",
            "--apt-package",
            "build-essential",
            "--exclude",
            "generated",
            "--exclude",
            "caches",
            "--env",
            "LOG_LEVEL=debug",
            "--env",
            "SHARED=cli",
            "--label",
            "SHARED=cli-label",
        )

        assert result.exit_code == 0, result.output
        config = calls["resolve"]["config"]
        assert config.python_version == "3.13"
        assert config.base_image == "python:3.13-slim"
        assert config.torch_version == "2.7.0+cu128"
        assert (
            config.torch_index_url == "https://download.pytorch.org/whl/cu128"
        )
        assert config.platform == "linux/arm64"
        assert config.cuda == CudaSpec(
            version="12.6",
            home="/opt/cuda",
            # --cuda-arch replaces the section list instead of extending it.
            architectures=("8.0", "9.0+PTX"),
            max_jobs=2,
        )
        assert config.mamba == MambaSpec(
            # --mamba-package replaces the section list instead of extending
            # it.
            packages=("causal-conv1d==1.4.0", "mamba-ssm==2.2.4"),
            no_build_isolation=False,
        )
        # --apt-package replaces the section list instead of extending it.
        assert config.apt_packages == ("build-essential",)
        # --exclude replaces the section list; an outside output adds nothing.
        assert config.exclude == ("generated", "caches")
        # --env/--label merge with the section, the CLI winning on a shared key.
        assert config.env == {"LOG_LEVEL": "debug", "SHARED": "cli"}
        assert config.labels == {
            "org.opencontainers.image.source": "https://example.invalid/project",
            "SHARED": "cli-label",
        }

    def test_section_values_survive_without_overrides(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        result = _invoke("--output", "dist/images")

        assert result.exit_code == 0, result.output
        config = calls["resolve"]["config"]
        assert config.python_version == "3.12"
        assert config.torch_version == "2.6.0+cu124"
        assert config.apt_packages == ("git",)
        assert config.exclude == ("docs", *GENERATED_EXCLUDES)
        assert config.cuda == CudaSpec(
            version="12.4",
            home="/usr/local/cuda-12.4",
            architectures=("8.6", "8.9"),
            max_jobs=4,
        )
        assert config.mamba == MambaSpec(
            packages=("causal-conv1d==1.4.0", "mamba-ssm==2.2.4"),
            no_build_isolation=False,
        )
        assert config.env == {"LOG_LEVEL": "info", "SHARED": "section"}

    def test_cuda_flag_creates_a_cuda_spec_without_a_nested_section(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = _write_project(
            tmp_path / "demo", config=CONFIG_WITHOUT_TORCH_INDEX
        )
        monkeypatch.chdir(root)
        calls = _install_fakes(monkeypatch)

        result = _invoke(
            "--output",
            str(tmp_path / "out"),
            "--cuda-version",
            "12.6",
        )

        assert result.exit_code == 0, result.output
        assert calls["resolve"]["config"].cuda == CudaSpec(version="12.6")

    def test_mamba_package_flag_creates_a_mamba_spec_without_a_nested_section(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = _write_project(
            tmp_path / "demo", config=CONFIG_WITHOUT_TORCH_INDEX
        )
        monkeypatch.chdir(root)
        calls = _install_fakes(monkeypatch)

        result = _invoke(
            "--output",
            str(tmp_path / "out"),
            "--mamba-package",
            "mamba-ssm==2.2.4",
        )

        assert result.exit_code == 0, result.output
        assert calls["resolve"]["config"].mamba == MambaSpec(
            packages=("mamba-ssm==2.2.4",),
        )

    def test_mamba_build_isolation_flag_requires_packages(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = _write_project(
            tmp_path / "demo", config=CONFIG_WITHOUT_TORCH_INDEX
        )
        monkeypatch.chdir(root)
        resolved: list[object] = []

        def validating_resolve(config: object, **kwargs: object) -> ImagePlan:
            validate_image_config(config)  # type: ignore[arg-type]
            resolved.append(config)
            return _plan()

        monkeypatch.setattr(image, "resolve_image_plan", validating_resolve)

        result = _invoke(
            "--output",
            str(tmp_path / "out"),
            "--mamba-build-isolation",
        )

        assert result.exit_code != 0
        assert "[image.mamba].packages" in result.output
        assert not resolved

    def test_partial_cuda_override_preserves_other_section_fields(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        result = _invoke(
            "--output",
            str(tmp_path / "out"),
            "--cuda-version",
            "12.6",
        )

        assert result.exit_code == 0, result.output
        assert calls["resolve"]["config"].cuda == CudaSpec(
            version="12.6",
            home="/usr/local/cuda-12.4",
            architectures=("8.6", "8.9"),
            max_jobs=4,
        )

    def test_mamba_no_build_isolation_flag_overrides_the_section(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        result = _invoke(
            "--output",
            str(tmp_path / "out"),
            "--mamba-no-build-isolation",
        )

        assert result.exit_code == 0, result.output
        assert calls["resolve"]["config"].mamba == MambaSpec(
            packages=("causal-conv1d==1.4.0", "mamba-ssm==2.2.4"),
            no_build_isolation=True,
        )

    def test_mamba_build_isolation_flag_sets_isolation_off(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = _write_project(
            tmp_path / "demo",
            config=CONFIG_WITH_IMAGE.replace(
                "no_build_isolation = false",
                "no_build_isolation = true",
            ),
        )
        monkeypatch.chdir(root)
        calls = _install_fakes(monkeypatch)

        result = _invoke(
            "--output",
            str(tmp_path / "out"),
            "--mamba-build-isolation",
        )

        assert result.exit_code == 0, result.output
        assert calls["resolve"]["config"].mamba == MambaSpec(
            packages=("causal-conv1d==1.4.0", "mamba-ssm==2.2.4"),
            no_build_isolation=False,
        )

    def test_explicit_wheels_and_requirements_are_forwarded(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)
        framework_wheel = (
            tmp_path / "wheels" / "neurogen-0.13.0-py3-none-any.whl"
        )
        requirements = tmp_path / "requirements.txt"

        result = _invoke(
            "--output",
            str(tmp_path / "out"),
            "--framework-wheel",
            str(framework_wheel),
            "--requirements",
            str(requirements),
        )

        assert result.exit_code == 0, result.output
        assert calls["resolve"]["framework_wheel"] == framework_wheel
        assert "project_wheel" not in calls["resolve"]
        assert calls["resolve"]["requirements"] == requirements
        assert calls["resolve"]["framework"] == "auto"

    def test_force_is_forwarded_to_the_context_writer(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        assert _invoke("--output", str(tmp_path / "out")).exit_code == 0
        assert calls["write"]["force"] is False

        result = _invoke("--output", str(tmp_path / "out"), "--force")

        assert result.exit_code == 0, result.output
        assert calls["write"]["force"] is True

    @pytest.mark.parametrize(
        ("option", "value", "message"),
        [
            pytest.param(
                "--env",
                "NOVALUE",
                "--env expects KEY=VALUE, got 'NOVALUE'",
                id="env-without-equals",
            ),
            pytest.param(
                "--label",
                "NOVALUE",
                "--label expects KEY=VALUE, got 'NOVALUE'",
                id="label-without-equals",
            ),
            pytest.param(
                "--env", "=value", "non-empty KEY", id="env-empty-key"
            ),
        ],
    )
    def test_a_malformed_pair_is_a_usage_error(
        self,
        project: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        option: str,
        value: str,
        message: str,
    ) -> None:
        _install_fakes(monkeypatch)

        result = _invoke("--output", str(tmp_path / "out"), option, value)

        assert result.exit_code != 0
        assert message in result.output


# --- tags ------------------------------------------------------------------


class TestTags:
    def test_default_tag_uses_the_generated_reference(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        result = _invoke("--output", str(tmp_path / "out"))

        assert result.exit_code == 0, result.output
        assert calls["write"]["reference"] == (
            f"{PROJECT_NAME}-image:{__version__}-py3.12"
        )

    def test_prefix_tag_keeps_the_generated_tag(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        result = _invoke(
            "--output",
            str(tmp_path / "out"),
            "--tag",
            "registry.example.com/team/demo",
        )

        assert result.exit_code == 0, result.output
        assert calls["write"]["reference"] == (
            f"registry.example.com/team/demo/{PROJECT_NAME}-image:"
            f"{__version__}-py3.12"
        )
        assert calls["write"]["output"] == (
            tmp_path / "out" / f"{__version__}-py3.12"
        )

    def test_exact_tag_is_used_verbatim(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        result = _invoke(
            "--output",
            str(tmp_path / "out"),
            "--tag",
            "registry.example.com/team/demo:custom",
        )

        assert result.exit_code == 0, result.output
        assert (
            calls["write"]["reference"]
            == "registry.example.com/team/demo:custom"
        )
        assert calls["write"]["output"] == tmp_path / "out" / "custom"

    def test_an_unsafe_exact_tag_cannot_escape_the_output_parent(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_fakes(monkeypatch)

        result = _invoke(
            "--output",
            str(tmp_path / "out"),
            "--tag",
            "registry.example.com/team/demo:..",
        )

        assert result.exit_code != 0
        assert "cannot be used as an output directory" in result.output

    def test_registry_host_with_a_port_is_an_exact_reference(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(monkeypatch)

        result = _invoke(
            "--output",
            str(tmp_path / "out"),
            "--tag",
            "registry.example.com:5000",
        )

        assert result.exit_code == 0, result.output
        assert calls["write"]["reference"] == "registry.example.com:5000"
        assert calls["write"]["output"] == tmp_path / "out" / "5000"

    def test_torch_tag_carries_the_accelerator(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _install_fakes(
            monkeypatch,
            plan=_plan(
                torch=TorchSpec(
                    "2.6.0+cu124", "https://download.pytorch.org/whl/cu124"
                )
            ),
        )

        result = _invoke("--output", str(tmp_path / "out"))

        assert result.exit_code == 0, result.output
        assert calls["write"]["reference"] == (
            f"{PROJECT_NAME}-image:{__version__}-py3.12-torch2.6.0-cu124"
        )


# --- summary ---------------------------------------------------------------


class TestSummary:
    def test_success_echoes_the_reference_and_build_line(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_fakes(monkeypatch)
        output = tmp_path / "out"

        result = _invoke("--output", str(output))

        assert result.exit_code == 0, result.output
        tag = f"{__version__}-py3.12"
        reference = f"{PROJECT_NAME}-image:{tag}"
        image_output = output / tag
        assert f"image: {reference}" in result.output
        assert (
            f"docker build -t {reference} {image_output / CONTEXT_DIR}"
            in result.output
        )
        assert "secret check: ok" in result.output
        assert "framework: source=pypi" in result.output
        assert (
            f"project: name={PROJECT_NAME} version={PROJECT_VERSION} "
            "mode=source wheel=- source=files=7 bytes=99"
        ) in result.output
        assert "requirements: source=generated entries=1" in result.output
        assert (
            "cuda: version=- home=- arch=- max_jobs=-" in result.output
        )
        assert (
            "mamba: packages=0 no_build_isolation=-" in result.output
        )
        assert f"output: {image_output}" in result.output
        assert (
            f"manifest: {image_output / MANIFEST_NAME}" in result.output
        )

    def test_summary_reports_no_requirements_as_none(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_fakes(
            monkeypatch, plan=dataclasses.replace(_plan(), requirements=None)
        )

        result = _invoke("--output", str(tmp_path / "out"))

        assert result.exit_code == 0, result.output
        assert "requirements: none" in result.output

    def test_summary_reports_cuda_and_mamba_inputs(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plan = dataclasses.replace(
            _plan(),
            cuda=CudaSpec(
                version="12.4",
                home="/opt/cuda",
                architectures=("8.6", "9.0+PTX"),
                max_jobs=3,
            ),
            mamba=MambaSpec(
                packages=("causal-conv1d==1.4.0", "mamba-ssm==2.2.4"),
                no_build_isolation=True,
            ),
        )
        _install_fakes(monkeypatch, plan=plan)

        result = _invoke("--output", str(tmp_path / "out"))

        assert result.exit_code == 0, result.output
        assert (
            "cuda: version=12.4 home=/opt/cuda "
            "arch=8.6,9.0+PTX max_jobs=3" in result.output
        )
        assert (
            "mamba: packages=2 no_build_isolation=true" in result.output
        )

    def test_help_documents_the_tag_forms(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("COLUMNS", "200")
        result = runner.invoke(cli_app, ["image", "export", "--help"])

        assert result.exit_code == 0, result.output
        for option in (
            "--output",
            "--framework",
            "--framework-wheel",
            "--requirements",
            "--python",
            "--base-image",
            "--torch",
            "--torch-index-url",
            "--platform",
            "--cuda-version",
            "--cuda-home",
            "--cuda-arch",
            "--cuda-max-jobs",
            "--mamba-package",
            "--mamba-no-build-isolation",
            "--mamba-build-isolation",
            "--apt-package",
            "--exclude",
            "--env",
            "--label",
            "--tag",
            "--force",
        ):
            assert option in result.output
        help_text = " ".join(result.output.replace("│", " ").split())
        assert "exact reference" in help_text


# --- end to end ------------------------------------------------------------


class TestExportWritesContext:
    def test_a_successful_export_writes_the_context_and_manifest(
        self, project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        snapshot = snapshot_project(project, tmp_path / "snapshot")
        plan = dataclasses.replace(
            _plan(),
            project=ProjectSource(
                name=PROJECT_NAME,
                version=PROJECT_VERSION,
                root=project,
                snapshot=snapshot,
                mode="source",
                package=PROJECT_NAME,
                experiments="demo.experiments",
            ),
        )
        writes: list[dict[str, object]] = []
        real_write = image.write_image_context

        def record_then_write(plan_arg: ImagePlan, **kwargs: object) -> Path:
            writes.append(kwargs)
            return real_write(plan_arg, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(image, "resolve_image_plan", lambda *a, **k: plan)
        monkeypatch.setattr(image, "write_image_context", record_then_write)
        output = tmp_path / "out"

        result = _invoke("--output", str(output))

        assert result.exit_code == 0, result.output
        image_output = output / f"{__version__}-py3.12"
        assert writes[0]["output"] == image_output
        context = image_output / CONTEXT_DIR
        assert (context / "Dockerfile").read_text(
            encoding="utf-8"
        ) == render_dockerfile(plan)
        assert (context / "source" / "neurogen.toml").is_file()
        assert (context / "source" / "demo" / "__init__.py").is_file()
        assert (image_output / MANIFEST_NAME).is_file()
        assert (
            f"docker build -t {PROJECT_NAME}-image:{__version__}-py3.12 "
            f"{context}" in result.output
        )
