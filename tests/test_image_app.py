"""``neurogen image export`` CLI tests (0.13.0).

The resolver and context writer are faked so these tests pin the CLI surface:
project discovery, the ``[image]`` settings preamble, every option, the
``--env``/``--label`` merging precedence, tag handling, and the summary the
command echoes. The real plan, resolver, and context behaviour is covered by
``tests/test_image_plan.py``, ``tests/test_image_resolve.py``, and
``tests/test_image_context.py``.
"""

from __future__ import annotations

import dataclasses
import importlib
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from neurogen import __version__
from neurogen.cli import app as cli_app
from neurogen.image.context import CONTEXT_DIR
from neurogen.image.plan import (
    FrameworkSource,
    ImagePlan,
    ProjectSource,
    RequirementSource,
    TorchSpec,
)
from neurogen.image.source import ProjectSnapshot, snapshot_project

runner = CliRunner()

# ``neurogen.apps`` exports the Typer app as ``image``; import the module to
# reach the resolver and context writer the CLI calls.
image = importlib.import_module("neurogen.apps.image")

PROJECT_NAME = "demo"
PROJECT_VERSION = "0.1.0"

MISSING_PROJECT = (
    "neurogen image export requires a project. Run it inside a project (one "
    "with neurogen.toml or a [tool.neurogen] pyproject table), or pass the "
    "root --project option."
)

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


def _write_project(root: Path, *, config: str = CONFIG_WITH_IMAGE) -> Path:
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


# --- registration ----------------------------------------------------------


def test_image_command_is_registered() -> None:
    result = runner.invoke(cli_app, ["--help"])
    assert result.exit_code == 0, result.output
    assert "image" in result.output


def test_bare_image_prints_help() -> None:
    result = runner.invoke(cli_app, ["image"])
    assert "Usage" in result.output
    assert "export" in result.output


# --- project and settings preamble ----------------------------------------


def test_build_outside_a_project_fails_before_resolving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fakes(monkeypatch)
    output = tmp_path / "out"

    result = _invoke("--output", str(output))

    assert result.exit_code == 0, result.output
    assert calls["resolve"]["config"].base_image == "python:3.12-slim"
    assert calls["write"]["output"] == output / f"{__version__}-py3.12"


def test_output_parent_outside_the_project_adds_no_generated_excludes(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fakes(monkeypatch)

    result = _invoke("--output", str(tmp_path / "out"))

    assert result.exit_code == 0, result.output
    assert calls["resolve"]["config"].exclude == ("docs",)


def test_in_project_output_adds_only_scoped_generated_excludes(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fakes(monkeypatch)

    result = _invoke("--output", "dist/images")

    assert result.exit_code == 0, result.output
    assert calls["resolve"]["config"].exclude == (
        "docs",
        "dist/images/*/context",
        "dist/images/*/image.manifest.json",
        "dist/images/.*.tmp-*",
        "dist/images/.*.replaced-*",
    )


def test_generated_excludes_do_not_duplicate_existing_patterns(
    project: Path, monkeypatch: pytest.MonkeyPatch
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
    project: Path,
) -> None:
    assert (
        image._generated_output_excludes(project, project.parent / "out") == ()
    )
    assert image._generated_output_excludes(project, project) == ()
    assert image._generated_output_excludes(
        project, project / "out/images"
    ) == (
        "out/images/*/context",
        "out/images/*/image.manifest.json",
        "out/images/.*.tmp-*",
        "out/images/.*.replaced-*",
    )


def test_output_equal_to_the_project_root_is_rejected(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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


def test_generated_output_excludes_escape_glob_characters(
    project: Path, tmp_path: Path
) -> None:
    output_parent = project / "out[1]" / "images"
    generated = output_parent / "custom"
    (generated / "context").mkdir(parents=True)
    (generated / "context" / "Dockerfile").write_text(
        "FROM scratch\n", encoding="utf-8"
    )
    (generated / "image.manifest.json").write_text(
        "{}\n", encoding="utf-8"
    )

    patterns = image._generated_output_excludes(project, output_parent)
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
    project: Path, tmp_path: Path
) -> None:
    (project / "context").mkdir()
    (project / "context" / "notes.txt").write_text("keep", encoding="utf-8")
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
    (generated / "image.manifest.json").write_text(
        "{}", encoding="utf-8"
    )
    staging = output_parent / ".custom.tmp-deadbeef"
    staging.mkdir()
    (staging / "partial.txt").write_text("partial", encoding="utf-8")
    replacement = output_parent / ".custom.replaced-deadbeef"
    replacement.mkdir()
    (replacement / "old.txt").write_text("old", encoding="utf-8")

    patterns = image._generated_output_excludes(project, output_parent)
    snapshot = snapshot_project(
        project, tmp_path / "snapshot", excludes=patterns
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


def test_project_wheel_option_is_gone(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fakes(monkeypatch)

    result = _invoke(
        "--output", str(tmp_path / "out"), "--project-wheel", "demo.whl"
    )

    assert result.exit_code != 0
    assert "No such option" in result.output


def test_output_defaults_to_dist_images(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fakes(monkeypatch)

    result = _invoke()

    assert result.exit_code == 0, result.output
    assert calls["write"]["output"] == (
        Path("dist/images") / f"{__version__}-py3.12"
    )


def test_invalid_python_override_is_rejected_before_writing(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writes: list[dict[str, object]] = []

    def fake_write(*args: object, **kwargs: object) -> Path:
        writes.append(kwargs)
        return kwargs["output"]  # type: ignore[return-value]

    monkeypatch.setattr(image, "write_image_context", fake_write)

    result = _invoke("--output", str(tmp_path / "out"), "--python", "py3.12")

    assert result.exit_code != 0
    assert "[image].python_version must look like '3.12'" in result.output
    assert not writes


def test_torch_override_needs_the_section_index_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _write_project(tmp_path / "demo", config=CONFIG_WITHOUT_TORCH_INDEX)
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
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fakes(monkeypatch)

    result = _invoke("--output", str(tmp_path / "out"))

    assert result.exit_code == 0, result.output
    assert calls["write"]["env_names"] == ("NEUROGEN_IMAGE_FORMAT",)
    assert calls["write"]["label_names"] == (
        "org.opencontainers.image.title",
    )


# --- option plumbing -------------------------------------------------------


def test_every_flag_reaches_the_resolved_config(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    assert config.torch_index_url == "https://download.pytorch.org/whl/cu128"
    assert config.platform == "linux/arm64"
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
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fakes(monkeypatch)

    result = _invoke("--output", "dist/images")

    assert result.exit_code == 0, result.output
    config = calls["resolve"]["config"]
    assert config.python_version == "3.12"
    assert config.torch_version == "2.6.0+cu124"
    assert config.apt_packages == ("git",)
    assert config.exclude == (
        "docs",
        "dist/images/*/context",
        "dist/images/*/image.manifest.json",
        "dist/images/.*.tmp-*",
        "dist/images/.*.replaced-*",
    )
    assert config.env == {"LOG_LEVEL": "info", "SHARED": "section"}


def test_explicit_wheels_and_requirements_are_forwarded(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fakes(monkeypatch)
    framework_wheel = tmp_path / "wheels" / "neurogen-0.13.0-py3-none-any.whl"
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
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fakes(monkeypatch)

    assert _invoke("--output", str(tmp_path / "out")).exit_code == 0
    assert calls["write"]["force"] is False

    result = _invoke("--output", str(tmp_path / "out"), "--force")

    assert result.exit_code == 0, result.output
    assert calls["write"]["force"] is True


def test_env_without_an_equals_sign_is_a_usage_error(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fakes(monkeypatch)

    result = _invoke("--output", str(tmp_path / "out"), "--env", "NOVALUE")

    assert result.exit_code != 0
    assert "--env expects KEY=VALUE, got 'NOVALUE'" in result.output


def test_label_without_an_equals_sign_is_a_usage_error(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fakes(monkeypatch)

    result = _invoke("--output", str(tmp_path / "out"), "--label", "NOVALUE")

    assert result.exit_code != 0
    assert "--label expects KEY=VALUE, got 'NOVALUE'" in result.output


def test_env_with_an_empty_key_is_a_usage_error(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fakes(monkeypatch)

    result = _invoke("--output", str(tmp_path / "out"), "--env", "=value")

    assert result.exit_code != 0
    assert "non-empty KEY" in result.output


# --- tags ------------------------------------------------------------------


def test_default_tag_uses_the_generated_reference(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fakes(monkeypatch)

    result = _invoke("--output", str(tmp_path / "out"))

    assert result.exit_code == 0, result.output
    reference = f"{PROJECT_NAME}-image:{__version__}-py3.12"
    assert calls["write"]["reference"] == reference


def test_prefix_tag_keeps_the_generated_tag(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fakes(monkeypatch)

    result = _invoke(
        "--output",
        str(tmp_path / "out"),
        "--tag",
        "registry.example.com/team/demo:custom",
    )

    assert result.exit_code == 0, result.output
    assert calls["write"]["reference"] == "registry.example.com/team/demo:custom"
    assert calls["write"]["output"] == tmp_path / "out" / "custom"


def test_an_unsafe_exact_tag_cannot_escape_the_output_parent(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _install_fakes(monkeypatch)

    result = _invoke(
        "--output", str(tmp_path / "out"), "--tag", "registry.example.com:5000"
    )

    assert result.exit_code == 0, result.output
    assert calls["write"]["reference"] == "registry.example.com:5000"
    assert calls["write"]["output"] == tmp_path / "out" / "5000"


def test_torch_tag_carries_the_accelerator(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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


def test_success_echoes_the_reference_and_build_line(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
        f"project: name={PROJECT_NAME} version={PROJECT_VERSION} mode=source "
        "wheel=- source=files=7 bytes=99"
    ) in result.output
    assert "requirements: source=generated entries=1" in result.output
    assert f"output: {image_output}" in result.output
    assert f"manifest: {image_output}/image.manifest.json" in result.output


def test_summary_reports_no_requirements_as_none(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fakes(
        monkeypatch, plan=dataclasses.replace(_plan(), requirements=None)
    )

    result = _invoke("--output", str(tmp_path / "out"))

    assert result.exit_code == 0, result.output
    assert "requirements: none" in result.output


def test_help_documents_the_tag_forms() -> None:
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


def test_image_sub_app_is_the_package_export() -> None:
    from neurogen.apps import image as exported

    assert exported is image.app