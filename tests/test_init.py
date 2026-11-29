"""``neurogen init`` scaffolding (plan section 7.1).

Pins the generated tree, the manifest contents, the refusal-without-``--force``
contract (nothing is written, not even the files that did not exist), and that
the generated package and example are syntactically valid and importable.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

import neurogen.cli as main
from neurogen.project import find_project

runner = CliRunner()

EXPECTED_FILES = {
    "neurogen.toml",
    "pyproject.toml",
    "config.toml",
    ".gitignore",
    "README.md",
    "demo/__init__.py",
    "demo/config/__init__.py",
    "demo/config/example.py",
    "demo/experiments/__init__.py",
    "demo/experiments/example.py",
    "demo/models/__init__.py",
    "demo/models/tiny.py",
    "demo/datasets/__init__.py",
    "demo/datasets/tiny.py",
    "demo/strategies/__init__.py",
    "demo/tokenisers/__init__.py",
}


def _init(tmp_path: Path, *args: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    return runner.invoke(main.app, ["init", *args])


def test_init_creates_the_full_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _init(tmp_path, "demo", monkeypatch=monkeypatch)
    assert result.exit_code == 0, result.output
    root = tmp_path / "demo"
    written = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }
    assert written == EXPECTED_FILES


def test_init_manifest_declares_the_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    marker = (root / "neurogen.toml").read_text(encoding="utf-8")
    assert 'package = "demo"' in marker
    assert 'experiments = "demo.experiments"' in marker
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "[tool.neurogen]" in pyproject
    assert 'package = "demo"' in pyproject


def test_init_without_name_initialises_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _init(tmp_path, monkeypatch=monkeypatch)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "neurogen.toml").is_file()
    package = tmp_path / tmp_path.name
    assert (package / "experiments" / "example.py").is_file()


def test_generated_project_is_discoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    project = find_project(tmp_path / "demo" / "demo")
    assert project is not None
    assert project.root == (tmp_path / "demo").resolve()
    assert project.package == "demo"


def test_gitignore_covers_the_directories_the_cli_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run inside the generated project leaves no untracked directories."""
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    lines = (tmp_path / "demo" / ".gitignore").read_text(encoding="utf-8").splitlines()
    for entry in ("mlflow.db*", "mlruns/", "artifacts/", "data/", ".temp/", "logs/"):
        assert entry in lines


def test_generated_example_compiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    for path in root.rglob("*.py"):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_generated_package_imports_without_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    # Another module may have imported a same-named package; start clean.
    for name in list(sys.modules):
        if name == "demo" or name.startswith("demo."):
            sys.modules.pop(name, None)
    monkeypatch.syspath_prepend(str(root))
    try:
        package = importlib.import_module("demo")
        assert package.__file__.startswith(str(root))
        # The example imports the local config, model, and dataset packages.
        model = importlib.import_module("demo.models.tiny")
        dataset = importlib.import_module("demo.datasets.tiny")
        config = importlib.import_module("demo.config.example")
        assert model.TinyConfig(vocab_size=8).pad_id == 258
        assert dataset.TinyTextDataset(name="train").name == "train"
        assert config.EPOCHS == 1
    finally:
        for name in list(sys.modules):
            if name == "demo" or name.startswith("demo."):
                sys.modules.pop(name, None)


def test_generated_example_resolves_its_config_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    for name in list(sys.modules):
        if name == "demo" or name.startswith("demo."):
            sys.modules.pop(name, None)
    monkeypatch.syspath_prepend(str(root))
    try:
        from neurogen.config.loader import resolve_experiment

        project = find_project(root)
        assert project is not None
        ref = resolve_experiment("example", project=project)
        assert ref.config_module == "demo.config.example"
        assert ref.config_path == root / "demo" / "config" / "example.py"
    finally:
        for name in list(sys.modules):
            if name == "demo" or name.startswith("demo."):
                sys.modules.pop(name, None)


def test_second_init_without_force_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    marker = root / "neurogen.toml"
    marker.write_text("sentinel", encoding="utf-8")
    # Remove one file so a partial write would be visible if it happened.
    (root / "pyproject.toml").unlink()

    result = _init(tmp_path, "demo", monkeypatch=monkeypatch)
    assert result.exit_code != 0
    assert marker.read_text(encoding="utf-8") == "sentinel"
    assert not (root / "pyproject.toml").exists(), "no partial overwrite"


def test_force_overwrites_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    marker = root / "neurogen.toml"
    marker.write_text("sentinel", encoding="utf-8")

    result = _init(tmp_path, "demo", "--force", monkeypatch=monkeypatch)
    assert result.exit_code == 0, result.output
    assert "sentinel" not in marker.read_text(encoding="utf-8")
    assert 'package = "demo"' in marker.read_text(encoding="utf-8")


def test_init_sanitises_a_non_identifier_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _init(tmp_path, "my-proj", monkeypatch=monkeypatch)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "my-proj" / "my_proj" / "__init__.py").is_file()
    marker = (tmp_path / "my-proj" / "neurogen.toml").read_text(encoding="utf-8")
    assert 'package = "my_proj"' in marker
