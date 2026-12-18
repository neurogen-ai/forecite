"""Preprocess ``--list-ops``: eager listing and Rich table rendering."""

from __future__ import annotations

import subprocess
import sys
from io import StringIO
from pathlib import Path

import pytest
import typer
from rich.console import Console
from typer.testing import CliRunner

from neurogen.apps.preprocess import main as preprocess_main
from neurogen.apps.preprocess_listing import render_op_listing
from neurogen.data.preprocess.discovery import build_op_registry
from neurogen.project import Project

runner = CliRunner()


def _cli_app(project: object | None = None) -> typer.Typer:
    """Root app shaped like the real CLI: a group with project in ctx.obj."""
    root = typer.Typer(pretty_exceptions_enable=False)

    @root.callback()
    def _root(ctx: typer.Context) -> None:
        ctx.obj = {"project": project}

    root.command(name="preprocess")(preprocess_main)

    @root.command(name="_other")
    def _other() -> None:
        raise NotImplementedError

    return root


def _render(project: object | None = None) -> str:
    """Render the listing into a StringIO-backed, non-TTY Console."""
    stream = StringIO()
    console = Console(
        file=stream,
        width=240,
        force_terminal=False,
        color_system=None,
    )
    render_op_listing(build_op_registry(project), console=console)
    return " ".join(stream.getvalue().split())


_PROJECT_OP_SOURCE = '''
from pydantic import BaseModel, ConfigDict

from neurogen.data.preprocess.ops import preprocess_op


class ShoutConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: tuple[str, ...]
    mark: str = "!"


@preprocess_op("demo-shout")
class ShoutOp:
    """Shout `text` with a marker."""

    stage = "dataset"
    config = ShoutConfig

    def __init__(self, config: ShoutConfig) -> None:
        self.config = config

    def process(self, lf, ctx):
        return lf
'''


@pytest.fixture
def project_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Project:
    """A temporary project declaring one dataset-stage custom op."""
    package = tmp_path / "demo_pkg"
    preprocess = package / "preprocess"
    preprocess.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (preprocess / "__init__.py").write_text("", encoding="utf-8")
    (preprocess / "ops.py").write_text(_PROJECT_OP_SOURCE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        yield Project(
            root=tmp_path,
            package="demo_pkg",
            experiments="demo_pkg.experiments",
            marker=tmp_path / "pyproject.toml",
        )
    finally:
        for name in list(sys.modules):
            if name == "demo_pkg" or name.startswith("demo_pkg."):
                sys.modules.pop(name, None)


def test_list_ops_without_origin_exits_zero_and_prints_builtins() -> None:
    result = runner.invoke(
        _cli_app(), ["preprocess", "--list-ops"], catch_exceptions=False
    )

    assert result.exit_code == 0, result.output
    assert "Builtin ops - dataset stage" in result.output
    assert "Builtin ops - partition stage" in result.output
    assert "filter-eq" in result.output
    assert "tokenise" in result.output


def test_builtin_dataset_group_precedes_partition_group() -> None:
    result = runner.invoke(
        _cli_app(), ["preprocess", "--list-ops"], catch_exceptions=False
    )

    assert result.exit_code == 0, result.output
    output = result.output
    dataset = output.index("Builtin ops - dataset stage")
    partition = output.index("Builtin ops - partition stage")
    assert dataset < partition
    assert output.index("lowercase", dataset) < output.index("dropna", partition)


def test_listing_shows_required_and_default_args() -> None:
    output = _render()

    assert "cols: str[] (required)" in output
    assert "val: any (required)" in output
    assert "vals: any[] (required)" in output
    assert (
        "value_type: auto|string|int|float|bool|date|datetime = auto"
        in output
    )
    assert "min_chars: int? = None" in output
    assert "suffix: str? = None" in output
    assert "tokeniser: str = hf:whitespace" in output


def test_listing_uses_colour_and_inset_row_separators() -> None:
    stream = StringIO()
    console = Console(
        file=stream,
        width=120,
        force_terminal=True,
        color_system="standard",
    )
    render_op_listing(build_op_registry(None), console=console)
    coloured = stream.getvalue()
    assert "\x1b[" in coloured
    assert "Builtin ops" in coloured
    assert "dataset stage" in coloured

    stream = StringIO()
    plain_console = Console(
        file=stream,
        width=120,
        force_terminal=False,
        color_system=None,
    )
    render_op_listing(build_op_registry(None), console=plain_console)
    lines = stream.getvalue().splitlines()
    assert any(
        line.startswith("│ ─") and line.endswith("─ │") for line in lines
    )


def test_project_op_precedes_builtins_under_custom_group(
    project_op: Project,
) -> None:
    result = runner.invoke(
        _cli_app(project_op),
        ["preprocess", "--list-ops"],
        catch_exceptions=False,
    )

    assert result.exit_code == 0, result.output
    output = result.output
    custom = output.index("Custom ops - dataset stage")
    shout = output.index("demo-shout")
    builtin = output.index("Builtin ops - dataset stage")
    assert custom < shout < builtin

    rendered = _render(project_op)
    assert "demo-shout" in rendered
    assert "mark: str = !" in rendered
    assert "Shout text with a marker." in rendered
    assert "`" not in rendered


def test_normal_invocation_without_origin_requires_argument() -> None:
    result = runner.invoke(_cli_app(), ["preprocess"])

    assert result.exit_code != 0
    assert "Missing argument" in result.output


def test_broken_project_op_is_a_clean_bad_parameter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "broken_pkg"
    preprocess = package / "preprocess"
    preprocess.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (preprocess / "__init__.py").write_text("", encoding="utf-8")
    (preprocess / "broken.py").write_text(
        """
import does_not_exist

from neurogen.data.preprocess.ops import preprocess_op


@preprocess_op("broken")
class Broken:
    def process(self, lf, ctx):
        return lf
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    project = Project(
        root=tmp_path,
        package="broken_pkg",
        experiments="broken_pkg.experiments",
        marker=tmp_path / "pyproject.toml",
    )
    try:
        result = runner.invoke(
            _cli_app(project), ["preprocess", "--list-ops"]
        )
    finally:
        for name in list(sys.modules):
            if name == "broken_pkg" or name.startswith("broken_pkg."):
                sys.modules.pop(name, None)

    assert result.exit_code != 0
    assert "Traceback" not in result.output
    assert "cannot import preprocess op" in result.output
    assert "does_not_exist" in result.output


def test_normal_app_import_does_not_load_listing_or_op_modules() -> None:
    code = (
        "import sys; import neurogen.apps.preprocess; "
        "forbidden = {'neurogen.apps.preprocess_listing', "
        "'neurogen.data.preprocess.tokenise'} & set(sys.modules); "
        "assert not forbidden, forbidden"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
