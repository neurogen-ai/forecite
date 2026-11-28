"""CLI tests for the preprocess app (plan 2.1, T4b)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl
import typer
from typer.testing import CliRunner

from neurogen.apps.preprocess import main as preprocess_main
import typer
from typer.testing import CliRunner

# The shipped CLI registers ``preprocess.main`` directly on the root app
# (src/neurogen/cli.py); replicate that so ORIGIN parsing behaves the same.
_root = typer.Typer(pretty_exceptions_enable=False)
_root.command(name="preprocess")(preprocess_main)


@_root.command(name="_other")  # ensures the root parses as a group, as in neurogen.cli
def _other() -> None:
    raise NotImplementedError
app = _root

runner = CliRunner()


def test_typer_preserves_repeated_option_order() -> None:
    """Typer must deliver repeated --op values in flag order for _parse_ops."""
    probe = typer.Typer()

    @probe.command()
    def go(ops: list[str] = typer.Option([], "--op")) -> None:
        print("\n".join(ops))

    result = runner.invoke(probe, ["--op", "clean:a", "--op", "dropna:b", "--op", "embed:c"])
    assert result.exit_code == 0
    assert result.output.splitlines() == ["clean:a", "dropna:b", "embed:c"]


def _make_fixture(tmp_path) -> tuple[str, str]:
    src = tmp_path / "src"
    src.mkdir()
    pl.DataFrame(
        {
            "text": ["hello world", "hi", None, "valid text here"],
            "language": ["en", "en", "en", "en"],
            "is_license_safe": [True, True, True, True],
            "publication_date": [datetime(2020, 1, 1)] * 4,
            "field_id": [1, 2, 3, 4],
            "type": ["article"] * 4,
        }
    ).write_parquet(src / "part_0.parquet")
    return str(src), str(tmp_path)


def test_cli_dry_run_clean_dropna(tmp_path) -> None:
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "clean:text",
            "--trim-min-chars",
            "5",
            "--op",
            "dropna:text,language",
            "--dry-run",
            "--source-base-dir",
            base_dir,
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    # dry-run prints the collected frame
    assert "shape:" in result.output
    assert "hello world" in result.output


def test_cli_assign_id_off_by_default(tmp_path) -> None:
    """``--assign-id`` is off by default; the flag opts in."""
    origin, base_dir = _make_fixture(tmp_path)

    def run(name: str, extra: list[str]) -> pl.DataFrame:
        result = runner.invoke(
            app,
            [
                "preprocess",
                origin,
                "--name",
                name,
                "--op",
                "clean:text",
                "--source-base-dir",
                base_dir,
                *extra,
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        files = sorted((Path(base_dir) / name).glob("*.parquet"))
        assert files, f"no parquet output for {name}"
        return pl.read_parquet(files)

    without_id = run("without_id", [])
    assert "id" not in without_id.columns

    with_id = run("with_id", ["--assign-id"])
    assert with_id["id"].to_list() == list(range(with_id.height))


def test_cli_unknown_builtin_tokeniser_is_bad_parameter(tmp_path) -> None:
    """A builtin-tokeniser typo must fail at parse time, before the run."""
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "tokenise:text,tokeniser=builtin:single_byte_levl",
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    assert "Unknown builtin tokeniser" in result.output
    assert "Traceback" not in result.output


def test_cli_embedder_without_embed_op_is_bad_parameter(tmp_path) -> None:
    origin, base_dir = _make_fixture(tmp_path)
    result = runner.invoke(
        app,
        [
            "preprocess",
            origin,
            "--op",
            "clean:text",
            "--embedder-kwargs",
            "device=cpu",
            "--source-base-dir",
            base_dir,
        ],
    )
    assert result.exit_code != 0
    assert "no embed" in result.output
    assert "Traceback" not in result.output
