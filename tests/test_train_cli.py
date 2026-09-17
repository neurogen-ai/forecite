"""train --config-file flag (v2.6a branch A, commit 4)."""

from __future__ import annotations

from typer.testing import CliRunner

from apps.train import app

runner = CliRunner()


def test_missing_config_file_path_is_bad_parameter() -> None:
    result = runner.invoke(
        app,
        ["--name", "cli-probe", "--config-file", "/nonexistent/config.py"],
    )
    assert result.exit_code != 0
    assert "Config file not found" in result.output
