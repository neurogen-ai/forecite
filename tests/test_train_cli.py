"""train --config-file flag (v2.6a branch A, commit 4)."""

from __future__ import annotations

import pytest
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


def test_help_lists_new_early_stop_flags_and_drops_old_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import typer.rich_utils

    # Widen the help panel so rich does not ellipsise the long option names.
    monkeypatch.setattr(typer.rich_utils, "MAX_WIDTH", 240)
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for flag in (
        "--early-stop",
        "--early-stop-threshold",
        "--early-stop-patience",
        "--early-stop-mode",
        "--early-stop-auto-parent",
        "--no-early-stop-auto-parent",
        "--early-stop-parent-id",
        "--early-stop-run-name",
    ):
        assert flag in result.output, flag
    assert "--early-stop-metric" not in result.output
    assert "--early-stop-align-step" not in result.output
    assert "best_to_epoch" in result.output
    assert "best | best_to_epoch | align" in result.output
