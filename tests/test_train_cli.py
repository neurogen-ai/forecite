"""train --config-file flag (v2.6a branch A, commit 4)."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from neurogen.apps.train import app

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
    assert "all_any_epoch" in result.output
    assert "all_to_epoch" in result.output
    assert "align_to_best" in result.output
    assert "align_to_best_at_epoch" in result.output
    assert "m=mode" in result.output
    assert "specs without m=" in result.output
