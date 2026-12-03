"""train --config flag (0.9.0 config override expansion)."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from neurogen.apps.train import app

runner = CliRunner()


def test_missing_config_path_is_bad_parameter() -> None:
    result = runner.invoke(
        app,
        [
            "-e",
            "neurogen:rhae",
            "--name",
            "cli-probe",
            "--config",
            "/nonexistent/config.py",
        ],
    )
    assert result.exit_code != 0
    assert "Config file not found" in result.output


def test_config_file_flag_is_not_accepted() -> None:
    result = runner.invoke(app, ["--config-file", "/tmp/config.py"])
    assert result.exit_code != 0
    assert "--config-file" in result.output


def test_help_lists_config_and_new_early_stop_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import typer.rich_utils

    # Widen the help panel so rich does not ellipsise the long option names.
    monkeypatch.setattr(typer.rich_utils, "MAX_WIDTH", 240)
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "--config" in result.output
    assert "--config-file" not in result.output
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
