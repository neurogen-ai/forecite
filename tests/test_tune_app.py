"""The tune app (v2.6a branch C).

Commit 1 pins registration on the root Typer, the resolved-grid ``--dry-run``
(print the run count and every run name, touch nothing), and the
import-light module scope. Launch tests follow in the later commits.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

runner = CliRunner()

BASE = '''\
experiment_name: str = "RetrievalForecast-test"

seed: int | None = None

_N_QUERIES = 64  # N: query embeddings per paper
_TOP_K = 2
'''


@pytest.fixture()
def sweep_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A spec file and a base config that only the tune seams can see."""
    import config.tune_spec

    base = tmp_path / "retrieval_forecast.py"
    base.write_text(BASE, encoding="utf-8")
    spec = tmp_path / "tune.py"
    spec.write_text(
        "SWEEPS = {\n"
        "    'retrieval_forecast': {\n"
        "        '_N_QUERIES': [32, 64],\n"
        "        '_TOP_K': [1, 2],\n"
        "    },\n"
        "}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config.tune_spec, "DEFAULT_SPEC_PATH", spec)
    monkeypatch.setattr(
        config.tune_spec, "default_base_config", lambda _experiment: base
    )
    return tmp_path


def test_tune_dry_run_prints_count_and_every_run_name(sweep_env: Path) -> None:
    import main

    result = runner.invoke(main.app, ["-e", "retrieval_forecast", "tune", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "Run count: 4" in result.output
    # Cartesian product in declaration order: _N_QUERIES outer, _TOP_K inner.
    assert "_N_QUERIES=32-_TOP_K=1" in result.output
    assert "_N_QUERIES=32-_TOP_K=2" in result.output
    assert "_N_QUERIES=64-_TOP_K=1" in result.output
    assert "_N_QUERIES=64-_TOP_K=2" in result.output


def test_tune_is_registered_on_the_root_typer(sweep_env: Path) -> None:
    import main

    result = runner.invoke(main.app, ["tune", "--help"])
    assert result.exit_code == 0, result.output
    assert "--dry-run" in result.output


def test_tune_rejects_an_unswept_experiment(sweep_env: Path) -> None:
    import main

    result = runner.invoke(main.app, ["-e", "transformer_class", "tune", "--dry-run"])
    assert result.exit_code != 0


def test_tune_module_scope_stays_import_light() -> None:
    """The lazy-import boundary: importing the app never loads the heavies."""
    probe = (
        "import sys, apps.tune\n"
        "heavy = {'torch', 'transformers', 'mlflow', 'seaborn', 'sklearn'}\n"
        "assert not heavy & set(sys.modules), heavy & set(sys.modules)\n"
    )
    subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin"},
    )
