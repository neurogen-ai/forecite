"""Package-namespace pins for the 1.0 rename.

The distribution installs exactly one top-level package, ``neurogen``. No
compatibility shim packages (``config``, ``data``, ``models``, ...) may exist
in the source tree — they would recreate top-level pollution, cannot ship in
the wheel, and would duplicate module objects
(plans/releases/archive/0.1.md section 12). These tests probe a fresh interpreter so
nothing leaks from the pytest process's own imports.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SHIM_ROOTS = ["apps", "builders", "config", "data", "models", "runtime", "training", "utils"]


def _run_probe(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin", "HOME": "/tmp"},
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_no_top_level_shim_packages(tmp_path: Path) -> None:
    # Probe from a neutral cwd so the repo's own ``config/`` and ``data/``
    # directories (not shim packages) are not on ``sys.path``; only
    # ``PYTHONPATH=src`` is.
    probe = (
        "import importlib.util, sys\n"
        f"roots = {SHIM_ROOTS!r}\n"
        "found = [r for r in roots if importlib.util.find_spec(r) is not None]\n"
        "print(found)\n"
        "assert not found, f'shim packages importable: {found}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=tmp_path,
        env={"PYTHONPATH": str(REPO_ROOT / "src"), "PATH": "/usr/bin:/bin", "HOME": "/tmp"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_neurogen_is_importable_and_versioned() -> None:
    probe = (
        "import neurogen\n"
        "print(neurogen.__version__)\n"
        "assert neurogen.__version__, 'no __version__'\n"
    )
    result = _run_probe(probe)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()


def test_neurogen_has_dunder_main() -> None:
    probe = (
        "import subprocess, sys\n"
        "r = subprocess.run([sys.executable, '-m', 'neurogen', '--help'],\n"
        "                   capture_output=True, text=True)\n"
        "assert r.returncode == 0, r.stderr\n"
        "assert 'Usage' in r.stdout\n"
    )
    result = _run_probe(probe)
    assert result.returncode == 0, result.stderr


def test_py_typed_marker_present() -> None:
    assert (REPO_ROOT / "src" / "neurogen" / "py.typed").is_file()


def test_api_frozen_surface_names() -> None:
    """``neurogen.api`` is the frozen 1.0 hub (section 5.5)."""
    from neurogen import api

    expected = {
        "AdamWSpec",
        "Checkpoint",
        "CheckpointProcessor",
        "CheckpointRef",
        "DataSource",
        "Env",
        "Experiment",
        "Formater",
        "LRSchedulerSpec",
        "MetricTracker",
        "OptimizerSpec",
        "RunContext",
        "Strategy",
        "StrategyConfig",
        "WarmupCosineAnnealingSpec",
        "WarmupCosineSpec",
    }
    assert expected <= set(api.__all__)


def test_api_exposes_the_experiment_module_contract() -> None:
    """Section 5.5: the experiment-module entry point is public and lazy.

    ``ExperimentBuilder`` resolves through the hub (and the package root's
    PEP 562 ``__getattr__``) without importing a torch-carrying module."""
    from neurogen import api

    assert "ExperimentBuilder" in api.__all__
    builder = api.ExperimentBuilder
    assert builder is not None
    import neurogen

    assert neurogen.ExperimentBuilder is not None


def test_run_experiments_are_the_surviving_builtins() -> None:
    """The builtin experiment set is the three surviving modules; no removed
    experiment is selectable."""
    from neurogen.config.loader import available_experiments

    assert set(available_experiments()) == {"rhae", "rhae_gen_base", "rhlm"}
