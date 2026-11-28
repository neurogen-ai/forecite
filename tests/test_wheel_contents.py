"""Wheel-content pins for the 1.0 distribution.

The distribution must install exactly one top-level package, ``neurogen``, and
ship the PEP 561 marker. Two layers:

- a fast, deterministic check of the source-tree package discovery that drives
  the wheel contents;
- a real wheel build inspected for top-level packages, ``py.typed`` and the
  ``neurogen`` console-script entry point. The build test skips with a clear
  reason when the ``build`` frontend is unavailable (it is part of the
  ``release`` dependency group; CI runs the wheel smoke separately).
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_package_discovery_is_only_neurogen() -> None:
    from setuptools import find_packages

    packages = find_packages(where=str(REPO_ROOT / "src"))
    assert "neurogen" in packages
    assert all(p == "neurogen" or p.startswith("neurogen.") for p in packages), (
        f"non-neurogen top-level packages discovered: "
        f"{sorted({p for p in packages if not p.startswith('neurogen')})}"
    )
    # Every subpackage directory must carry an ``__init__.py`` so
    # ``find_packages`` ships it; a missing marker silently drops it from the
    # wheel (data/samplers did).
    assert "neurogen.data.samplers" in packages


def _build_wheel(tmp_path: Path) -> Path:
    # Match the python-build frontend specifically; an unrelated ``build``
    # package may be present transitively and would satisfy a bare import.
    # ``find_spec`` raises (rather than returning None) when the parent
    # package is absent, so treat both as "frontend unavailable".
    try:
        build_frontend = importlib.util.find_spec("build.__main__")
    except ModuleNotFoundError:
        build_frontend = None
    if build_frontend is None:
        pytest.skip("python-build frontend not installed")
    out = tmp_path / "dist"
    result = subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(out), str(REPO_ROOT)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        pytest.fail(f"wheel build failed:\n{result.stdout}\n{result.stderr}")
    wheels = sorted(out.glob("*.whl"))
    assert wheels, "no wheel produced"
    return wheels[-1]


def test_built_wheel_contains_one_top_level_package(tmp_path: Path) -> None:
    wheel = _build_wheel(tmp_path)
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        top_level = sorted({n.split("/")[0] for n in names})
        packages = [t for t in top_level if not t.endswith(".dist-info")]
        assert packages == ["neurogen"], f"unexpected top-level entries: {packages}"
        assert "neurogen/py.typed" in names
        assert "neurogen/api.py" in names
        assert "neurogen/__main__.py" in names
        # The lazily re-exported samplers must ship even though
        # ``neurogen.data`` imports them on demand.
        assert "neurogen/data/samplers/__init__.py" in names
        assert "neurogen/data/samplers/portion_sampler.py" in names
        entry_files = [n for n in names if n.endswith("entry_points.txt")]
        assert entry_files, "no entry_points.txt in wheel"
        entry_points = z.read(entry_files[0]).decode()
        assert "neurogen = neurogen.cli:app" in entry_points
