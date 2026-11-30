"""Wheel-content pins for the 1.0 distribution.

The distribution must install exactly one top-level package, ``neurogen``, ship
the PEP 561 marker, and carry the tracked public default configs that the
builtin experiments import. Layers:

- a fast, deterministic check of the source-tree package discovery that drives
  the wheel contents, plus a check that every shipped module is tracked so a
  working-tree build cannot differ from a clean-checkout build;
- a real wheel build from the worktree, inspected for top-level packages,
  ``py.typed``, the ``neurogen`` console-script entry point, the public config
  modules, and that no untracked module was collected;
- a real wheel build from a clean ``git archive`` export, inspected for the same
  public configs and asked to import every surviving builtin experiment.

The build tests skip with a clear reason when the ``build`` frontend or git is
unavailable (``build`` is part of the ``release`` dependency group; CI runs the
wheel smoke separately).
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Public default configs. The builtin experiments import these directly, so a
# wheel without them cannot load a builtin. Sweep specs are project-owned and
# deliberately not shipped.
PUBLIC_CONFIG_MODULES = (
    "neurogen/config/experiment_configs/__init__.py",
    "neurogen/config/experiment_configs/rhae.py",
    "neurogen/config/experiment_configs/rhae_gen_base.py",
    "neurogen/config/experiment_configs/rhlm.py",
)

BUILTIN_EXPERIMENTS = ("rhae", "rhae_gen_base", "rhlm")


def _git(*args: str) -> str | None:
    """Run ``git`` in the repo, or return ``None`` when unavailable."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def _tracked_modules() -> set[str]:
    """Repo-relative paths of every tracked ``.py`` under ``src/neurogen``."""
    listing = _git("ls-files", "src/neurogen")
    if listing is None:
        pytest.skip("git is unavailable; cannot prove the shipped modules are tracked")
    return {line for line in listing.splitlines() if line.endswith(".py")}


def _build_frontend_available() -> bool:
    # Match the python-build frontend specifically; an unrelated ``build``
    # package may be present transitively and would satisfy a bare import.
    # ``find_spec`` raises (rather than returning None) when the parent package
    # is absent, so treat both as "frontend unavailable".
    try:
        return importlib.util.find_spec("build.__main__") is not None
    except ModuleNotFoundError:
        return False


def _build_wheel(source: Path, dest: Path) -> Path:
    if not _build_frontend_available():
        pytest.skip("python-build frontend not installed")
    result = subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(dest), str(source)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        pytest.fail(f"wheel build failed:\n{result.stdout}\n{result.stderr}")
    wheels = sorted(dest.glob("*.whl"))
    assert wheels, "no wheel produced"
    return wheels[-1]


def _clean_export(dest: Path) -> Path:
    """Extract ``git archive HEAD`` into ``dest`` and return the export root."""
    archive = dest / "export.tar"
    if _git("archive", "--format=tar", "-o", str(archive), "HEAD") is None:
        pytest.skip("git is unavailable; cannot build from a clean export")
    root = dest / "export"
    root.mkdir()
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
    return root


@pytest.fixture(scope="session")
def worktree_wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Wheel built from the working tree, seeded private files included."""
    return _build_wheel(REPO_ROOT, tmp_path_factory.mktemp("dist-worktree"))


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


def test_every_shipped_module_is_tracked() -> None:
    """A shipped module that is untracked would only exist in a seeded build."""
    tracked = _tracked_modules()
    shipped = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "src" / "neurogen").rglob("*.py")
    }
    untracked = sorted(shipped - tracked)
    assert not untracked, (
        "modules under src/neurogen are not tracked by git, so a clean-checkout "
        f"build would not ship them: {untracked}"
    )


def test_built_wheel_contains_one_top_level_package(worktree_wheel: Path) -> None:
    with zipfile.ZipFile(worktree_wheel) as z:
        names = z.namelist()
        top_level = sorted({n.split("/")[0] for n in names})
        packages = [t for t in top_level if not t.endswith(".dist-info")]
        assert packages == ["neurogen"], f"unexpected top-level entries: {packages}"
        assert "neurogen/py.typed" in names
        assert "neurogen/api.py" in names
        assert "neurogen/__main__.py" in names
        # The lazily re-exported samplers must ship even though ``neurogen.data``
        # imports them on demand.
        assert "neurogen/data/samplers/__init__.py" in names
        assert "neurogen/data/samplers/portion_sampler.py" in names
        for module in PUBLIC_CONFIG_MODULES:
            assert module in names, f"public config missing from wheel: {module}"
        entry_files = [n for n in names if n.endswith("entry_points.txt")]
        assert entry_files, "no entry_points.txt in wheel"
        assert "neurogen = neurogen.cli:app" in z.read(entry_files[0]).decode()


def test_built_wheel_ships_only_tracked_modules(worktree_wheel: Path) -> None:
    """The seeded-worktree build must not collect an untracked private module."""
    tracked = _tracked_modules()
    with zipfile.ZipFile(worktree_wheel) as z:
        shipped = [
            f"src/{name}"
            for name in z.namelist()
            if name.endswith(".py") and name.startswith("neurogen/")
        ]
    untracked = sorted(set(shipped) - tracked)
    assert not untracked, (
        "the wheel carries modules that are not tracked by git, so the artifact "
        f"depends on the local working tree: {untracked}"
    )


def test_clean_export_wheel_ships_public_configs_and_imports_builtins(
    tmp_path: Path,
) -> None:
    export = _clean_export(tmp_path)
    wheel = _build_wheel(export, tmp_path / "dist")
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        for module in PUBLIC_CONFIG_MODULES:
            assert module in names, f"public config missing from clean wheel: {module}"
            # The artifact must carry exactly the tracked public defaults, not a
            # locally seeded private copy. ``module`` is wheel-relative; the
            # tracked file lives under ``src/``.
            tracked = REPO_ROOT / "src" / module
            assert z.read(module) == tracked.read_bytes(), (
                f"{module} in the wheel differs from the tracked file"
            )
        extracted = tmp_path / "wheel"
        z.extractall(extracted)

    script = (
        "import importlib, sys\n"
        "root = sys.argv[1]\n"
        "import neurogen\n"
        "assert neurogen.__file__.startswith(root), neurogen.__file__\n"
        "for stem in sys.argv[2:]:\n"
        "    module = importlib.import_module(f'neurogen.experiments.{stem}')\n"
        "    assert isinstance(module.experiment_name, str), stem\n"
        "    print(stem, module.experiment_name)\n"
    )
    env = dict(os.environ, PYTHONPATH=str(extracted))
    result = subprocess.run(
        [sys.executable, "-c", script, str(extracted), *BUILTIN_EXPERIMENTS],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, (
        "builtin experiments do not import from the installed wheel:\n"
        f"{result.stdout}\n{result.stderr}"
    )
    for stem in BUILTIN_EXPERIMENTS:
        assert stem in result.stdout, f"{stem} did not import from the wheel"
