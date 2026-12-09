"""Structural pins: package namespace, wheel contents, and import weight.

These are distribution-shape pins, not module behaviour tests. They exist to
catch drift in what the artifact installs, what it ships, and what importing it
costs. Probes run in a fresh interpreter so nothing leaks from the pytest
process's own imports.

Layers
------

- **Namespace**: the distribution installs exactly one top-level package,
  ``neurogen``. No compatibility shim packages (``config``, ``data``,
  ``models``, ...) may exist in the source tree — they would recreate top-level
  pollution, cannot ship in the wheel, and would duplicate module objects
  (plans/releases/archive/0.1.md section 12).
- **Wheel contents**: ``find_packages`` discovery, PEP 561 marker, the console
  script, the tracked public default configs, and that no untracked module is
  collected by a working-tree build. A real wheel build from the worktree and
  one from a clean ``git archive`` export are inspected and the clean wheel is
  asked to import every surviving builtin experiment.
- **Import weight**: ``import neurogen``, ``import neurogen.cli``, the Modal
  client path, and the lazy app/config modules stay
  torch/transformers/mlflow/seaborn/sklearn-free and fast
  (docs/design/lazy-import-boundary.md). The deliberate import-time side
  effects and the one live ``get_type_hints`` call are pinned here too.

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

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Compatibility shim package names that must never be importable.
SHIM_ROOTS = [
    "apps",
    "builders",
    "config",
    "data",
    "models",
    "runtime",
    "training",
    "utils",
]

#: Modules that must stay out of a light import.
HEAVY = {"torch", "transformers", "mlflow", "seaborn", "sklearn"}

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


def _run_probe(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin", "HOME": "/tmp"},
        capture_output=True,
        text=True,
        timeout=120,
    )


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


class TestPackageNamespace:
    def test_no_top_level_shim_packages(self, tmp_path: Path) -> None:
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
            env={
                "PYTHONPATH": str(REPO_ROOT / "src"),
                "PATH": "/usr/bin:/bin",
                "HOME": "/tmp",
            },
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "[]"

    def test_neurogen_is_importable_and_versioned(self) -> None:
        probe = (
            "import neurogen\n"
            "print(neurogen.__version__)\n"
            "assert neurogen.__version__, 'no __version__'\n"
        )
        result = _run_probe(probe)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip()

    def test_neurogen_has_dunder_main(self) -> None:
        probe = (
            "import subprocess, sys\n"
            "r = subprocess.run([sys.executable, '-m', 'neurogen', '--help'],\n"
            "                   capture_output=True, text=True)\n"
            "assert r.returncode == 0, r.stderr\n"
            "assert 'Usage' in r.stdout\n"
        )
        result = _run_probe(probe)
        assert result.returncode == 0, result.stderr

    def test_py_typed_marker_present(self) -> None:
        assert (REPO_ROOT / "src" / "neurogen" / "py.typed").is_file()

    def test_api_frozen_surface_names(self) -> None:
        """``neurogen.api`` is the frozen 1.0 hub (section 5.5)."""
        from neurogen import api

        expected = {
            "AdamWSpec",
            "Checkpoint",
            "ArtifactProcessor",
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

    def test_api_exposes_the_experiment_module_contract(self) -> None:
        """Section 5.5: the experiment-module entry point is public and lazy.

        ``ExperimentBuilder`` resolves through the hub (and the package root's
        PEP 562 ``__getattr__``) without importing a torch-carrying module."""
        from neurogen import api

        assert "ExperimentBuilder" in api.__all__
        builder = api.ExperimentBuilder
        assert builder is not None
        import neurogen

        assert neurogen.ExperimentBuilder is not None

    def test_run_experiments_are_the_surviving_builtins(self) -> None:
        """The builtin experiment set is the three surviving modules; no removed
        experiment is selectable."""
        from neurogen.config.loader import available_experiments

        assert set(available_experiments()) == {"rhae", "rhae_gen_base", "rhlm"}


class TestWheelContents:
    def test_package_discovery_is_only_neurogen(self) -> None:
        from setuptools import find_packages

        packages = find_packages(where=str(REPO_ROOT / "src"))
        assert "neurogen" in packages
        assert all(p == "neurogen" or p.startswith("neurogen.") for p in packages), (
            f"non-neurogen top-level packages discovered: "
            f"{sorted({p for p in packages if not p.startswith('neurogen')})}"
        )
        # Every subpackage directory must carry an ``__init__.py`` so
        # ``find_packages`` ships it; a missing marker silently drops it from
        # the wheel (data/samplers did).
        assert "neurogen.data.samplers" in packages

    def test_every_shipped_module_is_tracked(self) -> None:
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

    def test_built_wheel_contains_one_top_level_package(
        self, worktree_wheel: Path
    ) -> None:
        with zipfile.ZipFile(worktree_wheel) as z:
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
            for module in PUBLIC_CONFIG_MODULES:
                assert module in names, f"public config missing from wheel: {module}"
            entry_files = [n for n in names if n.endswith("entry_points.txt")]
            assert entry_files, "no entry_points.txt in wheel"
            assert "neurogen = neurogen.cli:app" in z.read(entry_files[0]).decode()

    def test_built_wheel_ships_only_tracked_modules(
        self, worktree_wheel: Path
    ) -> None:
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
        self, tmp_path: Path
    ) -> None:
        export = _clean_export(tmp_path)
        wheel = _build_wheel(export, tmp_path / "dist")
        with zipfile.ZipFile(wheel) as z:
            names = z.namelist()
            for module in PUBLIC_CONFIG_MODULES:
                assert module in names, (
                    f"public config missing from clean wheel: {module}"
                )
                # The artifact must carry exactly the tracked public defaults,
                # not a locally seeded private copy. ``module`` is
                # wheel-relative; the tracked file lives under ``src/``.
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


class TestImportWeightIsLight:
    """Roadmap success criteria 1 and 2: the heavies stay out of light imports."""

    def test_import_neurogen_loads_no_heavy_modules(self) -> None:
        """The package root imports nothing heavy; curated names resolve
        lazily."""
        probe = (
            "import sys, neurogen\n"
            f"loaded = {HEAVY!r} & set(sys.modules)\n"
            "print(sorted(loaded))\n"
            "assert not loaded, f'heavy modules loaded: {loaded}'\n"
        )
        result = _run_probe(probe)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "[]"

    def test_import_neurogen_cli_loads_no_heavy_modules(self) -> None:
        """Roadmap success criterion 1: the five heavies stay out of
        ``import neurogen.cli``."""
        probe = (
            "import sys, neurogen.cli\n"
            f"loaded = {HEAVY!r} & set(sys.modules)\n"
            "print(sorted(loaded))\n"
            "assert not loaded, f'heavy modules loaded: {loaded}'\n"
        )
        result = _run_probe(probe)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "[]"

    def test_import_neurogen_cli_wall_time_under_ceiling(self) -> None:
        """Generous ceiling (<3s) per how-spec §3.5; catches a full
        regression to eager imports without flaking on slow CI."""
        probe = (
            "import time\n"
            "start = time.perf_counter()\n"
            "import neurogen.cli  # noqa: F401\n"
            "elapsed = time.perf_counter() - start\n"
            "print(elapsed)\n"
            "assert elapsed < 3.0, f'import neurogen.cli took {elapsed:.2f}s'\n"
        )
        result = _run_probe(probe)
        assert result.returncode == 0, result.stderr
        elapsed = float(result.stdout.strip())
        assert elapsed < 3.0

    def test_the_tune_app_import_stays_light(self) -> None:
        """The lazy-import boundary: importing the app never loads the heavies."""
        probe = (
            "import sys, neurogen.apps.tune\n"
            f"heavy = {HEAVY!r}\n"
            "assert not heavy & set(sys.modules), heavy & set(sys.modules)\n"
        )
        result = _run_probe(probe)
        assert result.returncode == 0, result.stderr

    def test_modal_client_paths_are_torch_free(self) -> None:
        """Roadmap success criterion 2: building the Modal runtime client —
        the full dispatch surface short of actually calling Modal — loads no
        torch or transformers. ``modal`` is stubbed because the real client
        is not installed in this venv and the probe never dispatches."""
        probe = (
            "import logging\n"
            "logging.disable(logging.CRITICAL)\n"
            "import sys\n"
            "from unittest.mock import MagicMock\n"
            "sys.modules['modal'] = MagicMock()\n"
            "from neurogen.config.env import Env\n"
            "import neurogen.runtime.factory\n"
            "env = Env(\n"
            "    tracking_uri='http://127.0.0.1:5000', artifact_uri='mlflow://',\n"
            "    runtime={'default': 'modal',\n"
            "             'modal': {'project': 'p', 'checkpoint_volume': 'cv'}},\n"
            "    source={'modal': {'volume': 'openalex-staged'}},\n"
            ")\n"
            "runtime = neurogen.runtime.factory.build_runtime('modal', env)\n"
            "from neurogen.runtime.modal_runtime import ModalRuntime\n"
            "assert isinstance(runtime, ModalRuntime)\n"
            "loaded = {'torch', 'transformers'} & set(sys.modules)\n"
            "print(sorted(loaded))\n"
            "assert not loaded, f'torch-side modules loaded: {loaded}'\n"
        )
        result = _run_probe(probe)
        assert result.returncode == 0, result.stderr
        # The runtime's DEBUG log line (rich table) may precede the sentinel;
        # the probe prints the loaded set as its final line.
        assert result.stdout.strip().splitlines()[-1] == "[]"


class TestDeliberateSideEffectsPreserved:
    def test_apps_train_blanket_filterwarnings(self) -> None:
        """neurogen/apps/train.py filters every warning at import time on
        purpose; the lazy refactor must not have moved it behind a
        function."""
        probe = (
            "import warnings\n"
            "import neurogen.apps.train  # noqa: F401\n"
            "leading = [f for f in warnings.filters[:2]\n"
            "           if f[:3] == ('ignore', None, Warning)]\n"
            "assert leading, f'no leading blanket ignore filter: "
            "{warnings.filters}'\n"
        )
        result = _run_probe(probe)
        assert result.returncode == 0, result.stderr

    def test_apps_preprocess_exports_tokenizers_parallelism(self) -> None:
        """neurogen/apps/preprocess.py sets TOKENIZERS_PARALLELISM at import
        time on purpose (HF tokenisers fork-safety); pin the real state."""
        probe = (
            "import os\n"
            "import neurogen.apps.preprocess  # noqa: F401\n"
            "value = os.environ.get('TOKENIZERS_PARALLELISM')\n"
            "print(value)\n"
            "assert value == 'true', f'TOKENIZERS_PARALLELISM={value!r}'\n"
        )
        result = _run_probe(probe)
        assert result.returncode == 0, result.stderr


class TestConfigSourceIsImportLight:
    def test_config_source_loads_no_provider_or_heavy_modules(self) -> None:
        """The resolver module must stay stdlib-only; provider SDKs are
        imported inside their branches so ``import neurogen.cli`` stays
        light (docs/design/lazy-import-boundary.md)."""
        probe = (
            "import sys, neurogen.config.source\n"
            "forbidden = {'mlflow', 'boto3', 'torch', 'transformers'} & set(sys.modules)\n"
            "print(sorted(forbidden))\n"
            "assert not forbidden, forbidden\n"
        )
        result = _run_probe(probe)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "[]"


class TestMachineSettingsIsImportLight:
    def test_settings_module_loads_no_provider_or_heavy_modules(self) -> None:
        """The root ``--settings`` module resolves through config.source but
        must not pull boto3, mlflow, or torch into ``import neurogen.cli``."""
        probe = (
            "import sys, neurogen.config.settings\n"
            "forbidden = {'mlflow', 'boto3', 'torch', 'transformers'} & set(sys.modules)\n"
            "print(sorted(forbidden))\n"
            "assert not forbidden, forbidden\n"
        )
        result = _run_probe(probe)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "[]"

    def test_cli_settings_option_help_does_not_fetch_or_import_providers(
        self,
    ) -> None:
        """The root callback stores ``--settings`` raw; help stays offline."""
        probe = (
            "import sys\n"
            "from typer.testing import CliRunner\n"
            "import neurogen.cli as main\n"
            "result = CliRunner().invoke(\n"
            "    main.app, ['--settings', 's3://bucket/settings.toml', '--help']\n"
            ")\n"
            "assert result.exit_code == 0, result.output\n"
            "forbidden = {'mlflow', 'boto3', 'torch'} & set(sys.modules)\n"
            "print(sorted(forbidden))\n"
            "assert not forbidden, forbidden\n"
        )
        result = _run_probe(probe)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "[]"


class TestImageCliIsImportLight:
    def test_image_export_help_loads_no_builder_modules(self) -> None:
        """``neurogen image`` renders a build context itself; it must not
        import a container builder, a provider SDK, or the training stack at
        CLI import/help time."""
        probe = (
            "import sys\n"
            "from typer.testing import CliRunner\n"
            "import neurogen.cli as main\n"
            "result = CliRunner().invoke(\n"
            "    main.app, ['image', 'export', '--help']\n"
            ")\n"
            "assert result.exit_code == 0, result.output\n"
            "forbidden = {\n"
            "    'torch', 'transformers', 'mlflow', 'seaborn', 'sklearn',\n"
            "    'modal', 'docker',\n"
            "} & set(sys.modules)\n"
            "print(sorted(forbidden))\n"
            "assert not forbidden, forbidden\n"
        )
        result = _run_probe(probe)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip().splitlines()[-1] == "[]"


class TestGetTypeHintsGuard:
    def test_steps_coerce_resolves_stringified_annotations(self) -> None:
        """The one live get_type_hints call
        (neurogen/data/preprocess/steps.py _coerce) must keep resolving the
        steps' stringified annotations — the guard the config-lazy branch's
        tripwire comments point at."""
        from neurogen.data.preprocess.steps import LengthTrim, step_from_dict

        step = step_from_dict(
            {"tag": "clean", "col": "x", "trim": {"min_chars": 3}}
        )
        assert step.trim == LengthTrim(min_chars=3)

    def test_no_runtime_get_type_hints_outside_steps(self) -> None:
        """Static tripwire: Experiment and RunContext carry stringified
        annotations behind TYPE_CHECKING precisely so nothing calls
        get_type_hints on them at runtime (it would name-error on the
        torch imports). The only permitted live call is in steps.py."""
        allowed = {"src/neurogen/data/preprocess/steps.py"}
        hits: list[str] = []
        for py in sorted((REPO_ROOT / "src").rglob("*.py")):
            rel = py.relative_to(REPO_ROOT).as_posix()
            if rel in allowed or "__pycache__" in rel:
                continue
            code = "\n".join(
                line.split("#")[0]
                for line in py.read_text(encoding="utf-8").splitlines()
            )
            if "get_type_hints" in code:
                hits.append(rel)
        assert hits == [], f"unexpected get_type_hints call sites: {hits}"

    def test_config_dataclasses_resolve_after_steps_guard(self) -> None:
        """Both tripwire dataclasses import cleanly and the steps resolver
        still works after the config package has been loaded — the sequence
        that would name-error if a runtime get_type_hints ever ran on them."""
        from neurogen.config.experiment import Experiment
        from neurogen.config.runtime import RunContext

        assert Experiment is not None
        assert RunContext is not None
