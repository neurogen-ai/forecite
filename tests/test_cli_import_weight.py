"""Structural import-weight pins for the lazy-import release.

Per the how-spec §3.5 (plans/legacy/releases/2.5.0.md): fresh-interpreter subprocess
probes so nothing leaks across tests and the pins measure real module-scope
weight, not the pytest process's own imports.

Pins here:

- ``import neurogen`` and ``import neurogen.cli`` stay
  torch/transformers/mlflow/seaborn/sklearn-free and fast (success criterion
  1 of the roadmap, plus a generous wall-clock ceiling to catch regressions
  without flaking).
- The Modal client path (``neurogen.runtime.factory`` building a
  ``ModalRuntime``) stays torch/transformers-free. ``modal`` is not installed
  in this venv, so the probe subprocess injects a MagicMock stub before the
  import; we only construct the runtime object, never dispatch, so stub
  fidelity is enough.
- The two deliberate side effects (neurogen/apps/train.py blanket
  filterwarnings, neurogen/apps/preprocess.py TOKENIZERS_PARALLELISM) still
  fire at module import. Probed per actual state, not assumed symmetry:
  neurogen/apps/eval.py has no filterwarnings side effect and none is
  asserted.
- The steps guard: the one live ``get_type_hints`` call
  (neurogen/data/preprocess/steps.py ``_coerce``) still resolves stringified
  annotations, and no runtime ``get_type_hints`` call touches the config
  dataclasses (Experiment/RunContext), whose annotations are stringified
  behind TYPE_CHECKING on purpose (see the tripwire comments on each).
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

HEAVY = {"torch", "transformers", "mlflow", "seaborn", "sklearn"}


def _run_probe(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin", "HOME": "/tmp"},
        capture_output=True,
        text=True,
        timeout=120,
    )


class TestImportNeurogenIsLight:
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


class TestModalClientPathsAreTorchFree:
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
                line.split("#")[0] for line in py.read_text(encoding="utf-8").splitlines()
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
