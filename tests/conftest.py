import os
from pathlib import Path

import pytest

from neurogen.config.env import Env


@pytest.fixture(autouse=True)
def _disable_rich_color(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep CLI help output plain so substring assertions are stable.

    Typer evaluates ``FORCE_TERMINAL`` at import time from CI env vars
    (``GITHUB_ACTIONS``/``FORCE_COLOR``/``PY_COLORS``). Forced color makes
    Rich's highlighter split option names such as ``--dry-run`` across SGR
    spans, so raw checks like ``"--dry-run" in result.output`` fail only on
    CI. ``_get_rich_console`` reads the module global at call time, so
    patching it here is enough.
    """
    import typer.rich_utils

    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", False)


@pytest.fixture(autouse=True)
def _reset_project_override() -> None:
    """The root CLI pins a project for the process; keep tests independent."""
    from neurogen.project import set_project_override

    set_project_override(None)
    yield
    set_project_override(None)


@pytest.fixture(autouse=True)
def _isolate_mlflow() -> None:
    """End leaked active runs and restore the tracking URI after each test.

    MLflow's atexit handler terminates any run left active at interpreter
    shutdown. If a later test has pointed the global tracking URI at an
    unreachable server, that termination blocks in HTTP retries and makes the
    whole suite appear to hang after all tests have passed.
    """
    import mlflow

    original_uri = mlflow.get_tracking_uri()
    # ``set_tracking_uri`` writes MLFLOW_TRACKING_URI; restore the environment
    # too so load_env's MLFLOW_TRACKING_URI precedence does not leak a previous
    # test's store into the next one.
    original_env = os.environ.get("MLFLOW_TRACKING_URI")
    yield
    try:
        if mlflow.active_run() is not None:
            mlflow.end_run()
    except Exception:
        pass
    finally:
        mlflow.set_tracking_uri(original_uri)
        if original_env is None:
            os.environ.pop("MLFLOW_TRACKING_URI", None)
        else:
            os.environ["MLFLOW_TRACKING_URI"] = original_env


@pytest.fixture(autouse=True)
def _isolate_cache_root() -> None:
    """Restore ``FORECITE_CACHE_DIR`` exactly after each test.

    ``init_container_cache_root`` writes the variable itself when the container
    has a checkpoint volume, so a test that only clears the key with
    ``monkeypatch.delenv(..., raising=False)`` registers no undo for a key that
    was absent at setup and leaves ``/modal/<volume>`` behind. Later tests that
    resolve their cache root from the environment then read and write outside
    their temp directory. Snapshot the value here; this fixture finalizes after
    the test's own monkeypatch undo, so it wins either way.
    """
    original = os.environ.get("FORECITE_CACHE_DIR")
    yield
    if original is None:
        os.environ.pop("FORECITE_CACHE_DIR", None)
    else:
        os.environ["FORECITE_CACHE_DIR"] = original


@pytest.fixture
def env(tmp_path: Path) -> Env:
    """Return an Env with source backends pointing at temp directories."""
    return Env(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        artifact_uri="mlflow://",
        runtime={"default": "local"},
        source={
            "default": "local",
            "local": {"base_dir": str(tmp_path / "data")},
            "modal": {"volume": "test-volume"},
        },
    )
