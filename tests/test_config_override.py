"""Tests for the exec-and-pin config redirect (v2.6a branch A).

``config_override`` execs a caller-supplied config source as the experiment's
config module and pins it in ``sys.modules`` for one process. These tests pin
the pin/restore semantics and the module-name redirect that experiment
modules rely on (their hardcoded
``from neurogen.config.experiment_configs.<stem> import ...``).

The trailing integration classes cover the same seam end to end against the
surviving public builtin ``rhae`` and its tracked default config: the
override reaches a real ``build()`` graph, and a train run logs the override
bytes as ``config_override.py`` beside ``experiment.py``. They replace the
removed ``retrieval_forecast`` probes, whose subject the owner deleted.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import polars as pl
import pytest

from neurogen.config.experiment_configs.rhae import SOURCE_NAME
from neurogen.config.loader import config_module_name
from neurogen.config.override import config_override

# The one stable identity the train/eval/tune call sites share: the config
# module name derived from the resolved experiment module (section 7.5).
_BUILTIN_CONFIG_MODULE = config_module_name("neurogen.experiments.rhae")


def _config_module(stem: str) -> object:
    return importlib.import_module(f"neurogen.config.experiment_configs.{stem}")


def test_override_pins_module_for_the_block_and_restores() -> None:
    # Seed the real config module first so the exit path restores it.
    real = _config_module("rhae")
    key = _BUILTIN_CONFIG_MODULE
    source = b"experiment_name = 'Redirected'\n_X = 1\n"
    with config_override(key, source):
        pinned = sys.modules[key]
        assert pinned is not real
        assert pinned.experiment_name == "Redirected"
        assert pinned._X == 1  # noqa: SLF001
    assert sys.modules[key] is real


def test_override_without_prior_binding_is_unpinned_on_exit() -> None:
    key = "neurogen.config.experiment_configs.__no_such_experiment__"
    source = b"experiment_name = 'Nope'\n"
    with config_override(key, source):
        assert key in sys.modules
    assert key not in sys.modules


def test_override_experiment_name_redirects_experiment_import() -> None:
    """The point of the seam: an experiment module exec'd under the pin
    resolves its hardcoded config import to the override."""
    stem = "rhae"
    base = _config_module(stem)
    source = b"experiment_name = 'Redirected'\nPAD_TOKEN_ID = -1\n"
    with config_override(_BUILTIN_CONFIG_MODULE, source):
        # The ``from <module> import ...`` form is what experiment modules
        # use; it resolves through the pinned sys.modules entry.
        from neurogen.config.experiment_configs.rhae import (  # noqa: PLC0415
            PAD_TOKEN_ID,
            experiment_name,
        )

        assert experiment_name == "Redirected"
        assert PAD_TOKEN_ID == -1  # noqa: SLF001
        assert base.PAD_TOKEN_ID != -1  # noqa: SLF001 - real module untouched
    assert sys.modules[f"neurogen.config.experiment_configs.{stem}"] is base


@pytest.mark.parametrize(
    "source",
    [
        b"experiment_name = 5\n",
        b"experiment_name = None\n",
    ],
)
def test_non_string_experiment_name_raises(source: bytes) -> None:
    with pytest.raises(ValueError, match="'experiment_name'"):
        with config_override(
            "neurogen.config.experiment_configs.__probe_invalid__", source
        ):
            pass  # pragma: no cover - the manager raises before yielding


def test_config_without_experiment_name_is_pinned() -> None:
    """Base instance configs may declare no ``experiment_name``; the override
    must still pin their bytes, since the pin is keyed by the config module
    argument, not the declaration."""
    key = "neurogen.config.experiment_configs.__probe_no_name__"
    source = b"_THETA = 0.75\n"
    with config_override(key, source):
        pinned = sys.modules[key]
        assert pinned._THETA == 0.75  # noqa: SLF001
    assert key not in sys.modules


# ---------------------------------------------------------------------------
# Integration: the surviving public builtin ``rhae`` loads and trains under a
# config override (restored for 0.1.0; the removed probes used the deleted
# ``retrieval_forecast`` experiment).
# ---------------------------------------------------------------------------

_BUILTIN_STEM = "rhae"
_BUILTIN_CONFIG = Path("src/neurogen/config/experiment_configs/rhae.py")
_BUILTIN_EXPERIMENT = Path("src/neurogen/experiments/rhae.py")


def _synthetic_corpus() -> pl.DataFrame:
    """A tiny staged corpus matching the public rhae config's ``x``/``id``."""
    return pl.DataFrame(
        {
            "id": list(range(10)),
            "text_bytes": [[10 + (i % 5)] * (1 + (i % 4)) for i in range(10)],
        }
    )


def _stage_corpus(root: Path) -> None:
    target = root / SOURCE_NAME
    target.mkdir(parents=True)
    _synthetic_corpus().write_parquet(target / "part.0.parquet")


@pytest.fixture(scope="module")
def staged_env(tmp_path_factory: pytest.TempPathFactory):
    from neurogen.config.env import Env

    root = tmp_path_factory.mktemp("config-override-probe")
    _stage_corpus(root)
    return Env(
        tracking_uri=f"sqlite:///{root / 'mlflow.db'}",
        artifact_uri="mlflow://",
        source={"default": "local", "local": {"base_dir": str(root)}},
    )


def _overridden_config() -> bytes:
    base = _BUILTIN_CONFIG.read_bytes()
    assert b"\nEPOCHS = 1\n" in base
    return base.replace(b"\nEPOCHS = 1\n", b"\nEPOCHS = 2\n")


def test_builtin_build_succeeds_with_one_overridden_config_value(
    staged_env,
) -> None:
    import torch

    from neurogen.config.loader import load_experiment_from_path
    from neurogen.config.runtime import RunContext

    runtime = RunContext(device=torch.device("cpu"), dtype=torch.float32)
    with config_override(_BUILTIN_CONFIG_MODULE, _overridden_config()):
        experiment = load_experiment_from_path(
            _BUILTIN_EXPERIMENT, runtime, env=staged_env
        )
        # The override reached the built graph: the temp config's EPOCHS (2)
        # wins over the base file's 1.
        assert experiment.epochs == 2
    # Prior binding restored, so later loads see the base config again.
    from neurogen.config.experiment_configs.rhae import EPOCHS

    assert EPOCHS == 1


def _train_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    experiment: str,
    config_override: bytes | None,
    config_module: str | None,
) -> tuple[bytes, dict[str, str], list[str]]:
    """Run one real train job; return its config artifact, params, artifacts."""
    import mlflow
    from mlflow.tracking import MlflowClient

    from neurogen.config.env import Env
    from neurogen.training.pipeline.train import TrainJob, run_train_pipeline

    # No training loop: stub the engine; the run still exercises the full
    # build + artifact-logging path.
    monkeypatch.setattr(
        "neurogen.training.engine.Engine.fit",
        lambda self, *, start_epoch, run_id, experiment_id: {},
    )

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)
    experiment_id = mlflow.create_experiment(experiment)
    run = MlflowClient().create_run(experiment_id)

    source_root = tmp_path / "corpus"
    _stage_corpus(source_root)

    env = Env(
        tracking_uri=tracking_uri,
        artifact_uri="mlflow://",
        source={"default": "local", "local": {"base_dir": str(source_root)}},
    )
    job = TrainJob(
        experiment_name=_BUILTIN_STEM,
        experiment_source=_BUILTIN_EXPERIMENT.read_bytes(),
        run_name=experiment,
        env=env,
        gpu=False,
        config_override=config_override,
        config_module=config_module,
        run_id=run.info.run_id,
    )
    result = run_train_pipeline(job)
    assert result.status == "completed"

    client = MlflowClient()
    artifacts = [a.path for a in client.list_artifacts(run.info.run_id)]
    config_path = Path(
        client.download_artifacts(
            run.info.run_id, "config_override.py", str(tmp_path / "download")
        )
    )
    params = dict(client.get_run(run.info.run_id).data.params)
    return config_path.read_bytes(), params, artifacts


def test_train_run_logs_config_override_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A train run carrying config_override bytes logs ``config_override.py``
    at artifact root, next to ``experiment.py``, with the run's artifact URI."""
    override = _overridden_config()

    artifact, params, artifacts = _train_run(
        monkeypatch,
        tmp_path,
        experiment="config-override-artifact",
        config_override=override,
        config_module=_BUILTIN_CONFIG_MODULE,
    )

    assert "config_override.py" in artifacts
    assert "experiment.py" in artifacts
    # Original override bytes survive verbatim; exactly one ARTIFACT_URI line
    # is appended so eval can resolve where this run wrote its artifacts.
    assert artifact == override + b'ARTIFACT_URI = "mlflow://"\n'
    assert b"\nEPOCHS = 2\n" in artifact
    assert artifact.count(b"ARTIFACT_URI") == 1
    # The artifact URI itself is machine settings, never a logged param.
    assert not [key for key in params if "artifact_uri" in key.lower()]


def test_train_without_an_override_still_records_the_artifact_uri(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every run uploads a config artifact, override or not."""
    artifact, params, artifacts = _train_run(
        monkeypatch,
        tmp_path,
        experiment="config-artifact-without-override",
        config_override=None,
        config_module=None,
    )

    assert "config_override.py" in artifacts
    assert artifact == b'ARTIFACT_URI = "mlflow://"\n'
    assert not [key for key in params if "artifact_uri" in key.lower()]


def test_config_artifact_bytes_appends_one_uri_line() -> None:
    from neurogen.training.pipeline.train import config_artifact_bytes

    assert config_artifact_bytes(None, "s3://bucket/prefix") == (
        b'ARTIFACT_URI = "s3://bucket/prefix"\n'
    )
    assert config_artifact_bytes(b"EPOCHS = 2\n", "mlflow://") == (
        b'EPOCHS = 2\nARTIFACT_URI = "mlflow://"\n'
    )
    # A source without a trailing newline does not get a mangled last line.
    assert config_artifact_bytes(b"EPOCHS = 2", "mlflow://") == (
        b'EPOCHS = 2\nARTIFACT_URI = "mlflow://"\n'
    )
