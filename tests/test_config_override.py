"""Tests for the exec-and-pin config redirect (v2.6a branch A).

``TestRedirectedBuild`` pins success criterion 1 (and checks descope
trigger 1): a real experiment module loads with one config value overridden
via ``config_override`` and ``build()`` succeeds, following the build-probe
pattern of ``tests/test_family_freeze_probe.py`` (its synthetic corpus
fixture is mirrored here so no staged data is needed).
"""

from __future__ import annotations

import importlib
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from config.override import config_override

_EXPERIMENT_STEM = "retrieval_forecast"
_SOURCE_DIR = "all-lowercase-2-embedded"


def _synthetic_corpus() -> pl.DataFrame:
    """A tiny corpus covering the variant's filters and time windows
    (mirrors tests/test_family_freeze_probe.py::_synthetic_corpus)."""
    rng = np.random.default_rng(0)
    rows = []
    for i, year in enumerate([1951, 1960, 1975, 1990, 2000, 2010, 2016, 2017]):
        rows.append(
            {
                "id": f"me-{i}",
                "title_tokens": [10, 11, 12][: 1 + i % 3],
                "abstract_tokens": [20, 21, 22, 23][: 1 + i % 4],
                "citation_normalized_percentile": 0.1 + 0.1 * i,
                "cited_by_count": i + 1,
                "field_name": "Medicine",
                "publication_date": date(year, 6, 15),
                "abstract_embedding": [
                    float(x) for x in rng.standard_normal(768)
                ],
                "title_abstract_embedding": [
                    float(x) for x in rng.standard_normal(768)
                ],
            }
        )
    return pl.DataFrame(rows)


@pytest.fixture(scope="module")
def probe_env(tmp_path_factory: pytest.TempPathFactory):
    from config.env import Env

    root = tmp_path_factory.mktemp("config-override-probe")
    target = root / _SOURCE_DIR
    target.mkdir()
    _synthetic_corpus().write_parquet(target / "part.0.parquet")
    return Env(
        tracking_uri="file:///nonexistent-config-override-probe-mlruns",
        artifact_loc=root / "artifacts",
        source={"default": "local", "local": {"base_dir": str(root)}},
    )


class TestRedirectedBuild:
    def test_build_succeeds_with_one_overridden_config_value(
        self, probe_env
    ) -> None:
        import torch

        from config.loader import load_experiment_from_path
        from config.runtime import RunContext

        base = (
            Path("src/config/experiment_configs/retrieval_forecast.py")
            .read_bytes()
        )
        assert b"_EPOCHS = 10" in base
        overridden = base.replace(b"_EPOCHS = 10", b"_EPOCHS = 11")
        runtime = RunContext(device=torch.device("cpu"), dtype=torch.float32)
        with config_override(_EXPERIMENT_STEM, overridden):
            experiment = load_experiment_from_path(
                Path("src/config/experiments/retrieval_forecast.py"),
                runtime,
                env=probe_env,
            )
            # The override reached the built graph: the temp config's
            # _EPOCHS (11) wins over the base file's 10.
            assert experiment.epochs == 11
        # Prior binding restored, so later loads see the base config again.
        from config.experiment_configs.retrieval_forecast import (  # noqa: PLC0415
            _EPOCHS,
        )

        assert _EPOCHS == 10  # noqa: SLF001


def _config_module(stem: str) -> object:
    return importlib.import_module(f"config.experiment_configs.{stem}")


def test_override_pins_module_for_the_block_and_restores() -> None:
    # Seed the real config module first so the exit path restores it.
    real = _config_module("retrieval_forecast")
    key = "config.experiment_configs.retrieval_forecast"
    source = b"experiment_name = 'RetrievalForecast-cited-gr-1-theta-5'\n_X = 1\n"
    with config_override("retrieval_forecast", source):
        pinned = sys.modules[key]
        assert pinned is not real
        assert pinned.experiment_name == "RetrievalForecast-cited-gr-1-theta-5"
        assert pinned._X == 1  # noqa: SLF001
    assert sys.modules[key] is real


def test_override_without_prior_binding_is_unpinned_on_exit() -> None:
    key = "config.experiment_configs.__no_such_experiment__"
    source = b"experiment_name = 'Nope'\n"
    with config_override("__no_such_experiment__", source):
        assert key in sys.modules
    assert key not in sys.modules


def test_override_experiment_name_redirects_experiment_import() -> None:
    """The point of the seam: an experiment module exec'd under the pin
    resolves its hardcoded config import to the override."""
    stem = "retrieval_forecast"
    base = _config_module(stem)
    source = b"experiment_name = 'Redirected'\n_THETA = 0.99\n"
    with config_override(stem, source):
        # The ``from <module> import ...`` form is what experiment modules
        # use; it resolves through the pinned sys.modules entry.
        from config.experiment_configs.retrieval_forecast import (  # noqa: PLC0415
            _THETA,
            experiment_name,
        )

        assert experiment_name == "Redirected"
        assert _THETA == 0.99  # noqa: SLF001
        assert base._THETA != 0.99  # noqa: SLF001 - real module untouched
    assert sys.modules[f"config.experiment_configs.{stem}"] is base


@pytest.mark.parametrize(
    "source",
    [
        b"experiment_name = 5\n",
        b"experiment_name = None\n",
    ],
)
def test_non_string_experiment_name_raises(source: bytes) -> None:
    with pytest.raises(ValueError, match="'experiment_name'"):
        with config_override("__probe_invalid__", source):
            pass  # pragma: no cover - the manager raises before yielding


def test_config_without_experiment_name_is_pinned() -> None:
    """Base instance configs for non-retrieval experiments declare no
    ``experiment_name``; the override must still pin their bytes, since the
    pin is keyed by the experiment argument, not the declaration."""
    key = "config.experiment_configs.__probe_no_name__"
    source = b"_THETA = 0.75\n"
    with config_override("__probe_no_name__", source):
        pinned = sys.modules[key]
        assert pinned._THETA == 0.75  # noqa: SLF001
    assert key not in sys.modules


class TestTrainPipelineArtifact:
    def test_train_run_logs_config_override_artifact(
        self, probe_env, monkeypatch, tmp_path
    ) -> None:
        """Success criterion 3: a train run carrying config_override bytes
        logs config_override.py at artifact root, next to experiment.py."""
        import mlflow
        from mlflow.tracking import MlflowClient

        from config.env import Env
        from training.pipeline.train import TrainJob, run_train_pipeline

        # No training loop: stub the engine; the run still exercises the
        # full build + artifact-logging path.
        monkeypatch.setattr(
            "training.engine.Engine.fit",
            lambda self, *, start_epoch, run_id: {},
        )

        tracking_uri = f"file://{tmp_path / 'mlruns'}"
        mlflow.set_tracking_uri(tracking_uri)
        experiment_id = mlflow.create_experiment("config-override-artifact")
        run = MlflowClient().create_run(experiment_id)

        source_root = tmp_path / "corpus"
        target = source_root / _SOURCE_DIR
        target.mkdir(parents=True)
        _synthetic_corpus().write_parquet(target / "part.0.parquet")

        base = (
            Path("src/config/experiment_configs/retrieval_forecast.py")
            .read_bytes()
        )
        env = Env(
            tracking_uri=tracking_uri,
            artifact_loc=tmp_path / "artifacts",
            source={
                "default": "local",
                "local": {"base_dir": str(source_root)},
            },
        )
        job = TrainJob(
            experiment_name=_EXPERIMENT_STEM,
            experiment_source=Path(
                "src/config/experiments/retrieval_forecast.py"
            ).read_bytes(),
            run_name="config-override-artifact-probe",
            env=env,
            gpu=False,
            # _THETA has a single param-log path, so the override cannot
            # collide with the base config in the parameter walker.
            config_override=base.replace(b"_THETA = 0.75", b"_THETA = 0.9"),
            run_id=run.info.run_id,
        )
        result = run_train_pipeline(job)

        assert result.status == "completed"
        artifacts = [
            a.path for a in MlflowClient().list_artifacts(run.info.run_id)
        ]
        assert "config_override.py" in artifacts
        assert "experiment.py" in artifacts
