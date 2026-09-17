"""Tests for the exec-and-pin config redirect (v2.6a branch A, commit 1)."""

from __future__ import annotations

import importlib
import sys

import pytest

from config.override import config_override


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
        b"",
        b"experiment_name = 5\n",
        b"experiment_name = None\n",
        b"_THETA = 0.75\n",
    ],
)
def test_missing_or_non_string_experiment_name_raises(source: bytes) -> None:
    with pytest.raises(ValueError, match="'experiment_name'"):
        with config_override("__probe_invalid__", source):
            pass  # pragma: no cover - the manager raises before yielding
