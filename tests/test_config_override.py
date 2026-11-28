"""Tests for the exec-and-pin config redirect (v2.6a branch A).

``config_override`` execs a caller-supplied config source as the experiment's
config module and pins it in ``sys.modules`` for one process. These tests pin
the pin/restore semantics and the module-name redirect that experiment
modules rely on (their hardcoded
``from neurogen.config.experiment_configs.<stem> import ...``).
"""

from __future__ import annotations

import importlib
import sys

import pytest

from neurogen.config.override import config_override


def _config_module(stem: str) -> object:
    return importlib.import_module(f"neurogen.config.experiment_configs.{stem}")


def test_override_pins_module_for_the_block_and_restores() -> None:
    # Seed the real config module first so the exit path restores it.
    real = _config_module("rhae")
    key = "neurogen.config.experiment_configs.rhae"
    source = b"experiment_name = 'Redirected'\n_X = 1\n"
    with config_override("rhae", source):
        pinned = sys.modules[key]
        assert pinned is not real
        assert pinned.experiment_name == "Redirected"
        assert pinned._X == 1  # noqa: SLF001
    assert sys.modules[key] is real


def test_override_without_prior_binding_is_unpinned_on_exit() -> None:
    key = "neurogen.config.experiment_configs.__no_such_experiment__"
    source = b"experiment_name = 'Nope'\n"
    with config_override("__no_such_experiment__", source):
        assert key in sys.modules
    assert key not in sys.modules


def test_override_experiment_name_redirects_experiment_import() -> None:
    """The point of the seam: an experiment module exec'd under the pin
    resolves its hardcoded config import to the override."""
    stem = "rhae"
    base = _config_module(stem)
    source = b"experiment_name = 'Redirected'\nPAD_TOKEN_ID = -1\n"
    with config_override(stem, source):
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
        with config_override("__probe_invalid__", source):
            pass  # pragma: no cover - the manager raises before yielding


def test_config_without_experiment_name_is_pinned() -> None:
    """Base instance configs may declare no ``experiment_name``; the override
    must still pin their bytes, since the pin is keyed by the experiment
    argument, not the declaration."""
    key = "neurogen.config.experiment_configs.__probe_no_name__"
    source = b"_THETA = 0.75\n"
    with config_override("__probe_no_name__", source):
        pinned = sys.modules[key]
        assert pinned._THETA == 0.75  # noqa: SLF001
    assert key not in sys.modules
