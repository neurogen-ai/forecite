"""Experiment resolution forms and the stable override identity (section 7.5).

``resolve_experiment`` maps every accepted ``-e`` form to one
:class:`~neurogen.config.loader.ExperimentRef`. The train, eval, and tune
call sites key the ``config_override`` seam on ``ref.config_module``, so these
tests pin that the identity is identical for every spelling of the same
experiment and that a project experiment resolves without an editable install.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from neurogen.config.loader import (
    builtin_experiment,
    config_module_name,
    resolve_experiment,
    resolve_experiment_name,
)
from neurogen.project import Project, load_project


@pytest.fixture(autouse=True)
def _purge_demo_modules() -> None:
    """Resolving a project experiment imports its package; drop it after."""
    yield
    for name in list(sys.modules):
        if name == "demo" or name.startswith("demo."):
            sys.modules.pop(name, None)


MARKER = '[project]\npackage = "demo"\nexperiments = "demo.experiments"\n'
PROJECT_EXPERIMENT = '''\
"""A project experiment with inline config (no config module)."""

experiment_name = "demo-example"


def build(runtime, env):
    raise NotImplementedError
'''


def _make_project(tmp_path: Path) -> Project:
    (tmp_path / "neurogen.toml").write_text(MARKER, encoding="utf-8")
    experiments = tmp_path / "demo" / "experiments"
    experiments.mkdir(parents=True)
    (tmp_path / "demo" / "__init__.py").write_text("", encoding="utf-8")
    (experiments / "__init__.py").write_text("", encoding="utf-8")
    (experiments / "example.py").write_text(PROJECT_EXPERIMENT, encoding="utf-8")
    return load_project(tmp_path)


# --- builtin forms ---------------------------------------------------------


def test_builtin_scheme_resolves() -> None:
    ref = resolve_experiment("neurogen:rhae")
    assert ref.name == "rhae"
    assert ref.module == "neurogen.experiments.rhae"
    assert ref.builtin is True
    assert ref.config_module == "neurogen.config.experiment_configs.rhae"
    assert ref.source.name == "rhae.py"
    assert ref.config_path is not None and ref.config_path.name == "rhae.py"


def test_builtin_dotted_module_resolves_to_the_same_identity() -> None:
    by_scheme = resolve_experiment("neurogen:rhae")
    by_module = resolve_experiment("neurogen.experiments.rhae")
    assert by_module.name == by_scheme.name
    assert by_module.config_module == by_scheme.config_module
    assert by_module.source == by_scheme.source
    assert by_module.config_path == by_scheme.config_path


def test_unknown_builtin_raises() -> None:
    with pytest.raises(ValueError, match="Unknown builtin experiment"):
        resolve_experiment("neurogen:does-not-exist")


def test_unknown_scheme_raises() -> None:
    with pytest.raises(ValueError, match="Unknown experiment scheme"):
        resolve_experiment("plugin:rhae")


def test_unknown_dotted_module_raises() -> None:
    with pytest.raises(ValueError, match="Unknown experiment module"):
        resolve_experiment("no.such.experiment.module")


def test_builtin_experiment_helper_matches_scheme_form() -> None:
    assert builtin_experiment("rhlm") == resolve_experiment("neurogen:rhlm")


# --- path form -------------------------------------------------------------


def test_path_form_loads_from_the_file(tmp_path: Path) -> None:
    path = tmp_path / "inline_experiment.py"
    path.write_text(PROJECT_EXPERIMENT, encoding="utf-8")
    ref = resolve_experiment(str(path))
    assert ref.name == "inline_experiment"
    assert ref.source == path.resolve()
    assert ref.builtin is False
    assert ref.config_module is None


def test_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Experiment file not found"):
        resolve_experiment(str(tmp_path / "nope.py"))


# --- project forms ---------------------------------------------------------


def test_bare_name_resolves_in_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_project(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        ref = resolve_experiment("example", project=project)
    finally:
        sys.modules.pop("demo.experiments.example", None)
        sys.modules.pop("demo.experiments", None)
        sys.modules.pop("demo", None)
    assert ref.name == "example"
    assert ref.module == "demo.experiments.example"
    assert ref.source == tmp_path / "demo" / "experiments" / "example.py"
    assert ref.builtin is False
    # Inline config: nothing to override.
    assert ref.config_module is None
    assert ref.config_path is None


def test_bare_name_without_a_project_points_at_init() -> None:
    with pytest.raises(ValueError, match="neurogen init"):
        resolve_experiment("example", project=None)


def test_unknown_project_experiment_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_project(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ValueError, match="Unknown experiment"):
        resolve_experiment("missing", project=project)


# --- config module convention ----------------------------------------------


def test_config_module_name_for_builtin() -> None:
    assert (
        config_module_name("neurogen.experiments.rhlm")
        == "neurogen.config.experiment_configs.rhlm"
    )


def test_config_module_name_for_project() -> None:
    assert config_module_name("demo.experiments.example") == "demo.config.example"


def test_config_module_name_for_artifact_is_none() -> None:
    assert config_module_name("neurogen.experiments._artifact.experiment") is None


def test_config_module_name_for_arbitrary_module_is_none() -> None:
    assert config_module_name("some.module") is None


# --- project config.toml experiment selection ------------------------------


def test_resolve_experiment_name_reads_the_project_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_project(tmp_path)
    (tmp_path / "config.toml").write_text(
        'experiment = "example"\n', encoding="utf-8"
    )
    assert resolve_experiment_name(None, project=project) == "example"


def test_resolve_experiment_name_cli_wins(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    (tmp_path / "config.toml").write_text(
        'experiment = "example"\n', encoding="utf-8"
    )
    assert resolve_experiment_name("other", project=project) == "other"


def test_resolve_experiment_name_without_a_selection_raises() -> None:
    with pytest.raises(ValueError, match="No experiment selected"):
        resolve_experiment_name(None, project=None)
