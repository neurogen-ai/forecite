"""Shipped experiment configs, experiment resolution, and source splits.

Three behaviours live together because a builtin experiment only exists as the
pair of an experiments module and its shipped config file:

- the config package next to ``neurogen.config.loader`` is shipped and wired
  into every builtin experiment module (``import *``), and is never itself a
  selectable experiment;
- every accepted ``-e`` form resolves to one
  :class:`~neurogen.config.loader.ExperimentRef`, and the ``config_module``
  identity is identical for every spelling of the same experiment (section
  7.5), because train/eval/tune key the ``config_override`` seam on it;
- every builtin ``build`` asks the source resolver for an explicit ``train``
  and ``val`` dataset, never an implicit split.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from neurogen.config.env import Env
from neurogen.config.loader import (
    available_experiments,
    builtin_experiment,
    config_module_name,
    resolve_experiment,
    resolve_experiment_name,
)
from neurogen.experiments import rhae, rhae_gen_base, rhlm
from neurogen.project import Project, load_project

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = REPO_ROOT / "src" / "neurogen" / "experiments"
CONFIG_DIR = REPO_ROOT / "src" / "neurogen" / "config" / "experiment_configs"

EXPERIMENT_STEMS = sorted(
    p.stem for p in EXPERIMENTS_DIR.glob("*.py") if p.name != "__init__.py"
)


# --- shipped config files --------------------------------------------------


class TestShippedConfigFiles:
    def test_available_experiments_lists_only_experiment_modules(self) -> None:
        assert sorted(available_experiments()) == EXPERIMENT_STEMS

    def test_every_config_file_belongs_to_a_builtin_experiment(self) -> None:
        config_stems = {
            p.stem for p in CONFIG_DIR.glob("*.py") if p.name != "__init__.py"
        }
        assert config_stems, "shipped config files must be present"
        assert config_stems == set(EXPERIMENT_STEMS)

    @pytest.mark.parametrize("stem", EXPERIMENT_STEMS)
    def test_config_file_is_never_the_selectable_experiment(self, stem: str) -> None:
        """The loader scans ``experiments/`` only; the config package shares
        every file stem by convention but is never an experiment source."""
        ref = resolve_experiment(f"neurogen:{stem}")
        assert ref.source == EXPERIMENTS_DIR / f"{stem}.py"
        assert ref.config_path == CONFIG_DIR / f"{stem}.py"

    @pytest.mark.parametrize("stem", EXPERIMENT_STEMS)
    def test_every_experiment_module_imports_and_exposes_name(self, stem: str) -> None:
        module = importlib.import_module(f"neurogen.experiments.{stem}")
        assert isinstance(module.experiment_name, str) and module.experiment_name

    @pytest.mark.parametrize("stem", EXPERIMENT_STEMS)
    def test_builtin_config_owns_the_experiment_name(self, stem: str) -> None:
        """The experiment imports its MLflow name from the config, so an
        override can redirect runs without editing the experiment module."""
        module = importlib.import_module(f"neurogen.experiments.{stem}")
        cfg = importlib.import_module(f"neurogen.config.experiment_configs.{stem}")
        assert cfg.experiment_name == module.experiment_name

    @pytest.mark.parametrize(
        ("stem", "constant"),
        [
            pytest.param("rhae", "PAD_TOKEN_ID", id="rhae"),
            pytest.param("rhae_gen_base", "PAD_TOKEN_ID", id="rhae-gen-base"),
            pytest.param("rhlm", "VOCAB_SIZE", id="rhlm"),
        ],
    )
    def test_module_constant_comes_from_config_file(
        self, stem: str, constant: str
    ) -> None:
        """The experiment module's constant is the config file's value, not a
        local copy."""
        module = importlib.import_module(f"neurogen.experiments.{stem}")
        cfg = importlib.import_module(f"neurogen.config.experiment_configs.{stem}")
        assert getattr(module, constant) == getattr(cfg, constant)


# --- builtin and path forms ------------------------------------------------


class TestBuiltinResolution:
    def test_builtin_scheme_resolves(self) -> None:
        ref = resolve_experiment("neurogen:rhae")
        assert ref.name == "rhae"
        assert ref.module == "neurogen.experiments.rhae"
        assert ref.builtin is True
        assert ref.config_module == "neurogen.config.experiment_configs.rhae"
        assert ref.source.name == "rhae.py"
        assert ref.config_path is not None and ref.config_path.name == "rhae.py"

    def test_builtin_dotted_module_resolves_to_the_same_identity(self) -> None:
        by_scheme = resolve_experiment("neurogen:rhae")
        by_module = resolve_experiment("neurogen.experiments.rhae")
        assert by_module.name == by_scheme.name
        assert by_module.config_module == by_scheme.config_module
        assert by_module.source == by_scheme.source
        assert by_module.config_path == by_scheme.config_path

    def test_builtin_experiment_helper_matches_scheme_form(self) -> None:
        assert builtin_experiment("rhlm") == resolve_experiment("neurogen:rhlm")


class TestResolutionFailures:
    @pytest.mark.parametrize(
        ("spec", "message"),
        [
            pytest.param(
                "neurogen:does-not-exist", "Unknown builtin experiment", id="builtin"
            ),
            pytest.param("plugin:rhae", "Unknown experiment scheme", id="scheme"),
            pytest.param(
                "no.such.experiment.module", "Unknown experiment module", id="module"
            ),
        ],
    )
    def test_bad_builtin_spec_raises(self, spec: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            resolve_experiment(spec)

    def test_missing_path_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Experiment file not found"):
            resolve_experiment(str(tmp_path / "nope.py"))


class TestPathForm:
    def test_path_form_loads_from_the_file(self, tmp_path: Path) -> None:
        path = tmp_path / "inline_experiment.py"
        path.write_text(INLINE_EXPERIMENT, encoding="utf-8")
        ref = resolve_experiment(str(path))
        assert ref.name == "inline_experiment"
        assert ref.source == path.resolve()
        assert ref.builtin is False
        assert ref.config_module is None


# --- project forms ---------------------------------------------------------

MARKER = '[project]\npackage = "demo"\nexperiments = "demo.experiments"\n'
INLINE_EXPERIMENT = '''\
"""A project experiment with inline config (no config module)."""

experiment_name = "demo-example"


def build(runtime, env):
    raise NotImplementedError
'''


@pytest.fixture(autouse=True)
def _purge_demo_modules() -> None:
    """Resolving a project experiment imports its package; drop it after."""
    yield
    for name in list(sys.modules):
        if name == "demo" or name.startswith("demo."):
            sys.modules.pop(name, None)


def _make_project(tmp_path: Path) -> Project:
    (tmp_path / "neurogen.toml").write_text(MARKER, encoding="utf-8")
    experiments = tmp_path / "demo" / "experiments"
    experiments.mkdir(parents=True)
    (tmp_path / "demo" / "__init__.py").write_text("", encoding="utf-8")
    (experiments / "__init__.py").write_text("", encoding="utf-8")
    (experiments / "example.py").write_text(INLINE_EXPERIMENT, encoding="utf-8")
    return load_project(tmp_path)


class TestProjectResolution:
    def test_bare_name_resolves_in_the_project(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _make_project(tmp_path)
        monkeypatch.syspath_prepend(str(tmp_path))
        ref = resolve_experiment("example", project=project)
        assert ref.name == "example"
        assert ref.module == "demo.experiments.example"
        assert ref.source == tmp_path / "demo" / "experiments" / "example.py"
        assert ref.builtin is False
        # Inline config: nothing to override.
        assert ref.config_module is None
        assert ref.config_path is None

    def test_bare_name_without_a_project_points_at_init(self) -> None:
        with pytest.raises(ValueError, match="neurogen init"):
            resolve_experiment("example", project=None)

    def test_unknown_project_experiment_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _make_project(tmp_path)
        monkeypatch.syspath_prepend(str(tmp_path))
        with pytest.raises(ValueError, match="Unknown experiment"):
            resolve_experiment("missing", project=project)


class TestExperimentNameSelection:
    def test_resolve_experiment_name_reads_the_project_config(
        self, tmp_path: Path
    ) -> None:
        project = _make_project(tmp_path)
        (tmp_path / "config.toml").write_text(
            'experiment = "example"\n', encoding="utf-8"
        )
        assert resolve_experiment_name(None, project=project) == "example"

    def test_resolve_experiment_name_cli_wins(self, tmp_path: Path) -> None:
        project = _make_project(tmp_path)
        (tmp_path / "config.toml").write_text(
            'experiment = "example"\n', encoding="utf-8"
        )
        assert resolve_experiment_name("other", project=project) == "other"

    def test_resolve_experiment_name_without_a_selection_raises(self) -> None:
        with pytest.raises(ValueError, match="No experiment selected"):
            resolve_experiment_name(None, project=None)


# --- config module convention ----------------------------------------------


class TestConfigModuleConvention:
    @pytest.mark.parametrize(
        ("experiment_module", "expected"),
        [
            pytest.param(
                "neurogen.experiments.rhlm",
                "neurogen.config.experiment_configs.rhlm",
                id="builtin",
            ),
            pytest.param(
                "demo.experiments.example", "demo.config.example", id="project"
            ),
            pytest.param(
                "neurogen.experiments._artifact.experiment", None, id="artifact"
            ),
            pytest.param("some.module", None, id="unrelated"),
        ],
    )
    def test_config_module_name(
        self, experiment_module: str, expected: str | None
    ) -> None:
        assert config_module_name(experiment_module) == expected


# --- builtin experiments request explicit train/val sources ----------------


class _FakeDataset:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.config = kwargs.get("config")

    def __len__(self) -> int:
        return 10


class _FakeSampler:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def __len__(self) -> int:
        return 10


class _FakeStrategy:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def set_batch_size(self, size: int) -> None:
        pass


class TestBuiltinSourceSplits:
    @pytest.mark.parametrize(
        ("experiment", "model_name", "strategy_name", "has_param_counts"),
        [
            pytest.param(rhae, "RHAE", "TextSequenceStrategy", True, id="rhae"),
            pytest.param(rhlm, "RH_LM", "TextSequenceStrategy", False, id="rhlm"),
            pytest.param(
                rhae_gen_base,
                "RHAEGenBase",
                "TextSequenceStrategy",
                True,
                id="rhae-gen-base",
            ),
        ],
    )
    def test_build_resolves_train_and_val_sources(
        self,
        experiment: object,
        model_name: str,
        strategy_name: str,
        has_param_counts: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls: list[tuple[str, str | None]] = []
        sources: list[object] = []

        def fake_resolver(loc: str, env: Env, **kwargs: object) -> object:
            calls.append((loc, kwargs.get("dataset")))
            source = object()
            sources.append(source)
            return source

        monkeypatch.setattr(experiment, "resolve_dataset_source", fake_resolver)
        monkeypatch.setattr(experiment, "TextSequenceDataset", _FakeDataset)
        monkeypatch.setattr(experiment, "RandomSampler", _FakeSampler)
        monkeypatch.setattr(experiment, "DataLoader", _FakeSampler)
        monkeypatch.setattr(experiment, "StrategyConfig", lambda **kwargs: kwargs)
        monkeypatch.setattr(experiment, strategy_name, _FakeStrategy)
        monkeypatch.setattr(experiment, "resolve_batch_size", lambda **kwargs: 2)
        monkeypatch.setattr(experiment, "_build_checkpoints", lambda *args: object())
        monkeypatch.setattr(experiment, "Experiment", lambda **kwargs: kwargs)
        monkeypatch.setattr(
            experiment, "SequenceCrossEntropyLoss", lambda **kwargs: object()
        )
        monkeypatch.setattr(
            experiment, "TextAutoencoderTracker", lambda **kwargs: object()
        )
        monkeypatch.setattr(experiment, model_name, lambda **kwargs: object())
        if has_param_counts:
            monkeypatch.setattr(
                experiment, "print_param_counts", lambda *args, **kwargs: {}
            )

        env = Env(
            tracking_uri="sqlite:///mlflow.db",
            artifact_uri="mlflow://",
            source={
                "default": "local",
                "local": {"base_dir": "/tmp/data"},
            },
        )
        experiment.build(
            SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32),
            env,
        )

        assert calls == [
            (experiment.base_dataset_kwargs["loc"], "train"),
            (experiment.base_dataset_kwargs["loc"], "val"),
        ]
        assert len(sources) == 2
