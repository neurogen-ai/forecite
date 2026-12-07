"""``neurogen init`` scaffolding (plan section 7.1).

Pins the generated tree, the manifest contents, the example gate, the
``.gitignore`` merge contract (never overwrite; append a marked block), and
that the generated package and examples are syntactically valid and
importable.
"""

from __future__ import annotations

import importlib
import sys
import tomllib
from pathlib import Path

import pytest
from typer.testing import CliRunner

import neurogen.cli as main
from neurogen.project import find_project

runner = CliRunner()

#: Written for every project, examples or not.
ALWAYS_FILES = {
    "neurogen.toml",
    "pyproject.toml",
    "config.toml",
    ".gitignore",
    "README.md",
    "demo/__init__.py",
    "demo/config/__init__.py",
    "demo/config/tune.py",
    "demo/experiments/__init__.py",
    "demo/models/__init__.py",
    "demo/datasets/__init__.py",
    "demo/strategies/__init__.py",
}

#: Added on top of ``ALWAYS_FILES`` unless ``--no-examples`` is passed.
EXAMPLE_FILES = {
    "demo/config/builtin_example.py",
    "demo/config/local_example.py",
    "demo/experiments/builtin_example.py",
    "demo/experiments/local_example.py",
    "demo/datasets/my_text_scalar_dataset.py",
    "demo/models/my_transformer_class.py",
    "demo/strategies/my_classification_strategy.py",
    "data/example/data.parquet",
}

EXPECTED_FILES = ALWAYS_FILES | EXAMPLE_FILES


def _init(
    tmp_path: Path,
    *args: str,
    monkeypatch: pytest.MonkeyPatch,
    input: str | None = None,
):
    monkeypatch.chdir(tmp_path)
    return runner.invoke(main.app, ["init", *args], input=input)


def _written(root: Path) -> set[str]:
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_init_creates_the_full_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _init(tmp_path, "demo", monkeypatch=monkeypatch)
    assert result.exit_code == 0, result.output
    assert _written(tmp_path / "demo") == EXPECTED_FILES


def test_no_examples_writes_only_the_package_inits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _init(tmp_path, "demo", "--no-examples", monkeypatch=monkeypatch)
    assert result.exit_code == 0, result.output
    assert _written(tmp_path / "demo") == ALWAYS_FILES


def test_init_manifest_declares_the_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    marker = (root / "neurogen.toml").read_text(encoding="utf-8")
    assert 'package = "demo"' in marker
    assert 'experiments = "demo.experiments"' in marker
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "[tool.neurogen]" in pyproject
    assert 'package = "demo"' in pyproject


def test_generated_config_declares_modal_runtime_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``config.toml`` carries the 0.10.0 Modal app and torch inputs."""
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    data = tomllib.loads(
        (tmp_path / "demo" / "config.toml").read_text(encoding="utf-8")
    )
    assert data["env"]["artifact_uri"] == "mlflow://"
    modal = data["runtime"]["modal"]
    assert modal["app_name"] == "demo"
    assert modal["torch_version"] == "2.6.0+cu124"
    assert modal["torch_index_url"] == "https://download.pytorch.org/whl/cu124"
    assert modal["gpu"]["default"] == "L4"
    # The project marker and machine config remain separate files.
    assert (tmp_path / "demo" / "neurogen.toml").is_file()
    assert (tmp_path / "demo" / "config.toml").is_file()


def test_current_directory_config_uses_the_sanitised_package_as_app_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "my-proj"
    root.mkdir()
    result = _init(root, monkeypatch=monkeypatch)
    assert result.exit_code == 0, result.output
    data = tomllib.loads((root / "config.toml").read_text(encoding="utf-8"))
    assert data["runtime"]["modal"]["app_name"] == "my_proj"


def test_init_without_name_initialises_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _init(tmp_path, monkeypatch=monkeypatch)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "neurogen.toml").is_file()
    package = tmp_path / tmp_path.name
    assert (package / "experiments" / "builtin_example.py").is_file()


def test_generated_project_is_discoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    project = find_project(tmp_path / "demo" / "demo")
    assert project is not None
    assert project.root == (tmp_path / "demo").resolve()
    assert project.package == "demo"


def test_gitignore_covers_config_and_runtime_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Config instance modules are ignored; only the package marker remains."""
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    lines = (tmp_path / "demo" / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "demo/config/*.py" in lines
    assert "!demo/config/__init__.py" in lines
    for entry in (
        "mlflow.db*",
        "mlruns/",
        "artifacts/",
        "data/",
        ".temp/",
        "logs/",
        "dist/",
    ):
        assert entry in lines


def test_gitignore_warns_about_the_fresh_clone_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ignore block warns that instance configs are not in a fresh clone."""
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    gitignore = (tmp_path / "demo" / ".gitignore").read_text(encoding="utf-8")
    assert "fresh clone" in gitignore
    assert "data/example" in gitignore


def test_existing_gitignore_is_never_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / ".gitignore").write_text("my-secret/\n*.log\n", encoding="utf-8")

    result = _init(tmp_path, "demo", monkeypatch=monkeypatch, input="y\n")

    assert result.exit_code == 0, result.output
    gitignore = (root / ".gitignore").read_text(encoding="utf-8")
    assert gitignore.startswith("my-secret/\n*.log\n")
    assert "demo/config/*.py" in gitignore
    assert gitignore.count("neurogen defaults (written") == 1


def test_gitignore_append_can_be_declined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / ".gitignore").write_text("my-secret/\n", encoding="utf-8")

    result = _init(tmp_path, "demo", monkeypatch=monkeypatch, input="n\n")

    assert result.exit_code == 0, result.output
    assert (root / ".gitignore").read_text(encoding="utf-8") == "my-secret/\n"


def test_no_gitignore_skips_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _init(tmp_path, "demo", "--no-gitignore", monkeypatch=monkeypatch)
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "demo" / ".gitignore").exists()


def test_force_appends_gitignore_without_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / ".gitignore").write_text("my-secret/\n", encoding="utf-8")

    result = _init(tmp_path, "demo", "--force", monkeypatch=monkeypatch)

    assert result.exit_code == 0, result.output
    gitignore = (root / ".gitignore").read_text(encoding="utf-8")
    assert gitignore.startswith("my-secret/\n")
    assert "demo/config/*.py" in gitignore


def test_reinit_replaces_the_gitignore_block_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "demo"
    root.mkdir()
    (root / ".gitignore").write_text("my-secret/\n", encoding="utf-8")
    _init(tmp_path, "demo", "--force", monkeypatch=monkeypatch)

    _init(tmp_path, "demo", "--force", monkeypatch=monkeypatch)

    gitignore = (root / ".gitignore").read_text(encoding="utf-8")
    assert gitignore.count("neurogen defaults (written") == 1
    assert "my-secret/" in gitignore


def test_generated_examples_compile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    for path in (tmp_path / "demo").rglob("*.py"):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_generated_examples_match_canonical_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every generated example is the shipped template after substitution."""
    from importlib import resources

    from neurogen.apps import init as init_app

    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    for filename, destination in init_app._EXAMPLE_TEMPLATES:
        source = (
            resources.files("neurogen")
            .joinpath("examples", "classification", filename)
            .read_text(encoding="utf-8")
        )
        expected = source.replace("__PACKAGE__", "demo")
        target = root / destination.format(package="demo")
        assert target.read_text(encoding="utf-8") == expected


def test_builtin_example_imports_only_its_config_from_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The builtin-only experiment has one project import: its config."""
    import ast

    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    path = tmp_path / "demo" / "demo" / "experiments" / "builtin_example.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    project_imports = sorted(
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module is not None
        and node.module.startswith("demo")
    )
    assert project_imports == ["demo.config.builtin_example"]


def _clean_demo_modules() -> None:
    for name in list(sys.modules):
        if name == "demo" or name.startswith("demo."):
            sys.modules.pop(name, None)


def test_generated_package_imports_without_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    _clean_demo_modules()
    monkeypatch.syspath_prepend(str(root))
    try:
        package = importlib.import_module("demo")
        assert package.__file__.startswith(str(root))
        # The local example imports its copied model, dataset, and strategy.
        model = importlib.import_module("demo.models.my_transformer_class")
        dataset = importlib.import_module("demo.datasets.my_text_scalar_dataset")
        strategy = importlib.import_module(
            "demo.strategies.my_classification_strategy"
        )
        builtin_config = importlib.import_module("demo.config.builtin_example")
        local_config = importlib.import_module("demo.config.local_example")
        tune = importlib.import_module("demo.config.tune")
        assert isinstance(local_config.MODEL_CONFIG, model.MyModelConfig)
        assert hasattr(dataset, "MyTextScalarDataset")
        assert hasattr(strategy, "MyClassificationStrategy")
        assert builtin_config.EPOCHS == 1
        assert local_config.EPOCHS == 1
        assert builtin_config.MODEL_CONFIG.n_out == 1
        assert local_config.MODEL_CONFIG.n_out == 1
        assert tune.SWEEPS == {
            "builtin_example": {
                "BATCH_SIZE": [2, 4],
                "LR": [1e-3, 1e-4],
            }
        }
    finally:
        _clean_demo_modules()


def test_generated_tune_spec_validates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from neurogen.config.tune_spec import load_sweep, validate_sweep

    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    spec = load_sweep(
        "builtin_example", spec_path=root / "demo" / "config" / "tune.py"
    )
    validate_sweep(
        spec, base_config=root / "demo" / "config" / "builtin_example.py"
    )
    assert spec.variables == {"BATCH_SIZE": [2, 4], "LR": [1e-3, 1e-4]}


def test_generated_local_dataset_supports_inherited_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The local dataset keeps the base copy contract and distinct names."""
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    _clean_demo_modules()
    monkeypatch.syspath_prepend(str(root))
    try:
        from neurogen.data.sources import LocalDataSource

        importlib.import_module("demo")
        local_dataset = importlib.import_module(
            "demo.datasets.my_text_scalar_dataset"
        )
        source = LocalDataSource(base_dir=root / "data", name="example")

        train = local_dataset.MyTextScalarDataset.for_split(
            loc="example", split="train", source=source, max_len=8, pad_token_id=258
        )
        val = local_dataset.MyTextScalarDataset.for_split(
            loc="example", split="val", source=source, max_len=8, pad_token_id=258
        )

        assert train.config.name == "example_train"
        assert val.config.name == "example_val"
        # The inherited ``with_config``/``with_window`` copies must rebuild the
        # local class, which needs the copied constructor intact.
        assert type(train.with_config(pad=False)) is local_dataset.MyTextScalarDataset
        assert (
            type(train.with_window(t_start=None, t_end=None))
            is local_dataset.MyTextScalarDataset
        )
    finally:
        _clean_demo_modules()


def test_generated_local_dataset_threads_config_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The local dataset takes max_len/pad_token_id from the experiment config."""
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    _clean_demo_modules()
    monkeypatch.syspath_prepend(str(root))
    try:
        from neurogen.data.sources import LocalDataSource

        importlib.import_module("demo")
        local_dataset = importlib.import_module(
            "demo.datasets.my_text_scalar_dataset"
        )
        source = LocalDataSource(base_dir=root / "data", name="example")

        dataset = local_dataset.MyTextScalarDataset.for_split(
            loc="example", split="train", source=source, max_len=4, pad_token_id=7
        )

        assert dataset.config.max_len == 4
        assert dataset.config.pad_token_id == 7
        # No module-level copy of the values: the config is the one source.
        assert not hasattr(local_dataset, "MAX_LEN")
        assert not hasattr(local_dataset, "PAD_TOKEN_ID")
    finally:
        _clean_demo_modules()


def test_generated_classification_example_names_datasets_by_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    _clean_demo_modules()
    monkeypatch.syspath_prepend(str(root))
    try:
        importlib.import_module("demo")
        builtin = importlib.import_module("demo.experiments.builtin_example")
        local = importlib.import_module("demo.experiments.local_example")
        for experiment in (builtin, local):
            assert (
                experiment._dataset_config(split="train").name == "example_train"
            )
            assert experiment._dataset_config(split="val").name == "example_val"
    finally:
        _clean_demo_modules()


def test_generated_example_resolves_its_config_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    _clean_demo_modules()
    monkeypatch.syspath_prepend(str(root))
    try:
        from neurogen.config.loader import resolve_experiment

        project = find_project(root)
        assert project is not None
        ref = resolve_experiment("builtin_example", project=project)
        assert ref.config_module == "demo.config.builtin_example"
        assert ref.config_path == (
            root / "demo" / "config" / "builtin_example.py"
        )
    finally:
        _clean_demo_modules()


def test_second_init_without_force_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    marker = root / "neurogen.toml"
    marker.write_text("sentinel", encoding="utf-8")
    # Remove one file so a partial write would be visible if it happened.
    (root / "pyproject.toml").unlink()

    result = _init(tmp_path, "demo", monkeypatch=monkeypatch)
    assert result.exit_code != 0
    assert marker.read_text(encoding="utf-8") == "sentinel"
    assert not (root / "pyproject.toml").exists(), "no partial overwrite"


def test_force_overwrites_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    marker = root / "neurogen.toml"
    marker.write_text("sentinel", encoding="utf-8")

    result = _init(tmp_path, "demo", "--force", monkeypatch=monkeypatch)
    assert result.exit_code == 0, result.output
    assert "sentinel" not in marker.read_text(encoding="utf-8")
    assert 'package = "demo"' in marker.read_text(encoding="utf-8")


def test_init_sanitises_a_non_identifier_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _init(tmp_path, "my-proj", monkeypatch=monkeypatch)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "my-proj" / "my_proj" / "__init__.py").is_file()
    marker = (tmp_path / "my-proj" / "neurogen.toml").read_text(encoding="utf-8")
    assert 'package = "my_proj"' in marker
    gitignore = (tmp_path / "my-proj" / ".gitignore").read_text(encoding="utf-8")
    assert "my_proj/config/*.py" in gitignore


class _ScaffoldDataset:
    def __init__(self, config: object, source: object) -> None:
        self.config = config
        self.source = source

    def __len__(self) -> int:
        return 4


class _ScaffoldStrategy:
    def set_batch_size(self, size: int) -> None:
        pass


class _ScaffoldLoader:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass


@pytest.mark.parametrize(
    ("module_name", "dataset_attr", "model_attr", "strategy_attr"),
    [
        (
            "demo.experiments.builtin_example",
            "TextScalarDataset",
            "TransformerClass",
            "ClassificationStrategy",
        ),
        (
            "demo.experiments.local_example",
            "MyTextScalarDataset",
            "MyTransformerClass",
            "MyClassificationStrategy",
        ),
    ],
)
@pytest.mark.parametrize("loc", ["example", "s3://bucket/prefix"])
def test_generated_experiment_resolves_its_configured_dataset_loc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    dataset_attr: str,
    model_attr: str,
    strategy_attr: str,
    loc: str,
) -> None:
    """A generated experiment sends ``base_dataset_kwargs['loc']`` to the resolver."""
    from types import SimpleNamespace

    from neurogen.config.env import Env
    from neurogen.data.sources import LocalSourceHandler, S3SourceHandler

    _init(tmp_path, "demo", monkeypatch=monkeypatch)
    root = tmp_path / "demo"
    _clean_demo_modules()
    monkeypatch.syspath_prepend(str(root))
    try:
        importlib.import_module("demo")
        experiment = importlib.import_module(module_name)
        real_resolver = experiment.resolve_dataset_source
        calls: list[tuple[str, dict[str, object]]] = []

        def recording_resolver(
            requested: str, env: Env, **kwargs: object
        ) -> object:
            calls.append((requested, kwargs))
            return real_resolver(requested, env, **kwargs)

        monkeypatch.setattr(experiment, "resolve_dataset_source", recording_resolver)
        dataset_sources: list[object] = []

        def fake_dataset(config: object, source: object) -> _ScaffoldDataset:
            dataset_sources.append(source)
            return _ScaffoldDataset(config, source)

        monkeypatch.setattr(experiment, dataset_attr, fake_dataset)
        monkeypatch.setattr(experiment, model_attr, lambda *args, **kwargs: object())
        monkeypatch.setattr(
            experiment, "BinaryCrossEntropyLoss", lambda **kwargs: object()
        )
        monkeypatch.setattr(
            experiment, "BinaryClassificationTracker", lambda **kwargs: object()
        )
        monkeypatch.setattr(experiment, "StrategyConfig", lambda **kwargs: kwargs)
        monkeypatch.setattr(
            experiment, strategy_attr, lambda **kwargs: _ScaffoldStrategy()
        )
        monkeypatch.setattr(
            experiment, "resolve_batch_size", lambda **kwargs: 2
        )
        monkeypatch.setattr(experiment, "DataLoader", _ScaffoldLoader)
        monkeypatch.setattr(
            experiment, "_build_checkpoints", lambda env, name: object()
        )
        monkeypatch.setattr(experiment, "Experiment", lambda **kwargs: kwargs)
        experiment.base_dataset_kwargs["loc"] = loc
        env = Env(
            tracking_uri="sqlite:///mlflow.db",
            artifact_uri="mlflow://",
            source={
                "default": "local",
                "local": {"base_dir": str(root / "data")},
                "s3": {"endpoint_url": "https://objects.example.invalid"},
            },
        )

        experiment.build(SimpleNamespace(device="cpu"), env)

        assert calls == [
            (
                loc,
                {
                    "dataset": "train",
                    "max_workers": 4,
                    "retries": 3,
                    "disk_reserve": "10 GiB",
                },
            ),
            (
                loc,
                {
                    "dataset": "val",
                    "max_workers": 4,
                    "retries": 3,
                    "disk_reserve": "10 GiB",
                },
            ),
        ]
        assert experiment.STAGING_MAX_WORKERS == 4
        assert experiment.STAGING_RETRIES == 3
        assert experiment.STAGING_DISK_RESERVE == "10 GiB"
        assert len(dataset_sources) == 2
        if loc.startswith("s3://"):
            for source, dataset in zip(dataset_sources, ("train", "val")):
                assert isinstance(source, S3SourceHandler)
                assert source.loc == loc
                assert source.dataset == dataset
        else:
            # A bare name follows [source].default, which is local here.
            for source in dataset_sources:
                assert isinstance(source, LocalSourceHandler)
                assert source.resolve() == root / "data" / "example"
    finally:
        _clean_demo_modules()
