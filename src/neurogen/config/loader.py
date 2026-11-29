"""Experiment module loading and name resolution.

Builtin experiments resolve from the installed package (``neurogen.experiments``);
user experiments resolve from the project root (plans/releases/archive/0.1.md
section 7). ``ExperimentRef`` is the one resolution result every caller shares,
so the train/eval/tune ``config_override`` seam keys the same stable module
name for a given input.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from neurogen.project import Project, project_config_path

from .env import Env

if TYPE_CHECKING:
    from .experiment import Experiment
    from .runtime import RunContext


# Builtin experiments live at the package root (``neurogen.experiments``);
# configs stay beside this module (``neurogen.config.experiment_configs``).
# Both are module-relative so loading works from an installed wheel, not just
# the source checkout.
_EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent / "experiments"
_EXPERIMENT_CONFIGS_DIR = Path(__file__).with_name("experiment_configs")

_BUILTIN_EXPERIMENTS_MODULE = "neurogen.experiments"
_BUILTIN_CONFIGS_MODULE = "neurogen.config.experiment_configs"
_ARTIFACT_PREFIX = f"{_BUILTIN_EXPERIMENTS_MODULE}._artifact."


@dataclass(frozen=True)
class ExperimentRef:
    """A resolved experiment: stem, module, source file and config module.

    ``name`` is the experiment stem used for run naming and cache manifests;
    ``module`` is the dotted module the experiment imports as;
    ``source`` is the file the pipeline ships as ``experiment.py``;
    ``config_module`` is the ``sys.modules`` key the ``config_override`` seam
    pins (``None`` for an inline-config experiment); ``config_path`` is the
    config file's path when it can be read client-side.
    """

    name: str
    module: str
    source: Path
    config_module: str | None
    config_path: Path | None
    builtin: bool


def available_experiments() -> list[str]:
    """Return the stem names of all builtin experiment modules."""
    return [
        p.stem
        for p in _EXPERIMENTS_DIR.glob("*.py")
        if p.name != "__init__.py"
    ]


def builtin_experiment(name: str) -> ExperimentRef:
    """Resolve a builtin experiment stem to its reference."""
    if name not in available_experiments():
        raise ValueError(
            f"Unknown builtin experiment {name!r}. Available: "
            f"{available_experiments()}"
        )
    return ExperimentRef(
        name=name,
        module=f"{_BUILTIN_EXPERIMENTS_MODULE}.{name}",
        source=_EXPERIMENTS_DIR / f"{name}.py",
        config_module=f"{_BUILTIN_CONFIGS_MODULE}.{name}",
        config_path=_EXPERIMENT_CONFIGS_DIR / f"{name}.py",
        builtin=True,
    )


def config_module_name(experiment_module: str) -> str | None:
    """The instance-config module an experiment imports, by convention.

    A builtin ``neurogen.experiments.<stem>`` imports the shipped config
    package. A project ``<pkg>.experiments.<name>`` imports ``<pkg>.config.<name>``.
    An experiment loaded from a bare file has no derivable config module.
    """
    if experiment_module.startswith(_ARTIFACT_PREFIX):
        return None
    prefix = f"{_BUILTIN_EXPERIMENTS_MODULE}."
    if experiment_module.startswith(prefix):
        stem = experiment_module[len(prefix):]
        return f"{_BUILTIN_CONFIGS_MODULE}.{stem}"
    package, sep, name = experiment_module.rpartition(".experiments.")
    if sep and package:
        return f"{package}.config.{name}"
    return None


def _config_path(config_module: str | None) -> Path | None:
    """Locate a config module's source file without executing it."""
    if config_module is None:
        return None
    if config_module.startswith(f"{_BUILTIN_CONFIGS_MODULE}."):
        stem = config_module[len(_BUILTIN_CONFIGS_MODULE) + 1:]
        return _EXPERIMENT_CONFIGS_DIR / f"{stem}.py"
    try:
        spec = importlib.util.find_spec(config_module)
    except (ImportError, AttributeError, ValueError):
        return None
    origin = getattr(spec, "origin", None)
    return Path(origin) if origin else None


def _resolve_config_module(
    config_module: str | None,
) -> tuple[str | None, Path | None]:
    """Pair a config module name with its file, or ``(None, None)``.

    A convention-derived name with no file on disk means the experiment has
    inline config: there is nothing for the ``config_override`` seam to pin,
    so the reference reports no config module rather than a phantom name.
    """
    path = _config_path(config_module)
    if config_module is None or path is None:
        return None, None
    return config_module, path


def _module_source(module_name: str) -> Path:
    """The ``.py`` file behind an importable module."""
    module = importlib.import_module(module_name)
    file = getattr(module, "__file__", None)
    if file is None:
        raise ValueError(
            f"Experiment module {module_name!r} has no source file; load it "
            "with a path (``-e path/to/experiment.py``) instead"
        )
    return Path(file)


def resolve_experiment(
    spec: str,
    *,
    project: Project | None = None,
) -> ExperimentRef:
    """Resolve an ``-e``/``--experiment`` value to an :class:`ExperimentRef`.

    Accepted forms (section 7.5):

    - ``neurogen:name`` — a builtin experiment, needs no project.
    - ``pkg.mod.name`` — import that dotted module.
    - ``path/to/file.py`` — load from the file path.
    - ``name`` — ``<project_package>.experiments.name`` in the resolved project.
    """
    if spec.endswith(".py") or Path(spec).is_file():
        path = Path(spec).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Experiment file not found: {path}")
        stem = path.stem
        return ExperimentRef(
            name=stem,
            module=f"{_ARTIFACT_PREFIX}{stem}",
            source=path,
            config_module=None,
            config_path=None,
            builtin=False,
        )

    scheme, sep, rest = spec.partition(":")
    if sep:
        if scheme != "neurogen":
            raise ValueError(
                f"Unknown experiment scheme {scheme!r} in {spec!r}; the only "
                "builtin scheme is 'neurogen'"
            )
        return builtin_experiment(rest)

    if "." in spec:
        try:
            source = _module_source(spec)
        except ModuleNotFoundError as exc:
            raise ValueError(f"Unknown experiment module {spec!r}: {exc}") from exc
        config_module, config_path = _resolve_config_module(config_module_name(spec))
        return ExperimentRef(
            name=spec.rsplit(".", 1)[-1],
            module=spec,
            source=source,
            config_module=config_module,
            config_path=config_path,
            builtin=spec.startswith(f"{_BUILTIN_EXPERIMENTS_MODULE}."),
        )

    if project is None:
        raise ValueError(
            f"No neurogen project found for experiment {spec!r}. Run "
            "`neurogen init` to create one, or name a builtin as "
            f"`neurogen:{spec}`. Available builtins: {available_experiments()}"
        )
    module_name = f"{project.experiments}.{spec}"
    try:
        source = _module_source(module_name)
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"Unknown experiment {spec!r} in project {project.package!r} "
            f"({module_name}): {exc}"
        ) from exc
    config_module, config_path = _resolve_config_module(
        config_module_name(module_name)
    )
    return ExperimentRef(
        name=spec,
        module=module_name,
        source=source,
        config_module=config_module,
        config_path=config_path,
        builtin=False,
    )


def _toml_experiment(project: Project | None = None) -> str | None:
    path = project_config_path(project)
    if path is None:
        return None
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
        return data.get("experiment")
    except Exception:
        return None


def resolve_experiment_name(
    cli: str | None = None, *, project: Project | None = None
) -> str:
    """Resolve experiment name: CLI > project config.toml > hard crash."""
    if cli:
        return cli
    toml = _toml_experiment(project)
    if toml:
        return toml
    raise ValueError(
        "No experiment selected. Use --experiment/-e or set 'experiment' in "
        f"the project config.toml. Available builtins: {available_experiments()}"
    )


def experiment_config_path(name: str) -> Path:
    """Return the instance config path for an experiment module stem."""
    return _EXPERIMENT_CONFIGS_DIR / f"{name}.py"


def _read_config_file(path: Path, name: str) -> bytes:
    if not path.is_file():
        raise ValueError(
            f"No instance config for experiment {name!r} at {path}. "
            "Every experiment imports its config module; create the file next "
            "to the experiment module."
        )
    return path.read_bytes()


def read_experiment_config(name: str) -> bytes:
    """Return the builtin instance config bytes for an experiment module stem.

    Every builtin experiment module imports
    ``neurogen.config.experiment_configs.<stem>``, so a missing file cannot
    build. The trigger reads these bytes and ships them in the job payload, so
    a run can override the baked public default without rebuilding the image.
    """
    return _read_config_file(experiment_config_path(name), name)


def read_config_bytes(ref: ExperimentRef) -> bytes | None:
    """Instance-config bytes for ``ref``; ``None`` for an inline-config experiment.

    Raises :class:`ValueError` when ``ref`` names a config module whose file
    is missing, mirroring :func:`read_experiment_config`.
    """
    if ref.config_path is None:
        return None
    return _read_config_file(ref.config_path, ref.name)


def experiment_ref_from_ctx(obj: object, override: str | None = None) -> ExperimentRef:
    """Resolve the experiment for a subcommand.

    ``override`` is the subcommand's own ``-e`` when given; otherwise the root
    callback's resolved spec is used. Raises :class:`ValueError` when neither
    names an experiment, so the caller can surface a CLI error.
    """
    project = obj.get("project") if isinstance(obj, dict) else None
    spec = override
    if spec is None and isinstance(obj, dict):
        spec = obj.get("experiment_spec")
        if spec is None and obj.get("experiment_name"):
            # A subcommand invoked with a bare ``obj={"experiment_name": ...}``
            # (tests, or a caller that skipped the root callback) names a
            # builtin stem.
            return builtin_experiment(obj["experiment_name"])
    if spec is None:
        raise ValueError(
            "No experiment selected. Use --experiment/-e or set 'experiment' "
            "in the project config.toml"
        )
    return resolve_experiment(spec, project=project)


def experiment_ref(obj: object) -> ExperimentRef | None:
    """The resolved experiment carried on a Typer root ``ctx.obj``.

    Falls back to a builtin stem when only ``experiment_name`` is present, so
    subcommand tests that construct ``obj={"experiment_name": ...}`` keep
    working.
    """
    if not isinstance(obj, dict):
        return None
    ref = obj.get("experiment")
    if isinstance(ref, ExperimentRef):
        return ref
    name = obj.get("experiment_name")
    if isinstance(name, str) and name:
        return builtin_experiment(name)
    return None


def _declared_experiment_name(source: str, subject: str) -> str:
    """Parse the module-level string ``experiment_name`` from source text."""
    import ast

    tree = ast.parse(source)
    for node in tree.body:
        target = None
        value = None
        if isinstance(node, ast.Assign):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target, value = node.target, node.value
        if (
            target is not None
            and target.id == "experiment_name"
            and isinstance(value, ast.Constant)
            and isinstance(value.value, str)
        ):
            return value.value
    raise ValueError(
        f"{subject} must declare a module-level string 'experiment_name'"
    )


def read_experiment_name(name: str) -> str:
    """Return a builtin experiment's ``experiment_name`` without building.

    Parses the module AST so runtime wrappers can create the MLflow run
    client-side (plan 2.0 P6) before the experiment object graph exists. Only
    a plain string assignment at module level counts; anything else raises.
    """
    module_path = _EXPERIMENTS_DIR / f"{name}.py"
    if not module_path.exists():
        raise ValueError(
            f"Unknown experiment {name!r}. Available: {available_experiments()}"
        )
    return _declared_experiment_name(
        module_path.read_text(), f"Experiment {name!r}"
    )


def read_experiment_name_from_source(source: bytes) -> str:
    """Return the declared ``experiment_name`` from experiment source bytes.

    Works for builtin and project experiments alike, since the train job
    always carries the resolved experiment file's bytes.
    """
    return _declared_experiment_name(
        source.decode("utf-8"), "Experiment file"
    )


def _load_module_from_path(module_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    # Register during exec (standard importlib pattern) so introspection by
    # module name works while the module runs, e.g. the train pipeline's
    # module-constants harvest for a freshly loaded experiment file.
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def _validate_and_build(
    module: Any,
    subject: str,
    build_desc: str,
    runtime: RunContext,
    env: Env,
) -> Experiment[Any]:
    """Shared validate-and-build block behind both load paths.

    ``subject`` names the experiment in error messages (``"Experiment 'name'"``
    vs ``"Experiment file"``); ``build_desc`` is ``".build()"`` or
    ``" build()"`` matching each path's existing wording. Future shared contract
    steps belong here, not in the callers (seed application already lives here).
    """
    experiment_name = getattr(module, "experiment_name", None)
    seed = getattr(module, "seed", None)
    build = getattr(module, "build", None)

    if not isinstance(experiment_name, str):
        raise ValueError(f"{subject} must declare a string 'experiment_name'")
    if seed is not None and not isinstance(seed, int):
        raise ValueError(f"{subject} must declare an int or None 'seed'")
    if not callable(build):
        raise ValueError(
            f"{subject} must define a callable 'build(runtime, env)'"
        )

    if seed is not None:
        # Body imports keep the loader torch-free on the CLI import path
        # (docs/design/lazy-import-boundary.md); seeding needs the heavies.
        import numpy as np
        import torch

        # torch stubs type manual_seed loosely in this torch build; the call is
        # still the documented way to seed the global generator.
        torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]
        np.random.seed(seed)

    experiment = build(runtime, env)
    from .experiment import Experiment

    if not isinstance(experiment, Experiment):
        raise ValueError(f"{subject}{build_desc} must return an Experiment instance")
    if experiment.seed != seed:
        raise ValueError(
            f"{subject} declared seed {seed!r} but build() returned seed"
            f" {experiment.seed!r}; a module declaring a seed must copy it onto"
            " the Experiment"
        )
    return experiment


def load_experiment(
    name: str,
    runtime: RunContext,
    *,
    env: Env,
) -> Experiment[Any]:
    """Import an experiment module and call its ``build`` entry point."""
    module_path = _EXPERIMENTS_DIR / f"{name}.py"
    if not module_path.exists():
        raise ValueError(
            f"Unknown experiment {name!r}. Available: {available_experiments()}"
        )

    module = _load_module_from_path(f"neurogen.experiments.{name}", module_path)

    return _validate_and_build(
        module, f"Experiment {name!r}", ".build()", runtime, env
    )


def load_experiment_from_path(
    path: Path,
    runtime: RunContext,
    *,
    env: Env,
) -> Experiment[Any]:
    """Load an experiment module from an arbitrary path (used by eval's
    downloaded experiment-file artifact).
    """
    if not path.exists():
        raise FileNotFoundError(f"Experiment file not found: {path}")

    module_name = f"neurogen.experiments._artifact.{path.stem}"
    module = _load_module_from_path(module_name, path)

    return _validate_and_build(module, "Experiment file", " build()", runtime, env)
