"""Experiment module loading and name resolution."""

from __future__ import annotations

import importlib.util
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from neurogen.utils.get_root_dir import get_root_dir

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
_CONFIG_TOML = get_root_dir(markers=("pyproject.toml",)) / "config" / "config.toml"


def available_experiments() -> list[str]:
    """Return the stem names of all experiment modules."""
    return [
        p.stem
        for p in _EXPERIMENTS_DIR.glob("*.py")
        if p.name != "__init__.py"
    ]


def _toml_experiment() -> str | None:
    try:
        with open(_CONFIG_TOML, "rb") as f:
            data = tomllib.load(f)
        return data.get("experiment")
    except Exception:
        return None


def resolve_experiment_name(cli: str | None = None) -> str:
    """Resolve experiment name: CLI > config.toml > hard crash with list."""
    if cli:
        return cli
    toml = _toml_experiment()
    if toml:
        return toml
    raise ValueError(
        "No experiment selected. Use --experiment/-e or set 'experiment' in "
        f"config/config.toml. Available: {available_experiments()}"
    )


def experiment_config_path(name: str) -> Path:
    """Return the instance config path for an experiment module stem."""
    return _EXPERIMENT_CONFIGS_DIR / f"{name}.py"


def read_experiment_config(name: str) -> bytes:
    """Return the instance config bytes for an experiment module stem.

    Every experiment module unconditionally imports
    ``neurogen.config.experiment_configs.<stem>``, so a missing file cannot build. The
    trigger reads these bytes and ships them in the job payload, so a run can
    override the baked public default without rebuilding the image.
    """
    path = experiment_config_path(name)
    if not path.is_file():
        raise ValueError(
            f"No instance config for experiment {name!r} at {path}. "
            "Every experiment imports neurogen.config.experiment_configs.<stem>; "
            "create the file next to the experiment module."
        )
    return path.read_bytes()


def read_experiment_name(name: str) -> str:
    """Return the module-level ``experiment_name`` string without building.

    Parses the module AST so runtime wrappers can create the MLflow run
    client-side (plan 2.0 P6) before the experiment object graph exists. Only
    a plain string assignment at module level counts; anything else raises.
    """
    import ast

    module_path = _EXPERIMENTS_DIR / f"{name}.py"
    if not module_path.exists():
        raise ValueError(
            f"Unknown experiment {name!r}. Available: {available_experiments()}"
        )
    tree = ast.parse(module_path.read_text())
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
        f"Experiment {name!r} must declare a module-level string "
        "'experiment_name'"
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
