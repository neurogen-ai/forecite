"""The sweep-spec library for the tune app.

A project's sweep spec lives at ``<project_root>/<package>/config/tune.py``
and declares, per experiment, which base-config variables to sweep in one of
two forms:

- **dict of lists** (``{"_LR": [1e-3, 1e-4], ...}``): the grid is the
  cartesian product of the values, in declaration order.
- **list of dicts of lists** (``[{"_LR": [1e-3], "_N": [16, 32]}, ...]``):
  the grid is the concatenation of each dict's cartesian product, in list
  order. Use this to sweep different stages/regions of the space under one
  experiment without cross-multiplying between stages.

Validation is strict (AD4): a swept name must be a module-level assignment
in the experiment's base config, and its target must be a scalar literal.
Anything else — an unknown name, or a name bound to a constructed call such
as ``FAMILY_SPEC = FamilySpec(...)`` — raises ``ValueError`` at load time,
before anything launches.
"""

from __future__ import annotations

import ast
import importlib.util
from itertools import product
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from neurogen.project import Project

# A base config is a file path or its already-fetched source bytes. The tune
# app resolves remote sources to bytes; the path form stays for local callers.
ConfigInput = Path | str | bytes


def project_tune_path(project: Project) -> Path:
    """The project's sweep spec: ``<root>/<package>/config/tune.py``."""
    return project.root.joinpath(*project.package.split("."), "config", "tune.py")


def resolve_sweep_path(
    experiment: str, *, project: Project | None = None, spec_path: Path | None = None
) -> Path:
    """Resolve the sweep spec path for ``experiment``.

    An explicit ``spec_path`` wins. Otherwise the project's
    ``<package>/config/tune.py`` is used; a sweep without a project is an
    error because sweep plans are project-owned instance values.
    """
    if spec_path is not None:
        return spec_path
    if project is None:
        raise ValueError(
            f"No neurogen project found for tune experiment {experiment!r}. "
            "A sweep spec is project-owned: create "
            "<project>/<package>/config/tune.py or pass --project."
        )
    return project_tune_path(project)


@dataclass(frozen=True)
class SweepSpec:
    """A sweep plan for one experiment.

    Exactly one of ``variables`` (single dict-of-lists, cartesian) or
    ``stages`` (list of dicts-of-lists, concatenated cartesian products)
    is set.
    """

    experiment: str  # experiment module stem
    variables: dict[str, list[Any]] = field(default_factory=dict)  # single-grid form
    stages: tuple[dict[str, list[Any]], ...] | None = None  # staged form


def _load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ValueError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_sweep(
    experiment: str,
    *,
    project: Project | None = None,
    spec_path: Path | None = None,
) -> SweepSpec:
    """Load the sweep spec for ``experiment`` from the project's spec file."""
    path = resolve_sweep_path(experiment, project=project, spec_path=spec_path)
    if not path.is_file():
        raise ValueError(
            f"No tune sweep spec for experiment {experiment!r} at {path}. "
            "Create the project's <package>/config/tune.py with a SWEEPS mapping."
        )
    module = _load_module(path, "_owner_tune_spec")
    sweeps: dict[str, object] = getattr(module, "SWEEPS")
    if experiment not in sweeps:
        raise ValueError(f"no sweep declared for experiment {experiment!r} in {path}")
    entry = sweeps[experiment]
    if isinstance(entry, list):
        for i, stage in enumerate(entry):
            if not isinstance(stage, dict) or not all(
                isinstance(k, str) and isinstance(v, list) for k, v in stage.items()
            ):
                raise ValueError(
                    f"sweep entry for {experiment!r} in {path} mixes forms: "
                    f"element {i} is not a dict of name -> list of values"
                )
        return SweepSpec(experiment, stages=tuple(dict(s) for s in entry))
    return SweepSpec(experiment, dict(entry))


def _module_assignments(source: str) -> dict[str, ast.Assign | ast.AnnAssign]:
    """Module-level single-target assignments of the config source."""
    tree = ast.parse(source)
    assignments: dict[str, ast.Assign | ast.AnnAssign] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            assignments[node.targets[0].id] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            assignments[node.target.id] = node
    return assignments


def _is_scalar_literal(node: ast.expr) -> bool:
    """A scalar literal: ``1``, ``1.0``, ``"x"``, ``True``, ``None``, ``-1``."""
    if isinstance(node, ast.Constant):
        return True
    return isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) and isinstance(
        node.operand, ast.Constant
    )


def _read_config_source(source: ConfigInput) -> tuple[str, str]:
    """Return ``(text, label)`` for a path or already-fetched source bytes."""
    if isinstance(source, bytes):
        return source.decode("utf-8"), "<config source>"
    path = Path(source)
    return path.read_text(encoding="utf-8"), str(path)


def validate_sweep(spec: SweepSpec, *, base_config: ConfigInput) -> None:
    """Strict AD4 validation, raising ``ValueError`` before anything launches."""
    source, label = _read_config_source(base_config)
    assignments = _module_assignments(source)
    names = (
        [name for stage in spec.stages or () for name in stage]
        if spec.stages is not None
        else list(spec.variables)
    )
    for name in names:
        if name not in assignments:
            raise ValueError(
                f"sweep variable {name!r} is not a module-level assignment in {label}"
            )
        value = assignments[name].value
        if value is None or not _is_scalar_literal(value):
            raise ValueError(
                f"sweep variable {name!r} in {label} is not a scalar literal "
                "(constructed calls and computed expressions cannot be swept)"
            )


def grid(spec: SweepSpec) -> list[dict[str, Any]]:
    """The override combinations, in sweep order.

    Staged form: the concatenation of each declared dict's cartesian
    product, in list order -- stages never cross-multiply. Single-grid
    form: the product of the swept values, in declaration order.
    """
    if spec.stages is not None:
        combos: list[dict[str, Any]] = []
        for stage in spec.stages:
            names = list(stage)
            combos.extend(
                dict(zip(names, combo)) for combo in product(*(stage[n] for n in names))
            )
        return combos
    names = list(spec.variables)
    return [dict(zip(names, combo)) for combo in product(*(spec.variables[n] for n in names))]


def combination_name(overrides: dict[str, Any]) -> str:
    """``{"lr": 1e-3, "bs": 32}`` -> ``lr=0.001-bs=32``."""
    return "-".join(f"{name}={_format_value(value)}" for name, value in overrides.items())


def _format_value(value: Any) -> str:
    if isinstance(value, str):
        return repr(value)
    return str(value)


def render_config(
    experiment: str, overrides: dict[str, Any], *, base_config: ConfigInput
) -> bytes:
    """Splice the swept assignments into the base config text.

    Every non-swept line of the base config is inherited unchanged (the AD4
    identity clause); only the swept assignment segments differ.
    """
    source, label = _read_config_source(base_config)
    assignments = _module_assignments(source)
    lines = source.splitlines(keepends=True)
    for name, value in overrides.items():
        if name not in assignments:
            raise ValueError(
                f"sweep variable {name!r} is not a module-level assignment in {label}"
            )
        node = assignments[name]
        v = node.value
        assert v is not None
        if v.end_lineno is None or v.end_lineno != v.lineno:
            raise ValueError(
                f"cannot splice multi-line assignment {name!r} in {label}"
            )
        line = lines[v.lineno - 1]
        lines[v.lineno - 1] = line[: v.col_offset] + _format_value(value) + line[v.end_col_offset :]
    return "".join(lines).encode("utf-8")
