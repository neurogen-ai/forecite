"""Rich listing of available preprocess ops.

This module is imported only from the eager ``--list-ops`` callback, so Rich
and op-class imports stay off the normal preprocess CLI startup path.
"""

from __future__ import annotations

import inspect
import types
from typing import TYPE_CHECKING, Any, Literal, Union, get_args, get_origin

from rich.console import Console
from rich.markup import escape
from rich.table import Table

if TYPE_CHECKING:
    from pydantic.fields import FieldInfo

    from neurogen.data.preprocess.ops import OpRegistry

__all__ = ["render_op_listing"]

_ORIGIN_LABELS = {"project": "Custom", "builtin": "Builtin"}
_STAGE_ORDER = ("dataset", "partition")


def _format_type(annotation: Any) -> str:
    """Render a field annotation as a compact CLI-friendly type."""
    if annotation is str:
        return "str"
    if annotation is int:
        return "int"
    if annotation is float:
        return "float"
    if annotation is bool:
        return "bool"
    if annotation is Any:
        return "any"

    origin = get_origin(annotation)
    if origin is Literal:
        return "|".join(str(arg) for arg in get_args(annotation))
    if origin in (Union, types.UnionType):
        args = get_args(annotation)
        members = [arg for arg in args if arg is not type(None)]
        rendered = "|".join(_format_type(arg) for arg in members)
        return f"{rendered}?" if len(members) != len(args) else rendered
    if origin in (tuple, list):
        args = get_args(annotation)
        inner = args[0] if args else Any
        return f"{_format_type(inner)}[]"
    if origin is dict or annotation is dict:
        return "object"
    return str(annotation).replace("typing.", "")


def _format_default(value: Any) -> str:
    """Render a config default compactly for the Args column."""
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    return repr(value)


def _format_field(name: str, field: FieldInfo) -> str:
    """One ``name: type`` entry, marking required fields or defaults."""
    type_name = _format_type(field.annotation)
    if name == "cols":
        if field.is_required():
            return f"cols: {type_name} (required; col=<name>[,<name>])"
        default = field.get_default(call_default_factory=True)
        return (
            f"cols: {type_name} = {_format_default(default)} "
            "(col=<name>[,<name>])"
        )
    if field.is_required():
        return f"{name}: {type_name} (required)"
    default = field.get_default(call_default_factory=True)
    return f"{name}: {type_name} = {_format_default(default)}"


def _format_args(config: type) -> str:
    fields = getattr(config, "model_fields", {})
    return "\n".join(
        _format_field(name, field) for name, field in fields.items()
    )


def _format_description(cls: type) -> str:
    doc = inspect.getdoc(cls)
    if not doc:
        return "No description"
    paragraph = doc.split("\n\n", 1)[0]
    text = " ".join(paragraph.split()).replace("`", "")
    return text or "No description"


def _group_rows(registry: OpRegistry) -> dict[tuple[str, str], list[tuple]]:
    """Load ops and bucket ``(origin, stage)`` into sorted ``(ref, class)`` rows."""
    groups: dict[tuple[str, str], list[tuple]] = {}
    for name in registry.names():
        ref = registry.resolve(name)
        cls = registry.load_class(ref)
        stage = getattr(cls, "stage", "partition")
        groups.setdefault((ref.origin, stage), []).append((name, ref, cls))
    return groups


def render_op_listing(
    registry: OpRegistry,
    *,
    console: Console | None = None,
) -> None:
    """Print one table per non-empty origin/stage group."""
    console = console if console is not None else Console()
    groups = _group_rows(registry)
    for origin in ("project", "builtin"):
        label = _ORIGIN_LABELS[origin]
        for stage in _STAGE_ORDER:
            rows = groups.get((origin, stage))
            if not rows:
                continue
            table = Table(title=f"{label} ops - {stage} stage")
            table.add_column("Op")
            table.add_column("Args")
            table.add_column("Description")
            for name, _ref, cls in rows:
                table.add_row(
                    escape(name),
                    escape(_format_args(cls.config)),
                    escape(_format_description(cls)),
                )
            console.print(table)
