"""Rich listing of available preprocess ops.

This module is imported only from the eager ``--list-ops`` callback, so Rich
and op-class imports stay off the normal preprocess CLI startup path.
"""

from __future__ import annotations

import inspect
import types
from typing import TYPE_CHECKING, Any, Literal, Union, get_args, get_origin

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from neurogen.utils.cli_help import SEPARATOR_STYLE, separator_box

if TYPE_CHECKING:
    from pydantic.fields import FieldInfo

    from neurogen.data.preprocess.ops import OpRegistry

__all__ = ["render_op_listing"]

_ORIGIN_LABELS = {"project": "Custom", "builtin": "Builtin"}
_ORIGIN_STYLES = {"project": "bold bright_magenta", "builtin": "bold cyan"}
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
    if field.is_required():
        return f"{name}: {type_name} (required)"
    default = field.get_default(call_default_factory=True)
    return f"{name}: {type_name} = {_format_default(default)}"


def _styled_field(name: str, field: FieldInfo) -> Text:
    """One syntax-coloured ``name: type`` entry for the Args column."""
    type_text = Text()
    type_text.append(name, style="bold white")
    type_text.append(": ", style="dim")
    type_text.append(_format_type(field.annotation), style="green")
    if field.is_required():
        type_text.append(" ")
        type_text.append("(required)", style="bold red")
    else:
        default = field.get_default(call_default_factory=True)
        type_text.append(" = ", style="dim")
        type_text.append(_format_default(default), style="yellow")
    return type_text


def _format_args(config: type) -> str:
    fields = getattr(config, "model_fields", {})
    return "\n".join(
        _format_field(name, field) for name, field in fields.items()
    )


def _styled_args(config: type) -> Text:
    fields = getattr(config, "model_fields", {})
    lines: list[Text] = []
    for name, field in fields.items():
        lines.append(_styled_field(name, field))
    if not lines:
        return Text("")
    result = Text()
    for index, line in enumerate(lines):
        if index:
            result.append("\n")
        result.append_text(line)
    return result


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


def _group_title(origin: str, stage: str) -> Text:
    """Colour the origin label and dim the stage suffix in a group title."""
    title = Text()
    title.append(
        f"{_ORIGIN_LABELS[origin]} ops",
        style=_ORIGIN_STYLES.get(origin, "bold"),
    )
    title.append(" - ", style="dim")
    title.append(f"{stage} stage", style="bold white")
    return title


def _render_group(
    *,
    origin: str,
    stage: str,
    rows: list[tuple],
    console: Console,
) -> None:
    table = Table(
        show_header=True,
        show_edge=False,
        show_lines=True,
        expand=True,
        box=separator_box(header_rule=True),
        border_style=SEPARATOR_STYLE,
        header_style="bold",
        padding=(0, 1),
    )
    table.add_column("Op", no_wrap=True, header_style="bold cyan")
    table.add_column(
        "Args",
        overflow="fold",
        header_style="bold green",
    )
    table.add_column(
        "Description",
        overflow="fold",
        ratio=2,
        header_style="bold white",
    )
    op_style = _ORIGIN_STYLES.get(origin, "bold")
    for name, _ref, cls in rows:
        table.add_row(
            Text(name, style=op_style),
            _styled_args(cls.config),
            Text(_format_description(cls)),
        )
    console.print(
        Panel(
            table,
            title=_group_title(origin, stage),
            title_align="left",
            border_style=SEPARATOR_STYLE,
            padding=(0, 1),
        )
    )


def render_op_listing(
    registry: OpRegistry,
    *,
    console: Console | None = None,
) -> None:
    """Print one coloured table per non-empty origin/stage group."""
    console = console if console is not None else Console()
    groups = _group_rows(registry)
    for origin in ("project", "builtin"):
        for stage in _STAGE_ORDER:
            rows = groups.get((origin, stage))
            if not rows:
                continue
            _render_group(
                origin=origin,
                stage=stage,
                rows=rows,
                console=console,
            )
