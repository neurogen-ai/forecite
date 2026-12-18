"""Shared styling for Typer's Rich-rendered ``--help`` and listing tables.

Typer's default options table has no row separators, which makes long help
entries hard to scan, and Click's default ``DateTime`` metavar expands to the
full list of accepted strptime formats.  Install a compact, global help style
once per process: subtle inset row rules and a short ``DATETIME`` metavar.
"""

from __future__ import annotations

import click.types
from rich import box as rich_box
from rich.box import Box
from rich.table import Table as _RichTable
import typer.rich_utils as rich_utils

__all__ = ["SEPARATOR_STYLE", "install_help_style", "separator_box"]

SEPARATOR_STYLE = "grey39"
_SEPARATOR_BOX_NAME = "_NEUROGEN_HELP_SEPARATOR_BOX"


def separator_box(*, header_rule: bool = False) -> Box:
    """A box that draws only inset horizontal rules.

    The blank top/bottom/head lines avoid rules above the first or below the
    last row.  The spaces in the ``row`` line inset the rule from the panel
    edges, leaving the slight gap on both sides.  ``header_rule`` adds a rule
    under a visible table header.
    """
    head_row = " ── \n" if header_rule else "    \n"
    return Box(
        "    \n"  # top
        "    \n"  # head
        f"{head_row}"  # head_row
        "    \n"  # mid
        " ── \n"  # row separator
        "    \n"  # foot_row
        "    \n"  # foot
        "    "  # bottom
    )


class _InsetHelpTable(_RichTable):
    """Rich table that omits the outer box but keeps inset row rules."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("show_edge", False)
        super().__init__(*args, **kwargs)


def _install_compact_datetime_metavar() -> None:
    """Render Click DateTime args as ``DATETIME`` instead of every format."""
    if getattr(click.types.DateTime.get_metavar, "_neurogen_compact", False):
        return

    def _get_metavar(
        self: click.types.DateTime,
        param: click.Parameter,
        ctx: click.Context,
    ) -> str:
        del self, param, ctx
        return "DATETIME"

    _get_metavar._neurogen_compact = True  # type: ignore[attr-defined]
    click.types.DateTime.get_metavar = _get_metavar  # type: ignore[method-assign]


def install_help_style() -> None:
    """Apply the shared Rich help table style to Typer/Click commands."""
    if getattr(rich_utils, "_neurogen_help_style_installed", False):
        return

    setattr(rich_box, _SEPARATOR_BOX_NAME, separator_box())
    rich_utils.Table = _InsetHelpTable

    for table in ("OPTIONS", "COMMANDS"):
        setattr(rich_utils, f"STYLE_{table}_TABLE_SHOW_LINES", True)
        setattr(rich_utils, f"STYLE_{table}_TABLE_BOX", _SEPARATOR_BOX_NAME)
        setattr(rich_utils, f"STYLE_{table}_TABLE_BORDER_STYLE", SEPARATOR_STYLE)

    _install_compact_datetime_metavar()
    rich_utils._neurogen_help_style_installed = True
