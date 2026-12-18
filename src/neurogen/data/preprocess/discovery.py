"""Static discovery of builtin and project preprocess ops.

Project ops are found by parsing their source with :mod:`ast` only; no
project module is imported during discovery. Import happens lazily when an
op is actually instantiated.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING

from neurogen.data.preprocess.ops import OpRef, OpRegistry

if TYPE_CHECKING:
    from neurogen.project import Project

__all__ = [
    "BUILTIN_OPS",
    "build_op_registry",
    "discover_project_ops",
]

#: Ops shipped with neurogen; classes are resolved lazily by the registry.
BUILTIN_OPS: tuple[OpRef, ...] = (
    OpRef(
        name="filter-eq",
        module="neurogen.data.preprocess.filters",
        cls="FilterEqOp",
        origin="builtin",
    ),
    OpRef(
        name="filter-in",
        module="neurogen.data.preprocess.filters",
        cls="FilterInOp",
        origin="builtin",
    ),
    OpRef(
        name="filter-ge",
        module="neurogen.data.preprocess.filters",
        cls="FilterGeOp",
        origin="builtin",
    ),
    OpRef(
        name="filter-lt",
        module="neurogen.data.preprocess.filters",
        cls="FilterLtOp",
        origin="builtin",
    ),
    OpRef(
        name="lowercase",
        module="neurogen.data.preprocess.lowercase",
        cls="LowercaseOp",
        origin="builtin",
    ),
    OpRef(
        name="trim",
        module="neurogen.data.preprocess.trim",
        cls="TrimOp",
        origin="builtin",
    ),
    OpRef(
        name="require-terminal-period",
        module="neurogen.data.preprocess.word_filters",
        cls="RequireTerminalPeriodOp",
        origin="builtin",
    ),
    OpRef(
        name="filter-language",
        module="neurogen.data.preprocess.word_filters",
        cls="FilterLanguageOp",
        origin="builtin",
    ),
    OpRef(
        name="filter-html-error",
        module="neurogen.data.preprocess.word_filters",
        cls="FilterHtmlErrorOp",
        origin="builtin",
    ),
    OpRef(
        name="filter-content",
        module="neurogen.data.preprocess.word_filters",
        cls="FilterContentOp",
        origin="builtin",
    ),
    OpRef(
        name="mark-language",
        module="neurogen.data.preprocess.word_filters",
        cls="MarkLanguageOp",
        origin="builtin",
    ),
    OpRef(
        name="dropna",
        module="neurogen.data.preprocess.dropna",
        cls="DropNaOp",
        origin="builtin",
    ),
    OpRef(
        name="tokenise",
        module="neurogen.data.preprocess.tokenise",
        cls="TokeniseOp",
        origin="builtin",
    ),
    OpRef(
        name="embed",
        module="neurogen.data.preprocess.embed",
        cls="EmbedOp",
        origin="builtin",
    ),
    OpRef(
        name="byte-encoding",
        module="neurogen.data.preprocess.byte_encoding",
        cls="ByteEncodingOp",
        origin="builtin",
    ),
)


def _is_preprocess_op_decorator(node: ast.expr) -> bool:
    """Whether ``node`` is ``preprocess_op`` as a name or attribute."""
    if isinstance(node, ast.Name):
        return node.id == "preprocess_op"
    if isinstance(node, ast.Attribute):
        return node.attr == "preprocess_op"
    return False


def _decorator_op_name(
    decorator: ast.expr, path: Path, class_name: str
) -> str | None:
    """Return the literal op name from a decorator, or ``None`` if unrelated.

    Raises ``ValueError`` when the decorator is present but its name is not a
    single positional string literal.
    """
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if not _is_preprocess_op_decorator(target):
        return None
    if isinstance(decorator, ast.Call):
        args = decorator.args
        if (
            len(args) == 1
            and not decorator.keywords
            and isinstance(args[0], ast.Constant)
            and isinstance(args[0].value, str)
        ):
            return args[0].value
    raise ValueError(
        f"{path}: class {class_name} has a preprocess_op decorator whose name "
        "is not a single positional string literal"
    )


def discover_project_ops(project: Project) -> list[OpRef]:
    """Find project ops under ``<root>/<package>/preprocess/*.py`` via AST."""
    preprocess_dir = project.root.joinpath(
        *project.package.split("."), "preprocess"
    )
    if not preprocess_dir.is_dir():
        return []
    refs: list[OpRef] = []
    for path in sorted(preprocess_dir.glob("*.py")):
        if path.name.startswith("_"):
            continue
        try:
            tree = ast.parse(
                path.read_text(encoding="utf-8"), filename=str(path)
            )
        except (SyntaxError, UnicodeDecodeError, OSError) as exc:
            raise ValueError(
                f"{path}: cannot parse preprocess op module: {exc}"
            ) from exc
        module = f"{project.package}.preprocess.{path.stem}"
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            for decorator in node.decorator_list:
                name = _decorator_op_name(decorator, path, node.name)
                if name is not None:
                    refs.append(
                        OpRef(
                            name=name,
                            module=module,
                            cls=node.name,
                            origin="project",
                            source=path,
                        )
                    )
    return refs


def build_op_registry(project: Project | None) -> OpRegistry:
    """Merge builtin ops with ops discovered from ``project``.

    ``project=None`` yields a builtin-only registry.
    """
    if project is None:
        return OpRegistry(BUILTIN_OPS)
    return OpRegistry((*BUILTIN_OPS, *discover_project_ops(project)))
