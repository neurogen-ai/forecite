"""Generic preprocessing op protocol and registry.

An *op* is a class that declares its configuration as a Pydantic model and
implements a single ``process`` transform over a Polars ``LazyFrame``.
Discovery never imports op modules; the registry records the module and class
names and only imports on demand via :func:`load_op`.

Import-light on purpose: no torch, transformers, or polars imports at module
load.
"""

from __future__ import annotations

import difflib
import importlib
import inspect
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel

if TYPE_CHECKING:
    import polars as pl

    from neurogen.data.preprocess.steps import OpStep, StepContext

__all__ = [
    "OpRef",
    "OpRegistry",
    "PreprocessOp",
    "load_op",
    "preprocess_op",
]

#: Valid op names: lowercase, starting with a letter, then letters/digits/_/-.
_OP_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]*$")


class PreprocessOp(Protocol):
    """A preprocess operation with a Pydantic config and a frame transform."""

    #: Staging granularity the op runs at. ``"dataset"`` ops consume a whole
    #: dataset at once; ``"partition"`` ops run once per partition. Ops that
    #: do not declare it are treated as ``"partition"`` by
    #: :func:`preprocess_op`, which also normalises the attribute.
    stage: Literal["dataset", "partition"]

    config: type[BaseModel]

    def __init__(self, config: BaseModel) -> None: ...

    def process(self, lf: pl.LazyFrame, ctx: StepContext) -> pl.LazyFrame: ...


def preprocess_op(name: str) -> Any:
    """Class decorator registering a class as a preprocess op under ``name``."""
    if not isinstance(name, str) or not _OP_NAME_RE.match(name):
        raise ValueError(
            f"invalid preprocess op name {name!r}; expected a string matching "
            f"{_OP_NAME_RE.pattern}"
        )

    def decorator(cls: type) -> type:
        config_cls = getattr(cls, "config", None)
        if not (isinstance(config_cls, type) and issubclass(config_cls, BaseModel)):
            raise TypeError(
                f"preprocess op {name!r} ({cls.__module__}.{cls.__qualname__}) "
                f"must declare 'config' as a pydantic BaseModel subclass, got "
                f"{config_cls!r}"
            )
        if not callable(getattr(cls, "process", None)):
            raise TypeError(
                f"preprocess op {name!r} ({cls.__module__}.{cls.__qualname__}) "
                "must implement a callable 'process' method"
            )
        stage = getattr(cls, "stage", "partition")
        if stage not in ("dataset", "partition"):
            raise TypeError(
                f"preprocess op {name!r} ({cls.__module__}.{cls.__qualname__}) "
                f"must declare 'stage' as 'dataset' or 'partition', got "
                f"{stage!r}"
            )
        try:
            inspect.signature(cls).bind(object())
        except TypeError as exc:
            raise TypeError(
                f"preprocess op {name!r} ({cls.__module__}.{cls.__qualname__}) "
                f"must define __init__(self, config) accepting one config "
                f"argument: {exc}"
            ) from exc
        try:
            inspect.signature(cls.process).bind(None, object(), object())
        except TypeError as exc:
            raise TypeError(
                f"preprocess op {name!r} ({cls.__module__}.{cls.__qualname__}) "
                f"must define process(self, lf, ctx): {exc}"
            ) from exc
        cls.__preprocess_op_name__ = name  # type: ignore[attr-defined]
        cls.stage = stage  # type: ignore[attr-defined]
        return cls

    return decorator


@dataclass(frozen=True)
class OpRef:
    """A lightweight, import-free reference to an op class."""

    name: str
    module: str
    cls: str
    origin: Literal["builtin", "project"]
    source: Path | None = None


def _describe_ref(ref: OpRef) -> str:
    """Human-readable identity of an op ref, including its source."""
    return (
        f"{ref.name!r} (origin={ref.origin}, module={ref.module}, "
        f"class={ref.cls}, source={ref.source})"
    )


class OpRegistry:
    """A name-indexed collection of :class:`OpRef` records."""

    def __init__(self, refs: Iterable[OpRef]) -> None:
        self._refs: dict[str, OpRef] = {}
        for ref in refs:
            existing = self._refs.get(ref.name)
            if existing is not None:
                raise ValueError(
                    f"duplicate preprocess op name {ref.name!r}: "
                    f"{_describe_ref(existing)} and {_describe_ref(ref)}"
                )
            self._refs[ref.name] = ref

    def names(self) -> list[str]:
        """All registered op names, sorted."""
        return sorted(self._refs)

    def resolve(self, name: str) -> OpRef:
        """Look up an op by name, suggesting close matches on failure."""
        ref = self._refs.get(name)
        if ref is not None:
            return ref
        available = self.names()
        matches = difflib.get_close_matches(name, available, n=3, cutoff=0.6)
        hint = f"; did you mean {matches}?" if matches else ""
        raise ValueError(
            f"unknown preprocess op {name!r}; available: {available}{hint}"
        )

    def load_class(self, ref: OpRef) -> type:
        """Import and verify the class named by ``ref``."""
        return _load_verified_class(ref.name, ref.module, ref.cls)


def _load_verified_class(name: str, module: str, cls_name: str) -> type:
    """Import ``module``, fetch ``cls_name`` and verify its op name."""
    try:
        mod = importlib.import_module(module)
    except ImportError as exc:
        raise ValueError(
            f"cannot import preprocess op {name!r} from module {module!r} "
            f"(class {cls_name!r}): {exc}"
        ) from exc
    try:
        cls = getattr(mod, cls_name)
    except AttributeError as exc:
        raise ValueError(
            f"preprocess op {name!r}: module {module!r} has no class "
            f"{cls_name!r}"
        ) from exc
    registered = getattr(cls, "__preprocess_op_name__", None)
    if registered != name:
        raise ValueError(
            f"preprocess op {name!r}: {module}.{cls_name} is registered as "
            f"{registered!r} (expected {name!r})"
        )
    return cls


def load_op(step: OpStep) -> PreprocessOp:
    """Instantiate the op described by ``step`` with validated config."""
    cls = _load_verified_class(step.op, step.module, step.cls)
    config_cls = getattr(cls, "config", None)
    if not (isinstance(config_cls, type) and issubclass(config_cls, BaseModel)):
        raise ValueError(
            f"preprocess op {step.op!r} ({step.module}.{step.cls}) does not "
            f"declare a pydantic BaseModel 'config'"
        )
    config = config_cls.model_validate(step.config)
    try:
        return cls(config)  # type: ignore[no-any-return]
    except TypeError as exc:
        raise ValueError(
            f"preprocess op {step.op!r} ({step.module}.{step.cls}) cannot be "
            f"constructed from its config: {exc}"
        ) from exc
