"""Step specs for the preprocess pipeline (plan 2.1 §2.1).

Pure specification module: frozen dataclasses describing pipeline
operations, plus serialisation helpers. No consumer logic lives here.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal, Union, cast, get_origin, get_type_hints

#: Default name suffix appended to each source column by a derived-column step.
#: A step's ``suffix`` field overrides its type's constant; ``None`` means
#: "use the constant", so serialised steps written before the field existed
#: keep their original output names.
TOKEN_SUFFIX = "_tokens"
EMBED_SUFFIX = "_embedding"
BYTES_SUFFIX = "_bytes"

__all__ = [
    "BYTES_SUFFIX",
    "EMBED_SUFFIX",
    "TOKEN_SUFFIX",
    "ByteEncodingStep",
    "CleanStep",
    "DropNaStep",
    "EmbedStep",
    "LengthTrim",
    "OpStep",
    "PipelineStep",
    "StepContext",
    "TokeniseStep",
    "legacy_step_to_op_step",
    "step_from_dict",
    "step_to_dict",
]


@dataclass(frozen=True)
class LengthTrim:
    """Length-based row trimming spec."""

    min_chars: int | None = None  # hard minimum, replaces min_len
    max_sigma: float | None = None  # mean + sigma * max_sigma upper cut


@dataclass(frozen=True, kw_only=True)
class CleanStep:
    tag: Literal["clean"] = "clean"
    col: str
    lowercase: bool = False
    drop_quality: bool = True  # Filter.exclude_quality substrings -> null
    lang_policy: Literal["mark", "drop", "off"] = "mark"
    trim: LengthTrim | None = None
    require_terminal_period: bool = False


@dataclass(frozen=True, kw_only=True)
class TokeniseStep:
    tag: Literal["tokenise"] = "tokenise"
    tokeniser: str
    cols: tuple[str, ...]
    suffix: str | None = None  # None -> TOKEN_SUFFIX
    tokeniser_kwargs: dict[str, Any] = field(default_factory=dict[str, Any])


@dataclass(frozen=True, kw_only=True)
class EmbedStep:
    tag: Literal["embed"] = "embed"
    embedder_key: str
    embedder_kwargs: dict[str, Any] = field(default_factory=dict[str, Any])
    cols: tuple[str, ...]
    suffix: str | None = None  # None -> EMBED_SUFFIX


@dataclass(frozen=True, kw_only=True)
class DropNaStep:
    tag: Literal["drop_na"] = "drop_na"
    cols: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class ByteEncodingStep:
    tag: Literal["byte_encoding"] = "byte_encoding"
    cols: tuple[str, ...]
    suffix: str | None = None  # None -> BYTES_SUFFIX


PipelineStep = Union[
    CleanStep, TokeniseStep, EmbedStep, DropNaStep, ByteEncodingStep
]


@dataclass(frozen=True, kw_only=True)
class OpStep:
    """Generic step referencing an op by module, class and config."""

    tag: Literal["op"] = "op"
    op: str
    module: str
    cls: str
    config: dict[str, Any] = field(default_factory=dict)


_STEP_TYPES: dict[str, type[Any]] = {
    s.tag: s  # type: ignore[attr-defined]
    for s in PipelineStep.__args__  # type: ignore[attr-defined]
}
_STEP_TYPES[OpStep.tag] = OpStep


@dataclass
class StepContext:
    """Runtime context handed to step handlers.

    Non-frozen by design: it holds mutable runtime objects.
    """

    runtime: Any  # Runtime protocol from src/runtime/base.py when typed
    partition_index: int
    logger: logging.Logger
    embedder_cache: dict[tuple[str, str], Any] = field(
        default_factory=dict, repr=False
    )

    def get_embedder(self, key: str, **kwargs: Any) -> Any:
        """Return a cached embedder for ``key`` and ``kwargs``."""
        cache_key = (key, json.dumps(kwargs, sort_keys=True, default=str))
        if cache_key not in self.embedder_cache:
            self.embedder_cache[cache_key] = self.runtime.get_embedder(
                key=key, **kwargs
            )
        return self.embedder_cache[cache_key]


def _clean_config(step: CleanStep) -> dict[str, Any]:
    config: dict[str, Any] = {
        "cols": [step.col],
        "lowercase": step.lowercase,
        "drop_quality": step.drop_quality,
        "lang_policy": step.lang_policy,
        "require_terminal_period": step.require_terminal_period,
    }
    if step.trim is not None:
        config["trim"] = {
            "min_chars": step.trim.min_chars,
            "max_sigma": step.trim.max_sigma,
        }
    return config


def legacy_step_to_op_step(step: PipelineStep) -> OpStep:
    """Map a legacy step dataclass to its builtin op reference and config.

    Temporary compatibility bridge for direct Python callers and serialised
    jobs written before the op protocol; new code should build
    :class:`OpStep` directly.
    """
    if isinstance(step, CleanStep):
        return OpStep(
            op="clean",
            module="neurogen.data.preprocess.clean",
            cls="CleanOp",
            config=_clean_config(step),
        )
    if isinstance(step, DropNaStep):
        return OpStep(
            op="dropna",
            module="neurogen.data.preprocess.dropna",
            cls="DropNaOp",
            config={"cols": list(step.cols)},
        )
    if isinstance(step, TokeniseStep):
        return OpStep(
            op="tokenise",
            module="neurogen.data.preprocess.tokenise",
            cls="TokeniseOp",
            config={
                "cols": list(step.cols),
                "tokeniser": step.tokeniser,
                "suffix": step.suffix,
                "tokeniser_kwargs": dict(step.tokeniser_kwargs),
            },
        )
    if isinstance(step, EmbedStep):
        return OpStep(
            op="embed",
            module="neurogen.data.preprocess.embed",
            cls="EmbedOp",
            config={
                "cols": list(step.cols),
                "embedder": step.embedder_key,
                "embedder_kwargs": dict(step.embedder_kwargs),
                "suffix": step.suffix,
            },
        )
    if isinstance(step, ByteEncodingStep):
        return OpStep(
            op="byte-encoding",
            module="neurogen.data.preprocess.byte_encoding",
            cls="ByteEncodingOp",
            config={"cols": list(step.cols), "suffix": step.suffix},
        )
    raise TypeError(
        f"cannot map {type(step).__name__} to an op step; expected one of "
        "CleanStep, DropNaStep, TokeniseStep, EmbedStep, ByteEncodingStep"
    )


def step_to_dict(step: PipelineStep | OpStep) -> dict[str, Any]:
    """Serialise a step to a JSON-compatible dict (tag included)."""
    return asdict(step)


def _coerce(name: str, cls: type[Any], value: Any) -> Any:
    """Reconstruct nested dataclass fields (e.g. CleanStep.trim) from dicts."""
    typ = get_type_hints(cls)[name]
    if get_origin(typ) is tuple and isinstance(value, list):
        return tuple(value)
    inner = getattr(typ, "__args__", ())
    types = tuple(t for t in (typ, *inner) if dataclasses.is_dataclass(t))
    if types and isinstance(value, dict):
        return cast(Any, types[0])(**value)
    return value


def step_from_dict(d: dict[str, Any]) -> PipelineStep | OpStep:
    """Reconstruct a step from its dict form, dispatching on ``tag``."""
    try:
        tag = d["tag"]
    except KeyError:
        raise ValueError(f"step dict missing 'tag' key: {d!r}") from None
    try:
        cls = _STEP_TYPES[tag]
    except KeyError:
        raise ValueError(
            f"unknown step tag {tag!r}; expected one of {sorted(_STEP_TYPES)}"
        ) from None
    kwargs = {k: _coerce(k, cls, v) for k, v in d.items() if k != "tag"}
    names = {f.name for f in fields(cls)}
    unknown = set(kwargs) - names
    if unknown:
        raise ValueError(f"unknown fields {sorted(unknown)} for step {tag!r}")
    if cls is EmbedStep and "embedder_kwargs" not in kwargs:
        kwargs["embedder_kwargs"] = {}
    return cls(**kwargs)  # type: ignore[return-value]
