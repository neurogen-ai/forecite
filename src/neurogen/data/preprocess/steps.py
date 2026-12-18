"""Step specs for the preprocess pipeline.

Pure specification module: a frozen ``OpStep`` dataclass plus serialisation
helpers. Ops themselves live behind the registry in
:mod:`neurogen.data.preprocess.ops`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal

#: Default name suffix appended to each source column by a derived-column op.
#: An op's ``suffix`` config field overrides its type's constant.
TOKEN_SUFFIX = "_tokens"
EMBED_SUFFIX = "_embedding"
BYTES_SUFFIX = "_bytes"

__all__ = [
    "BYTES_SUFFIX",
    "EMBED_SUFFIX",
    "TOKEN_SUFFIX",
    "OpStep",
    "StepContext",
    "step_from_dict",
    "step_to_dict",
]


@dataclass(frozen=True, kw_only=True)
class OpStep:
    """Generic step referencing an op by module, class and config."""

    tag: Literal["op"] = "op"
    op: str
    module: str
    cls: str
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepContext:
    """Runtime context handed to op handlers.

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


#: Serialised jobs written before the op protocol used per-step tags. They are
#: upgraded to ``OpStep`` on load so old job dicts keep working.
_LEGACY_STEPS: dict[str, tuple[str, str, str]] = {
    "drop_na": (
        "dropna",
        "neurogen.data.preprocess.dropna",
        "DropNaOp",
    ),
    "tokenise": (
        "tokenise",
        "neurogen.data.preprocess.tokenise",
        "TokeniseOp",
    ),
    "embed": (
        "embed",
        "neurogen.data.preprocess.embed",
        "EmbedOp",
    ),
    "byte_encoding": (
        "byte-encoding",
        "neurogen.data.preprocess.byte_encoding",
        "ByteEncodingOp",
    ),
}

_LEGACY_FIELDS: dict[str, dict[str, str]] = {
    "drop_na": {"cols": "cols"},
    "tokenise": {
        "tokeniser": "tokeniser",
        "cols": "cols",
        "suffix": "suffix",
        "tokeniser_kwargs": "tokeniser_kwargs",
    },
    "embed": {
        "embedder_key": "embedder",
        "embedder_kwargs": "embedder_kwargs",
        "cols": "cols",
        "suffix": "suffix",
    },
    "byte_encoding": {"cols": "cols", "suffix": "suffix"},
}

_LEGACY_DEFAULTS: dict[str, dict[str, Any]] = {
    "tokenise": {"suffix": None, "tokeniser_kwargs": {}},
    "embed": {"embedder_kwargs": {}, "suffix": None},
    "byte_encoding": {"suffix": None},
}


def _legacy_step_to_op_step(d: dict[str, Any]) -> OpStep:
    """Upgrade one legacy serialised step dict to the current ``OpStep``."""
    tag = d["tag"]
    try:
        op, module, cls = _LEGACY_STEPS[tag]
        field_map = _LEGACY_FIELDS[tag]
    except KeyError:
        raise ValueError(
            f"unknown step tag {tag!r}; expected 'op'"
        ) from None

    unknown = set(d) - {"tag"} - set(field_map)
    if unknown:
        raise ValueError(
            f"unknown fields {sorted(unknown)} for legacy step {tag!r}"
        )

    config = {
        name: dict(value) if isinstance(value, dict) else value
        for name, value in _LEGACY_DEFAULTS.get(tag, {}).items()
    }
    for old_name, new_name in field_map.items():
        if old_name in d:
            config[new_name] = d[old_name]
    return OpStep(op=op, module=module, cls=cls, config=config)


def step_to_dict(step: OpStep) -> dict[str, Any]:
    """Serialise an op step to a JSON-compatible dict (tag included)."""
    return asdict(step)


def step_from_dict(d: dict[str, Any]) -> OpStep:
    """Reconstruct an op step from its dict form.

    Legacy tagged step dicts are upgraded to the equivalent ``OpStep``.
    """
    try:
        tag = d["tag"]
    except KeyError:
        raise ValueError(f"step dict missing 'tag' key: {d!r}") from None

    if tag in _LEGACY_STEPS:
        return _legacy_step_to_op_step(d)
    if tag != OpStep.tag:
        raise ValueError(
            f"unknown step tag {tag!r}; expected {OpStep.tag!r}"
        )

    kwargs = {k: v for k, v in d.items() if k != "tag"}
    names = {f.name for f in fields(OpStep)}
    unknown = set(kwargs) - names
    if unknown:
        raise ValueError(f"unknown fields {sorted(unknown)} for step {tag!r}")
    return OpStep(**kwargs)
