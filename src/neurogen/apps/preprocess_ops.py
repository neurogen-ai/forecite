"""CLI op-spec parser for the preprocess app (plan 2.1, T4a).

Pure parsing: turns ordered ``--op`` values into a tuple of
:class:`~neurogen.data.preprocess.steps.OpStep` specs.

Every op name - builtin or project - is resolved through an
:class:`~neurogen.data.preprocess.ops.OpRegistry`. Op spec format is
``<op>:<token>[,<token>...]`` where each token is either a bare column name
or a ``key=value`` pair, e.g.::

    --op "lowercase:text" --op "dropna:title,abstract"
    --op "filter-ge:publication_date,val=2020-01-01,value_type=date"
    --op "tokenise:text,suffix=_tok,tokeniser=builtin:single_byte"
    --op "embed:text,abstract,embedder=hf:modernbert-base"
    --op "byte-encoding:title,suffix=_raw"

A bare token or ``col=`` appends to the op's ``cols``; any other key becomes a
field of the op's config model. Fields the model does not declare are
rejected by Pydantic with a close-match suggestion.

``--tokeniser-kwargs`` and ``--embedder-kwargs`` are comma-separated
``key=value`` lists. Repeated occurrences of a flag merge into one dict
(later keys win) that applies to *every* tokenise/embed op respectively.
Values are JSON-decoded when possible, so ``batch_size=16`` is an int,
``cache=true`` a bool and ``device=cpu`` stays a string; a value that looks
like JSON but fails to parse is rejected.

Ops are staged: all dataset-scope ops must precede the first
partition-scope op, so that whole-dataset work runs before per-partition
work.
"""

from __future__ import annotations

import difflib
import json
from typing import TYPE_CHECKING, Any

import typer

if TYPE_CHECKING:
    from pydantic import BaseModel, ValidationError

    from neurogen.data.preprocess.ops import OpRef, OpRegistry
    from neurogen.data.preprocess.steps import OpStep

__all__ = ["_parse_ops"]

_OPENERS = "{[("
_CLOSERS = "}])"
_JSON_PREFIXES = ("{", "[", '"')


def _bad(msg: str) -> typer.BadParameter:
    return typer.BadParameter(msg)


def _split_top_level(text: str) -> list[str]:
    """Split ``text`` on commas at bracket depth 0 outside double quotes.

    Keeps JSON values such as ``{"device": "cpu", "batch_size": 16}`` in one
    piece so they survive as a single ``key=value`` token. Backslash escapes
    inside double quotes are honoured.
    """
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_quotes = False
    escaped = False
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_quotes:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_quotes = False
            buf.append(ch)
            continue
        if ch == '"':
            in_quotes = True
            buf.append(ch)
            continue
        if ch in _OPENERS:
            depth += 1
        elif ch in _CLOSERS:
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return parts


def _parse_kwarg_value(raw: str, flag: str) -> Any:
    """JSON-decode a kwargs value, falling back to the raw string."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        if raw[:1] in _JSON_PREFIXES:
            raise _bad(
                f"invalid JSON value {raw!r} in {flag}; "
                "quote plain strings that start with a brace, bracket or quote"
            ) from None
        return raw


def _merge_kwargs(values: list[str], flag: str) -> dict[str, Any]:
    """Merge repeated ``key=value`` flag occurrences into one dict."""
    merged: dict[str, Any] = {}
    for raw in values:
        for pair in _split_top_level(raw):
            token = pair.strip()
            if not token:
                continue
            if "=" not in token:
                raise _bad(
                    f"{flag} expects comma-separated key=value pairs, got {token!r}"
                )
            key, _, value = token.partition("=")
            key = key.strip()
            if not key:
                raise _bad(f"{flag} has an empty key in {token!r}")
            merged[key] = _parse_kwarg_value(value.strip(), flag)
    return merged


def _parse_op_tokens(spec: str, body: str) -> tuple[list[str], dict[str, Any]]:
    """Split one op body into its columns and its config fields."""
    cols: list[str] = []
    fields: dict[str, Any] = {}
    for raw in _split_top_level(body):
        token = raw.strip()
        if not token:
            raise _bad(f"malformed op spec {spec!r}: empty column name")
        if "=" not in token:
            cols.append(token)
            continue
        key, _, value = token.partition("=")
        key = key.strip()
        value = value.strip()
        if not key:
            raise _bad(f"malformed op spec {spec!r}: empty key in {token!r}")
        if not value:
            raise _bad(f"empty value for key {key!r} in op {spec!r}")
        if key == "col":
            cols.append(value)
            continue
        if key == "cols":
            raise _bad(
                f"'cols' is not a valid key in op {spec!r}; give columns as "
                "bare names or col=..."
            )
        if key in fields:
            raise _bad(f"duplicate key {key!r} in op {spec!r}")
        fields[key] = _parse_kwarg_value(value, spec)
    if not cols:
        raise _bad(f"malformed op spec {spec!r}: no columns given")
    dupes = {c for c in cols if cols.count(c) > 1}
    if dupes:
        raise _bad(f"duplicate column(s) {sorted(dupes)} in op {spec!r}")
    return cols, fields


def _format_validation_error(
    exc: ValidationError, config_cls: type[BaseModel], spec: str
) -> str:
    """Render a config-model failure as one CLI-friendly message."""
    valid = list(config_cls.model_fields)
    parts: list[str] = []
    for error in exc.errors():
        loc = ".".join(str(item) for item in error["loc"])
        if error["type"] == "extra_forbidden":
            key = str(error["loc"][0]) if error["loc"] else ""
            close = difflib.get_close_matches(key, valid, n=1)
            hint = f"; did you mean {close[0]!r}?" if close else ""
            parts.append(
                f"unknown key {key!r} in {spec!r}{hint}; "
                f"valid keys: {', '.join(valid)}"
            )
        elif loc:
            parts.append(f"{loc}: {error['msg']}")
        else:
            parts.append(error["msg"])
    return f"invalid op config for {spec!r}: " + "; ".join(parts)


def _resolve_config(
    registry: OpRegistry, ref: OpRef, spec: str, raw: dict[str, Any]
) -> tuple[OpStep, str]:
    """Load the op class, validate ``raw``, build the step and its stage."""
    from pydantic import BaseModel, ValidationError

    from neurogen.data.preprocess.steps import OpStep

    try:
        cls = registry.load_class(ref)
    except ValueError as exc:
        raise _bad(str(exc)) from None
    config_cls = getattr(cls, "config", None)
    if not (isinstance(config_cls, type) and issubclass(config_cls, BaseModel)):
        raise _bad(
            f"preprocess op {ref.name!r} ({ref.module}.{ref.cls}) does not "
            "declare a pydantic BaseModel 'config'"
        )
    try:
        config = config_cls.model_validate(raw)
    except ValidationError as exc:
        raise _bad(_format_validation_error(exc, config_cls, spec)) from None
    return (
        OpStep(
            op=ref.name,
            module=ref.module,
            cls=ref.cls,
            config=config.model_dump(mode="json"),
        ),
        str(getattr(cls, "stage", "partition")),
    )


def _parse_ops(
    ops: list[str],
    *,
    registry: OpRegistry | None = None,
    tokeniser_kwargs: list[str] | None = None,
    embedder_kwargs: list[str] | None = None,
) -> tuple[OpStep, ...]:
    """Parse ordered op specs and param accumulators into op steps.

    Op names resolve through ``registry`` (builtin-only when omitted). Raises
    :class:`typer.BadParameter` on any validation error.
    """
    if registry is None:
        from neurogen.data.preprocess.discovery import build_op_registry

        registry = build_op_registry(None)

    tokeniser_kwargs = tokeniser_kwargs or []
    embedder_kwargs = embedder_kwargs or []

    merged_tokeniser_kwargs = _merge_kwargs(tokeniser_kwargs, "--tokeniser-kwargs")
    merged_embedder_kwargs = _merge_kwargs(embedder_kwargs, "--embedder-kwargs")

    steps: list[OpStep] = []
    has_tokenise = False
    has_embed = False
    partition_op: str | None = None

    for spec in ops:
        if ":" not in spec:
            raise _bad(f"malformed op spec {spec!r}: expected '<op>:<colspec>'")
        name, _, body = spec.partition(":")
        name = name.strip()
        if not body.strip():
            raise _bad(f"malformed op spec {spec!r}: empty column specification")

        cols, raw = _parse_op_tokens(spec, body)
        config: dict[str, Any] = {}
        if cols:
            config["cols"] = cols
        config.update(raw)

        try:
            ref = registry.resolve(name)
        except ValueError as exc:
            raise _bad(str(exc)) from None

        if ref.name == "tokenise":
            has_tokenise = True
            if merged_tokeniser_kwargs:
                inline = config.get("tokeniser_kwargs")
                config["tokeniser_kwargs"] = {
                    **(inline if isinstance(inline, dict) else {}),
                    **merged_tokeniser_kwargs,
                }
        elif ref.name == "embed":
            has_embed = True
            if merged_embedder_kwargs:
                inline = config.get("embedder_kwargs")
                config["embedder_kwargs"] = {
                    **(inline if isinstance(inline, dict) else {}),
                    **merged_embedder_kwargs,
                }

        step, stage = _resolve_config(registry, ref, spec, config)
        if stage == "dataset":
            if partition_op is not None:
                raise _bad(
                    f"dataset-scope op {step.op!r} follows partition-scope op "
                    f"{partition_op!r}; dataset-scope ops must come before "
                    "partition-scope ops"
                )
        elif partition_op is None:
            partition_op = step.op

        steps.append(step)

    # Post-walk validations.
    if tokeniser_kwargs and not has_tokenise:
        raise _bad("--tokeniser-kwargs supplied but no tokenise op given")
    if embedder_kwargs and not has_embed:
        raise _bad("--embedder-kwargs supplied but no embed op given")

    return tuple(steps)
