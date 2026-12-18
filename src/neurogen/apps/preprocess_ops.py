"""CLI op-spec parser for the preprocess app (plan 2.1, T4a).

Pure parsing: turns ordered ``--op`` values into a tuple of
:class:`~neurogen.data.preprocess.steps.OpStep` specs.

Every op name - builtin or project - is resolved through an
:class:`~neurogen.data.preprocess.ops.OpRegistry`. Op spec format is
``<op>:<token>[,<token>...]`` where each token is a ``key=value`` pair, e.g.::

    --op "lowercase:col=title"
    --op "dropna:col=title,abstract"
    --op "filter-ge:col=publication_date,val=2020-01-01,value_type=date"
    --op "filter-in:col=lang,vals=en,de"
    --op "filter-in:vals=en,de,col=lang"

Columns are given once with ``col=<name>``. Multiple columns use the same
comma shorthand as other sequence fields: ``col=title,abstract``. A bare token
is only valid immediately after ``col=`` or another sequence-valued config key
(a field whose annotation origin is ``tuple``/``list``/``set``/``frozenset``),
where it contributes another element; any other bare token is rejected with a
hint to use ``col=<name>``. Any new ``key=value`` token resets the active
sequence context.

Inline values in ``--op`` are JSON scalars only. JSON arrays and objects are
rejected there and must go through ``--kwargs``. Repeated keys - sequence or
scalar - are rejected outright; a list value must be given in one place, either
as the comma shorthand above or as one JSON list in ``--kwargs``.

``--kwargs`` is repeatable and scoped to one op::

    --kwargs 'filter-in:{"vals":["en","de"]}'
    --kwargs 'filter-in:vals=["en","de"],value_type="auto"'

The body after the first colon is either one JSON object or top-level
``key=value`` tokens with JSON values. A target op name must appear exactly once
in the parsed pipeline; zero or multiple matches are rejected. Repeated
``--kwargs`` calls for different keys on that same unique op merge, while any
duplicate key - inside one call, across two calls, or between ``--op`` and
``--kwargs`` - is rejected. ``col`` and ``cols`` in ``--kwargs`` canonicalise
to ``cols`` so a column supplied through both sources is reported as a clear
duplicate; ``--op`` still only accepts ``col=``.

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
from typing import TYPE_CHECKING, Any, get_origin

import typer

if TYPE_CHECKING:
    from pydantic import BaseModel, ValidationError

    from neurogen.data.preprocess.ops import OpRef, OpRegistry
    from neurogen.data.preprocess.steps import OpStep

__all__ = ["_parse_ops"]

_OPENERS = "{[("
_CLOSERS = "}])"
_JSON_PREFIXES = ("{", "[", '"')
_SEQUENCE_ORIGINS = (tuple, list, set, frozenset)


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


def _canonical_kwarg_key(key: str) -> str:
    """``col``/``cols`` both name the ``cols`` config field."""
    return "cols" if key in ("col", "cols") else key


def _sequence_keys(config_cls: type[BaseModel]) -> set[str]:
    """Config field names whose annotation is a list-like container."""
    return {
        name
        for name, field in config_cls.model_fields.items()
        if get_origin(field.annotation) in _SEQUENCE_ORIGINS
    }


def _parse_inline_value(raw: str, spec: str, name: str) -> Any:
    """Decode one inline ``--op`` value: a JSON scalar or a plain string."""
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        if raw[:1] in _JSON_PREFIXES:
            raise _bad(
                f"invalid JSON value {raw!r} in op {spec!r}; "
                "quote plain strings that start with a brace, bracket or quote"
            ) from None
        value = raw
    if isinstance(value, (list, dict)):
        kind = "list" if isinstance(value, list) else "object"
        raise _bad(
            f"inline {kind} values are not supported in op {spec!r}; "
            f"put structured values in --kwargs, e.g. "
            f"--kwargs '{name}:{{\"field\": [...]}}'"
        )
    return value


def _parse_column_name(raw: str, spec: str) -> str:
    """Decode a quoted column name, otherwise keep the raw token."""
    if not raw.startswith('"'):
        return raw
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        raise _bad(f"invalid quoted column name {raw!r} in op {spec!r}") from None
    if not isinstance(decoded, str):
        raise _bad(
            f"column name in op {spec!r} must be a string, got {decoded!r}"
        )
    return decoded


def _parse_op_tokens(
    name: str,
    spec: str,
    body: str,
    sequence_keys: set[str],
    *,
    has_cols_field: bool,
) -> tuple[list[str], dict[str, Any]]:
    """Split one op body into its columns and its config fields."""
    cols: list[str] = []
    fields: dict[str, Any] = {}
    active_sequence: str | None = None

    for raw in _split_top_level(body):
        token = raw.strip()
        if not token:
            raise _bad(f"malformed op spec {spec!r}: empty column name")
        if "=" not in token:
            if active_sequence is None:
                raise _bad(
                    f"malformed op spec {spec!r}: bare token {token!r} is not "
                    f"a column alias; use col={token}. Bare tokens are only "
                    "accepted after col= or another sequence-valued key"
                )
            if active_sequence == "col":
                cols.append(_parse_column_name(token, spec))
            else:
                fields[active_sequence].append(
                    _parse_inline_value(token, spec, name)
                )
            continue

        key, _, value = token.partition("=")
        key = key.strip()
        value = value.strip()
        if not key:
            raise _bad(f"malformed op spec {spec!r}: empty key in {token!r}")
        if not value:
            raise _bad(f"empty value for key {key!r} in op {spec!r}")

        if key == "col":
            if cols:
                raise _bad(
                    f"duplicate key 'col' in op {spec!r}; give multiple "
                    "columns once as col=<name>,<name>"
                )
            active_sequence = "col"
            cols.append(_parse_column_name(value, spec))
            continue
        if key == "cols":
            raise _bad(
                f"'cols' is not a valid key in op {spec!r}; give columns as "
                "col=<name>"
            )
        if key in fields:
            raise _bad(f"duplicate key {key!r} in op {spec!r}")

        decoded = _parse_inline_value(value, spec, name)
        if key in sequence_keys:
            fields[key] = [decoded]
            active_sequence = key
        else:
            fields[key] = decoded
            active_sequence = None

    if has_cols_field and not cols:
        raise _bad(f"malformed op spec {spec!r}: no columns given")
    if not has_cols_field and cols:
        raise _bad(
            f"op {name!r} config has no 'cols' field; remove col=... from "
            f"{spec!r}"
        )
    dupes = {c for c in cols if cols.count(c) > 1}
    if dupes:
        raise _bad(f"duplicate column(s) {sorted(dupes)} in op {spec!r}")
    return cols, fields


def _reject_duplicate_json_key(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook`` that rejects duplicate JSON object keys."""
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise _bad(f"duplicate key {key!r} in --kwargs JSON object")
        obj[key] = value
    return obj


def _canonical_fields(
    pairs: list[tuple[str, Any]], *, where: str
) -> dict[str, Any]:
    """Canonicalise ``col``/``cols`` aliases and reject duplicate keys."""
    fields: dict[str, Any] = {}
    for key, value in pairs:
        canonical = _canonical_kwarg_key(key)
        if canonical in fields:
            raise _bad(f"duplicate key {key!r} in {where}")
        fields[canonical] = value
    return fields


def _parse_op_kwargs(raw: str) -> tuple[str, dict[str, Any]]:
    """Parse one ``--kwargs`` value into ``(op name, config fields)``."""
    name, sep, body = raw.partition(":")
    name = name.strip()
    body = body.strip()
    if not sep or not name:
        raise _bad(
            f"--kwargs expects '<op>:<body>', got {raw!r}; "
            "e.g. --kwargs 'filter-in:{\"vals\": [\"en\", \"de\"]}'"
        )
    if not body:
        raise _bad(f"--kwargs has an empty body for op {name!r}")

    if body.startswith("{"):
        try:
            data = json.loads(body, object_pairs_hook=_reject_duplicate_json_key)
        except json.JSONDecodeError as exc:
            raise _bad(
                f"invalid JSON object in --kwargs {raw!r}: {exc}"
            ) from None
        if not isinstance(data, dict):
            raise _bad(f"--kwargs object for op {name!r} is not a JSON object")
        return name, _canonical_fields(
            list(data.items()), where=f"--kwargs for op {name!r}"
        )

    pairs: list[tuple[str, Any]] = []
    for piece in _split_top_level(body):
        token = piece.strip()
        if not token:
            continue
        if "=" not in token:
            raise _bad(
                f"--kwargs expects comma-separated key=value pairs for op "
                f"{name!r}, got {token!r}"
            )
        key, _, value = token.partition("=")
        key = key.strip()
        if not key:
            raise _bad(f"--kwargs has an empty key in {token!r}")
        pairs.append(
            (
                key,
                _parse_kwarg_value(value.strip(), f"--kwargs for op {name!r}"),
            )
        )
    return name, _canonical_fields(
        pairs, where=f"--kwargs for op {name!r}"
    )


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


def _load_config_model(
    registry: OpRegistry, ref: OpRef, spec: str
) -> type[BaseModel]:
    """Load the op class and return its declared pydantic config model."""
    from pydantic import BaseModel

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
    return config_cls


def _resolve_config(
    registry: OpRegistry,
    ref: OpRef,
    config_cls: type[BaseModel],
    spec: str,
    raw: dict[str, Any],
) -> tuple[OpStep, str]:
    """Validate ``raw`` against the op config, build the step and its stage."""
    from pydantic import ValidationError

    from neurogen.data.preprocess.steps import OpStep

    try:
        config = config_cls.model_validate(raw)
    except ValidationError as exc:
        raise _bad(_format_validation_error(exc, config_cls, spec)) from None
    cls = registry.load_class(ref)
    return (
        OpStep(
            op=ref.name,
            module=ref.module,
            cls=ref.cls,
            config=config.model_dump(mode="json"),
        ),
        str(getattr(cls, "stage", "partition")),
    )


class _ParsedOp:
    """One resolved ``--op`` spec with its raw (unvalidated) config."""

    def __init__(
        self,
        *,
        spec: str,
        ref: OpRef,
        config_cls: type[BaseModel],
        config: dict[str, Any],
    ) -> None:
        self.spec = spec
        self.ref = ref
        self.config_cls = config_cls
        self.config = config
        self.kwargs_keys: set[str] = set()
        self.op_keys: set[str] = set(config)


def _apply_op_kwargs(
    parsed: list[_ParsedOp], kwargs_specs: list[tuple[str, dict[str, Any]]]
) -> None:
    """Merge scoped ``--kwargs`` bodies into their unique target ops."""
    for name, fields in kwargs_specs:
        matches = [item for item in parsed if item.ref.name == name]
        if not matches:
            raise _bad(
                f"--kwargs target {name!r} does not match any --op in the "
                "pipeline; date-generated steps are not --kwargs targets. "
                "--kwargs must name exactly one op that is present"
            )
        if len(matches) > 1:
            raise _bad(
                f"--kwargs target {name!r} matches {len(matches)} ops in the "
                "pipeline; --kwargs must name an op that appears exactly once"
            )
        target = matches[0]
        for key, value in fields.items():
            if key in target.kwargs_keys:
                raise _bad(
                    f"duplicate key {key!r} across --kwargs calls for op "
                    f"{name!r}"
                )
            if key in target.op_keys:
                raise _bad(
                    f"duplicate key {key!r} for op {name!r}: supplied by both "
                    "--op and --kwargs"
                )
            target.config[key] = value
            target.kwargs_keys.add(key)


def _merge_op_dict_kwargs(
    inline: Any,
    flag_kwargs: dict[str, Any],
    *,
    op_name: str,
    field: str,
    flag: str,
) -> dict[str, Any]:
    """Merge global dict kwargs, rejecting silent per-op overrides."""
    inline_dict = inline if isinstance(inline, dict) else {}
    overlap = sorted(set(inline_dict) & set(flag_kwargs))
    if overlap:
        raise _bad(
            f"duplicate {field} key(s) {overlap} for op {op_name!r}: supplied "
            f"by both --op/--kwargs and {flag}"
        )
    return {**inline_dict, **flag_kwargs}


def _parse_ops(
    ops: list[str],
    *,
    registry: OpRegistry | None = None,
    op_kwargs: list[str] | None = None,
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

    op_kwargs = op_kwargs or []
    tokeniser_kwargs = tokeniser_kwargs or []
    embedder_kwargs = embedder_kwargs or []

    merged_tokeniser_kwargs = _merge_kwargs(tokeniser_kwargs, "--tokeniser-kwargs")
    merged_embedder_kwargs = _merge_kwargs(embedder_kwargs, "--embedder-kwargs")

    parsed: list[_ParsedOp] = []
    for spec in ops:
        if ":" not in spec:
            raise _bad(f"malformed op spec {spec!r}: expected '<op>:<colspec>'")
        name, _, body = spec.partition(":")
        name = name.strip()
        if not body.strip():
            raise _bad(f"malformed op spec {spec!r}: empty column specification")

        try:
            ref = registry.resolve(name)
        except ValueError as exc:
            raise _bad(str(exc)) from None
        config_cls = _load_config_model(registry, ref, spec)
        sequence_keys = _sequence_keys(config_cls)
        has_cols_field = "cols" in config_cls.model_fields
        cols, raw = _parse_op_tokens(
            name,
            spec,
            body,
            sequence_keys,
            has_cols_field=has_cols_field,
        )
        config = dict(raw)
        if has_cols_field:
            config["cols"] = cols
        parsed.append(
            _ParsedOp(
                spec=spec,
                ref=ref,
                config_cls=config_cls,
                config=config,
            )
        )

    _apply_op_kwargs(parsed, [_parse_op_kwargs(raw) for raw in op_kwargs])

    steps: list[OpStep] = []
    has_tokenise = False
    has_embed = False
    partition_op: str | None = None

    for item in parsed:
        config = dict(item.config)
        if item.ref.name == "tokenise":
            has_tokenise = True
            if merged_tokeniser_kwargs:
                config["tokeniser_kwargs"] = _merge_op_dict_kwargs(
                    config.get("tokeniser_kwargs"),
                    merged_tokeniser_kwargs,
                    op_name=item.ref.name,
                    field="tokeniser_kwargs",
                    flag="--tokeniser-kwargs",
                )
        elif item.ref.name == "embed":
            has_embed = True
            if merged_embedder_kwargs:
                config["embedder_kwargs"] = _merge_op_dict_kwargs(
                    config.get("embedder_kwargs"),
                    merged_embedder_kwargs,
                    op_name=item.ref.name,
                    field="embedder_kwargs",
                    flag="--embedder-kwargs",
                )

        step, stage = _resolve_config(
            registry, item.ref, item.config_cls, item.spec, config
        )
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
