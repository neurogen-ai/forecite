"""CLI op-spec parser for the preprocess app (plan 2.1, T4a).

Pure parsing: turns ordered ``--op`` values plus the clean-param
accumulators (as Typer delivers repeated options, in call order) into a
tuple of :class:`~neurogen.data.preprocess.steps.OpStep` specs.

Every op name - builtin or project - is resolved through an
:class:`~neurogen.data.preprocess.ops.OpRegistry`. Op spec format is
``<op>:<token>[,<token>...]`` where each token is either a bare column name
or a ``key=value`` pair, e.g.::

    --op "clean:text" --op "dropna:title,abstract"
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

Clean params stay as flags consumed in order via a cursor: each op resolved
as ``clean`` takes the next value from its param lists and the config
defaults apply once a list is exhausted.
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

_LANG_POLICIES = {"mark", "drop", "off"}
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
) -> OpStep:
    """Load the op class, validate ``raw`` against its config, build the step."""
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
    return OpStep(
        op=ref.name,
        module=ref.module,
        cls=ref.cls,
        config=config.model_dump(mode="json"),
    )


def _parse_ops(
    ops: list[str],
    *,
    registry: OpRegistry | None = None,
    lowercase: list[bool] | None = None,
    trim_min_chars: list[int] | None = None,
    trim_max_sigma: list[float] | None = None,
    require_terminal_period: list[bool] | None = None,
    lang_policy: list[str] | None = None,
    drop_quality: list[bool] | None = None,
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

    lowercase = lowercase or []
    trim_min_chars = trim_min_chars or []
    trim_max_sigma = trim_max_sigma or []
    require_terminal_period = require_terminal_period or []
    lang_policy = lang_policy or []
    drop_quality = drop_quality or []
    tokeniser_kwargs = tokeniser_kwargs or []
    embedder_kwargs = embedder_kwargs or []

    for value in lang_policy:
        if value not in _LANG_POLICIES:
            raise _bad(
                f"invalid --lang-policy {value!r}; "
                f"expected one of {sorted(_LANG_POLICIES)}"
            )

    merged_tokeniser_kwargs = _merge_kwargs(tokeniser_kwargs, "--tokeniser-kwargs")
    merged_embedder_kwargs = _merge_kwargs(embedder_kwargs, "--embedder-kwargs")

    steps: list[OpStep] = []
    clean_count = 0
    has_tokenise = False
    has_embed = False

    def _take(values: list[Any], i: int) -> tuple[bool, Any]:
        if i < len(values):
            return True, values[i]
        return False, None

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

        if ref.name == "clean" and len(cols) > 1:
            raise _bad(
                f"clean op takes exactly one column, got {len(cols)} in "
                f"{spec!r}; use one clean op per column"
            )

        if ref.name == "clean":
            i = clean_count
            clean_count += 1
            for key, values in (
                ("lowercase", lowercase),
                ("drop_quality", drop_quality),
                ("lang_policy", lang_policy),
                ("require_terminal_period", require_terminal_period),
            ):
                supplied, value = _take(values, i)
                if supplied:
                    config[key] = value
            min_supplied, min_chars = _take(trim_min_chars, i)
            sigma_supplied, max_sigma = _take(trim_max_sigma, i)
            if min_supplied or sigma_supplied:
                trim = dict(config.get("trim") or {})
                if min_supplied:
                    trim["min_chars"] = min_chars
                if sigma_supplied:
                    trim["max_sigma"] = max_sigma
                config["trim"] = trim
        elif ref.name == "tokenise":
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

        steps.append(_resolve_config(registry, ref, spec, config))

    # Post-walk validations.
    extras = [
        (flag, len(values))
        for flag, values in (
            ("--lowercase", lowercase),
            ("--trim-min-chars", trim_min_chars),
            ("--trim-max-sigma", trim_max_sigma),
            ("--require-terminal-period", require_terminal_period),
            ("--lang-policy", lang_policy),
            ("--drop-quality", drop_quality),
        )
        if len(values) > clean_count
    ]
    if extras:
        flag, n = extras[0]
        raise _bad(f"{flag} given {n} times but only {clean_count} clean op(s)")

    if clean_count == 0:
        supplied_clean_params = [
            (flag, values)
            for flag, values in (
                ("--lowercase", lowercase),
                ("--trim-min-chars", trim_min_chars),
                ("--trim-max-sigma", trim_max_sigma),
                ("--require-terminal-period", require_terminal_period),
                ("--lang-policy", lang_policy),
                ("--drop-quality", drop_quality),
            )
            if values
        ]
        if supplied_clean_params:
            names = ", ".join(flag for flag, _ in supplied_clean_params)
            raise _bad(f"{names} supplied before any clean op")

    if tokeniser_kwargs and not has_tokenise:
        raise _bad("--tokeniser-kwargs supplied but no tokenise op given")
    if embedder_kwargs and not has_embed:
        raise _bad("--embedder-kwargs supplied but no embed op given")

    return tuple(steps)
