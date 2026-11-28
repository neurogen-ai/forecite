"""CLI op-spec parser for the preprocess app (plan 2.1, T4a).

Pure parsing: turns ordered ``--op`` values plus the clean-param
accumulators (as Typer delivers repeated options, in call order) into a
tuple of :class:`~src.data.preprocess.steps.PipelineStep` specs.

Op spec format is ``<kind>:<token>[,<token>...]`` where each token is either
a bare column name or a ``key=value`` pair, e.g.::

    --op "clean:text" --op "dropna:title,abstract"
    --op "tokenise:text,suffix=_tok,tokeniser=builtin:single_byte_level"
    --op "embed:text,abstract,embedder=hf:modernbert-base"
    --op "byte-encoding:title,suffix=_raw"

Keys are per kind: ``col`` (all kinds, repeatable, equivalent to a bare
column), ``suffix`` (tokenise/embed/byte-encoding; output name becomes
``<col><suffix>``), ``tokeniser`` (tokenise) and ``embedder`` (embed).
Unknown keys are rejected with a close-match suggestion.

``--tokeniser-kwargs`` and ``--embedder-kwargs`` are comma-separated
``key=value`` lists. Repeated occurrences of a flag merge into one dict
(later keys win) that applies to *every* tokenise/embed op respectively.
Values are JSON-decoded when possible, so ``batch_size=16`` is an int,
``cache=true`` a bool and ``device=cpu`` stays a string; a value that looks
like JSON but fails to parse is rejected.

Clean params stay as flags consumed in order via cursors: each clean op takes
the next value from its kind's param lists, and defaults apply once the list
is exhausted.
"""

from __future__ import annotations

import difflib
import json
from typing import TYPE_CHECKING, Any

import typer

if TYPE_CHECKING:
    from neurogen.data.preprocess.steps import PipelineStep

__all__ = ["_parse_ops"]

_KINDS = {"clean", "dropna", "tokenise", "embed", "byte-encoding"}
_LANG_POLICIES = {"mark", "drop", "off"}
_DEFAULT_EMBEDDER_KEY = "minilm"
_DEFAULT_TOKENISER = "whitespace"

#: Keys accepted per op kind. ``col`` is repeatable and equivalent to a bare
#: column token; the rest are single-instance.
_KIND_KEYS: dict[str, tuple[str, ...]] = {
    "clean": ("col",),
    "dropna": ("col",),
    "tokenise": ("col", "suffix", "tokeniser"),
    "embed": ("col", "suffix", "embedder"),
    "byte-encoding": ("col", "suffix"),
}
_SINGLE_KEYS = frozenset({"suffix", "tokeniser", "embedder"})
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


def _canonical_embedder_key(value: str) -> str:
    """Validate an embedder reference and return its canonical form.

    Fails fast with a :class:`typer.BadParameter` (not a raw ValueError) so a
    malformed ``embedder=`` value is reported at CLI parse time. Bare names
    are normalized to ``hf:<name>``.
    """
    from neurogen.data.preprocess.model_ref import parse_model_ref

    try:
        return parse_model_ref(value).reference
    except ValueError as exc:
        raise _bad(str(exc)) from None


def _canonical_tokeniser_key(value: str) -> str:
    """Validate a tokeniser reference and return its canonical form.

    Fails fast with a :class:`typer.BadParameter` (not a raw ValueError) so a
    malformed or unknown ``tokeniser=`` value is reported at CLI parse time
    instead of after the run's progress bar appears. Bare names normalise
    exactly as :func:`data.tokenisers.resolve_tokenizer` does, and
    ``builtin:`` names are checked against the builder table.
    """
    from neurogen.data.tokenisers import canonical_tokeniser_ref

    try:
        return canonical_tokeniser_ref(value)
    except ValueError as exc:
        raise _bad(str(exc)) from None


def _unknown_key(kind: str, key: str, spec: str) -> typer.BadParameter:
    valid = _KIND_KEYS[kind]
    close = difflib.get_close_matches(key, valid, n=1)
    hint = f"; did you mean {close[0]!r}?" if close else ""
    return _bad(
        f"unknown key {key!r} for op {kind!r} in {spec!r}; "
        f"valid keys: {', '.join(valid)}{hint}"
    )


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


def _parse_op_tokens(
    kind: str, spec: str, body: str
) -> tuple[list[str], dict[str, str]]:
    """Split one op body into its columns and its single-instance options."""
    cols: list[str] = []
    options: dict[str, str] = {}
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
        if key not in _KIND_KEYS[kind]:
            raise _unknown_key(kind, key, spec)
        if not value:
            raise _bad(f"empty value for key {key!r} in op {spec!r}")
        if key == "col":
            cols.append(value)
        elif key in _SINGLE_KEYS:
            if key in options:
                raise _bad(f"duplicate key {key!r} in op {spec!r}")
            options[key] = value
    if not cols:
        raise _bad(f"malformed op spec {spec!r}: no columns given")
    dupes = {c for c in cols if cols.count(c) > 1}
    if dupes:
        raise _bad(f"duplicate column(s) {sorted(dupes)} in op {spec!r}")
    return cols, options


def _parse_ops(
    ops: list[str],
    *,
    lowercase: list[bool] | None = None,
    trim_min_chars: list[int] | None = None,
    trim_max_sigma: list[float] | None = None,
    require_terminal_period: list[bool] | None = None,
    lang_policy: list[str] | None = None,
    drop_quality: list[bool] | None = None,
    tokeniser_kwargs: list[str] | None = None,
    embedder_kwargs: list[str] | None = None,
) -> tuple[PipelineStep, ...]:
    """Parse ordered op specs and param accumulators into pipeline steps.

    Raises :class:`typer.BadParameter` on any validation error.
    """
    from neurogen.data.preprocess.steps import (
        ByteEncodingStep,
        CleanStep,
        DropNaStep,
        EmbedStep,
        LengthTrim,
        TokeniseStep,
    )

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

    steps: list[PipelineStep] = []
    clean_count = 0

    def _take(values: list[Any], default: Any, i: int) -> Any:
        if i < len(values):
            return values[i]
        return default

    for spec in ops:
        if ":" not in spec:
            raise _bad(f"malformed op spec {spec!r}: expected '<kind>:<colspec>'")
        kind, _, body = spec.partition(":")
        if kind not in _KINDS:
            raise _bad(
                f"unknown op kind {kind!r} in {spec!r}; expected one of {sorted(_KINDS)}"
            )
        if not body.strip():
            raise _bad(f"malformed op spec {spec!r}: empty column specification")

        cols, options = _parse_op_tokens(kind, spec, body)
        if kind == "clean" and len(cols) > 1:
            raise _bad(
                f"clean op takes exactly one column, got {len(cols)} in {spec!r}; "
                "use one clean op per column"
            )

        if kind == "clean":
            i = clean_count
            clean_count += 1
            min_chars = _take(trim_min_chars, None, i)
            max_sigma = _take(trim_max_sigma, None, i)
            if min_chars is not None or max_sigma is not None:
                trim = LengthTrim(min_chars=min_chars, max_sigma=max_sigma)
            else:
                trim = None
            steps.append(
                CleanStep(
                    col=cols[0],
                    lowercase=_take(lowercase, False, i),
                    drop_quality=_take(drop_quality, True, i),
                    lang_policy=_take(lang_policy, "mark", i),
                    trim=trim,
                    require_terminal_period=_take(
                        require_terminal_period, False, i
                    ),
                )
            )
        elif kind == "tokenise":
            steps.append(
                TokeniseStep(
                    cols=tuple(cols),
                    tokeniser=_canonical_tokeniser_key(
                        options.get("tokeniser", _DEFAULT_TOKENISER)
                    ),
                    suffix=options.get("suffix"),
                    tokeniser_kwargs=dict(merged_tokeniser_kwargs),
                )
            )
        elif kind == "embed":
            steps.append(
                EmbedStep(
                    cols=tuple(cols),
                    embedder_key=_canonical_embedder_key(
                        options.get("embedder", _DEFAULT_EMBEDDER_KEY)
                    ),
                    embedder_kwargs=dict(merged_embedder_kwargs),
                    suffix=options.get("suffix"),
                )
            )
        elif kind == "byte-encoding":
            steps.append(ByteEncodingStep(cols=tuple(cols), suffix=options.get("suffix")))
        else:  # dropna
            steps.append(DropNaStep(cols=tuple(cols)))

    # Post-walk validations.
    extras = [
        (name, len(values))
        for name, values in (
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
        name, n = extras[0]
        raise _bad(f"{name} given {n} times but only {clean_count} clean op(s)")

    if clean_count == 0:
        supplied_clean_params = [
            (name, values)
            for name, values in (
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
            names = ", ".join(n for n, _ in supplied_clean_params)
            raise _bad(f"{names} supplied before any clean op")

    if tokeniser_kwargs and not any(isinstance(s, TokeniseStep) for s in steps):
        raise _bad("--tokeniser-kwargs supplied but no tokenise op given")
    if embedder_kwargs and not any(isinstance(s, EmbedStep) for s in steps):
        raise _bad("--embedder-kwargs supplied but no embed op given")

    return tuple(steps)
