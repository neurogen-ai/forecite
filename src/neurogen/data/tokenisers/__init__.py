"""Tokenizer registry: builtin (code-assembled) tokenizers plus the HF loader.

A config picks a tokenizer with a ``<scheme>:<name>`` reference
(:mod:`data.tokenisers.ref`). :func:`resolve_tokenizer` maps a reference to a
tokenizer instance; :func:`load_tokenizer` wraps it with the disk cache that
the preprocess tokenise step and the training strategy share.

- ``builtin:name`` - assembled from code in this package (for example
  ``single_byte``), with no Hub download.
- ``local:name``   - the tokenizer artefact of a model registered with
  :mod:`data.preprocess.models` (the local ``ModelStore`` registry).
- ``hf:name``      - a Hugging Face id or filesystem path
  (``AutoTokenizer.from_pretrained``).

A bare name defaults to ``hf``, except that a bare name matching a builder in
:data:`_BUILTIN_BUILDERS` resolves to ``builtin``. That bare alias is kept so
existing configs keep working.
"""

from __future__ import annotations

from typing import Any

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from .cache import load_tokenizer
from .ref import (
    BUILTIN_SCHEME,
    HF_SCHEME,
    LOCAL_SCHEME,
    TokeniserRef,
    parse_tokeniser_ref,
)
from .single_byte import (
    BOS_TOKEN,
    BOS_TOKEN_ID,
    BYTE_VOCAB_SIZE,
    EOS_TOKEN,
    EOS_TOKEN_ID,
    MASK_TOKEN,
    MASK_TOKEN_ID,
    PAD_TOKEN,
    PAD_TOKEN_ID,
    TOKENIZER_NAME,
    VOCAB_SIZE,
    SingleByteTokenizer,
    build_single_byte_tokenizer,
    bytes_to_unicode,
)

_BUILTIN_BUILDERS = {
    TOKENIZER_NAME: build_single_byte_tokenizer,
    "single-byte": build_single_byte_tokenizer,
}


def _builtin_builder(name: str):
    """Return the builder for ``name`` or raise a clear :class:`ValueError`."""
    builder = _BUILTIN_BUILDERS.get(name)
    if builder is None:
        known = ", ".join(sorted(_BUILTIN_BUILDERS))
        raise ValueError(
            f"Unknown builtin tokeniser {name!r}. Known builtins: {known}."
        )
    return builder


def _is_bare_builtin(ref: TokeniserRef, reference: str) -> bool:
    """True when a bare (no colon) reference names a builtin builder."""
    return (
        ref.scheme == HF_SCHEME
        and ":" not in reference
        and ref.name in _BUILTIN_BUILDERS
    )


def is_builtin_tokenizer(name: str) -> bool:
    """True when ``name`` selects a code-assembled builtin tokenizer.

    Covers both the explicit ``builtin:name`` scheme and the deprecated bare
    alias (a bare name that matches a builder in the table).
    """
    ref = parse_tokeniser_ref(name)
    return ref.scheme == BUILTIN_SCHEME or _is_bare_builtin(ref, name)


def resolve_tokenizer(name: str, **kwargs: Any) -> PreTrainedTokenizerBase:
    """Resolve a tokeniser reference to a tokenizer instance.

    ``builtin:`` builds from code; ``local:`` loads the ModelStore artefact;
    ``hf:`` (and bare names that are not builtin aliases) delegate to
    ``AutoTokenizer.from_pretrained`` with the given keyword arguments.
    """
    ref = parse_tokeniser_ref(name)
    if ref.scheme == BUILTIN_SCHEME or _is_bare_builtin(ref, name):
        return _builtin_builder(ref.name)()
    if ref.scheme == LOCAL_SCHEME:
        from neurogen.data.preprocess.models import ModelStore

        path = ModelStore().tokenizer_path(ref.name)
        return AutoTokenizer.from_pretrained(path, **kwargs)
    return AutoTokenizer.from_pretrained(ref.name, **kwargs)


def canonical_tokeniser_ref(reference: str) -> str:
    """Validate a tokeniser reference and return its canonical form.

    Raises :class:`ValueError` for a malformed reference (empty, unknown
    scheme, missing name, banned characters) and for an unknown ``builtin:``
    name. A bare name that matches a builtin alias canonicalises to
    ``builtin:<name>``; any other bare name canonicalises to ``hf:<name>``,
    matching :func:`resolve_tokenizer`. The validation is local (no tokeniser
    is built or downloaded), so CLI code can fail fast on a typo.
    """
    ref = parse_tokeniser_ref(reference)
    if ref.scheme == BUILTIN_SCHEME or _is_bare_builtin(ref, reference):
        _builtin_builder(ref.name)  # raises ValueError for unknown names
        return TokeniserRef(BUILTIN_SCHEME, ref.name).reference
    return ref.reference


__all__ = [
    "BOS_TOKEN",
    "BOS_TOKEN_ID",
    "BYTE_VOCAB_SIZE",
    "EOS_TOKEN",
    "EOS_TOKEN_ID",
    "MASK_TOKEN",
    "MASK_TOKEN_ID",
    "PAD_TOKEN",
    "PAD_TOKEN_ID",
    "TOKENIZER_NAME",
    "VOCAB_SIZE",
    "SingleByteTokenizer",
    "build_single_byte_tokenizer",
    "bytes_to_unicode",
    "canonical_tokeniser_ref",
    "is_builtin_tokenizer",
    "load_tokenizer",
    "resolve_tokenizer",
]
