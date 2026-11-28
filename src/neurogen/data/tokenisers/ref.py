"""Tokeniser reference parsing.

A tokeniser is selected with a reference of the form ``<scheme>:<name>``:

- ``builtin:name`` - a tokeniser assembled from code in
  :mod:`data.tokenisers` (for example ``single_byte_level``), with no Hub
  download.
- ``local:name``   - the tokeniser artefact of a model registered with
  :mod:`data.preprocess.models` (the local ``ModelStore`` registry).
- ``hf:name``      - a Hugging Face id or filesystem path.

A bare name with no colon defaults to the ``hf`` scheme, so existing keys such
as ``modernbert-base`` keep working. A bare name that matches a builtin builder
is resolved to ``builtin`` by :func:`data.tokenisers.resolve_tokenizer`; the
parser itself stays unaware of the builder table.

Import-light: this module has no third-party imports so CLI code can parse
references without the ML stacks.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "BANNED_NAME_CHARS",
    "BUILTIN_SCHEME",
    "DEFAULT_SCHEME",
    "HF_SCHEME",
    "LOCAL_SCHEME",
    "SCHEMES",
    "TokeniserRef",
    "parse_tokeniser_ref",
]

HF_SCHEME: str = "hf"
LOCAL_SCHEME: str = "local"
BUILTIN_SCHEME: str = "builtin"

SCHEMES: tuple[str, ...] = (HF_SCHEME, LOCAL_SCHEME, BUILTIN_SCHEME)
DEFAULT_SCHEME: str = HF_SCHEME

# Characters that may not appear in a builtin or local name. The colon is the
# reference separator; the path/quote characters are rejected so a name is a
# single unambiguous token that survives metadata JSON and CLI use. Hugging
# Face ids may contain "/" (for example "openai/gpt-oss-120b"), so the hf
# scheme skips this validation.
BANNED_NAME_CHARS: tuple[str, ...] = (":", "/", "\\", '"', "'")


@dataclass(frozen=True)
class TokeniserRef:
    """A parsed tokeniser reference: a scheme plus a tokeniser name."""

    scheme: str
    name: str

    @property
    def reference(self) -> str:
        """Return the canonical ``<scheme>:<name>`` string."""
        return f"{self.scheme}:{self.name}"


def _valid_schemes() -> str:
    return ", ".join(SCHEMES)


def _banned_display() -> str:
    return ", ".join(repr(ch) for ch in BANNED_NAME_CHARS)


def _validate_name(scheme: str, name: str, reference: str) -> None:
    if scheme not in (BUILTIN_SCHEME, LOCAL_SCHEME):
        return
    if not name:
        raise ValueError(
            f"Tokeniser reference {reference!r} is missing a name after scheme "
            f"{scheme!r}: expected '<scheme>:<name>' with a scheme in "
            f"{_valid_schemes()}."
        )
    for char in BANNED_NAME_CHARS:
        if char in name:
            raise ValueError(
                f"Invalid character {char!r} in {scheme} tokeniser name {name!r} "
                f"from reference {reference!r}; banned characters: "
                f"{_banned_display()}."
            )


def parse_tokeniser_ref(reference: str) -> TokeniserRef:
    """Parse ``<scheme>:<name>``; a bare name defaults to :data:`DEFAULT_SCHEME`.

    Raises :class:`ValueError` with a specific message for every malformed
    input: empty input, an unknown scheme, a missing name after a scheme, or an
    extra colon inside the name.
    """
    text = reference.strip()
    if not text:
        raise ValueError(
            f"Empty tokeniser reference {reference!r}: expected '<scheme>:<name>' "
            f"with a scheme in {_valid_schemes()}."
        )

    if ":" not in text:
        return TokeniserRef(scheme=DEFAULT_SCHEME, name=text)

    scheme, _, name = text.partition(":")
    scheme = scheme.strip()
    name = name.strip()

    if scheme not in SCHEMES:
        raise ValueError(
            f"Unknown tokeniser scheme {scheme!r} in reference {reference!r}: "
            f"expected '<scheme>:<name>' with a scheme in {_valid_schemes()}."
        )
    if not name:
        raise ValueError(
            f"Tokeniser reference {reference!r} is missing a name after scheme "
            f"{scheme!r}: expected '<scheme>:<name>' with a scheme in "
            f"{_valid_schemes()}."
        )
    if ":" in name:
        raise ValueError(
            f"Unexpected ':' in tokeniser name {name!r} from reference "
            f"{reference!r}: expected exactly one '<scheme>:<name>' separator "
            f"with a scheme in {_valid_schemes()}."
        )
    _validate_name(scheme, name, reference)
    return TokeniserRef(scheme=scheme, name=name)
