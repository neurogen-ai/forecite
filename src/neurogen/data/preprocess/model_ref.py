"""Model reference parsing for the preprocess embedder argument.

An embedder is selected with a reference of the form ``<scheme>:<name>``:

- ``local:name`` - a model registered with :mod:`data.preprocess.models`
  (the local :class:`ModelStore` registry).
- ``hf:name``    - a HuggingFace embedder from the ``EMBEDDERS`` metadata
  registry and the ``_EMBEDDERS`` class registry.
- ``tf:name``    - a transformers-style loader (accepted here; the loader is
  not implemented yet).

A bare name with no colon defaults to the ``hf`` scheme, so existing keys
such as ``modernbert-base`` keep working unchanged.

Import-light: this module has no third-party imports so CLI and Modal client
code can parse references without the ML stacks.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "BANNED_NAME_CHARS",
    "DEFAULT_SCHEME",
    "SCHEMES",
    "ModelRef",
    "parse_model_ref",
    "validate_model_name",
]

SCHEMES: tuple[str, ...] = ("hf", "local", "tf")
DEFAULT_SCHEME: str = "hf"

# Characters that may not appear in a registered model name. The colon is the
# reference separator; the path/quote characters are rejected so a name is a
# single unambiguous token that survives pickling, metadata JSON and CLI use.
BANNED_NAME_CHARS: tuple[str, ...] = (":", "/", "\\", '"', "'")


@dataclass(frozen=True)
class ModelRef:
    """A parsed embedder reference: a scheme plus a model name."""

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


def parse_model_ref(reference: str) -> ModelRef:
    """Parse ``<scheme>:<name>``; a bare name defaults to :data:`DEFAULT_SCHEME`.

    Raises :class:`ValueError` with a specific message for every malformed
    input: empty input, an unknown scheme, a missing name, or an extra colon
    inside the name.
    """
    text = reference.strip()
    if not text:
        raise ValueError(
            f"Empty model reference {reference!r}: expected '<scheme>:<name>' "
            f"with a scheme in {_valid_schemes()}."
        )

    if ":" not in text:
        return ModelRef(scheme=DEFAULT_SCHEME, name=text)

    scheme, _, name = text.partition(":")
    scheme = scheme.strip()
    name = name.strip()

    if scheme not in SCHEMES:
        raise ValueError(
            f"Unknown model scheme {scheme!r} in reference {reference!r}: "
            f"expected '<scheme>:<name>' with a scheme in {_valid_schemes()}."
        )
    if not name:
        raise ValueError(
            f"Model reference {reference!r} is missing a name after scheme "
            f"{scheme!r}: expected '<scheme>:<name>' with a scheme in "
            f"{_valid_schemes()}."
        )
    if ":" in name:
        raise ValueError(
            f"Unexpected ':' in model name {name!r} from reference "
            f"{reference!r}: expected exactly one '<scheme>:<name>' separator "
            f"with a scheme in {_valid_schemes()}."
        )
    return ModelRef(scheme=scheme, name=name)


def validate_model_name(name: str) -> None:
    """Raise if ``name`` contains a banned character or is empty."""
    if not name:
        raise ValueError("Model name must not be empty.")
    for char in BANNED_NAME_CHARS:
        if char in name:
            raise ValueError(
                f"Invalid character {char!r} in model name {name!r}; "
                f"banned characters: {_banned_display()}."
            )
