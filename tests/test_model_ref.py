"""Tests for embedder model reference parsing, validation and dispatch."""

from __future__ import annotations

import pytest

from neurogen.data.preprocess.embed import get_embedder
from neurogen.data.preprocess.model_ref import (
    BANNED_NAME_CHARS,
    DEFAULT_SCHEME,
    SCHEMES,
    ModelRef,
    parse_model_ref,
    validate_model_name,
)


def test_scheme_constants() -> None:
    assert SCHEMES == ("hf", "local", "tf")
    assert DEFAULT_SCHEME == "hf"
    assert set(BANNED_NAME_CHARS) == {":", "/", "\\", '"', "'"}


def test_bare_name_defaults_to_hf() -> None:
    ref = parse_model_ref("modernbert-base")
    assert ref == ModelRef(scheme="hf", name="modernbert-base")
    assert ref.reference == "hf:modernbert-base"


@pytest.mark.parametrize(
    ("reference", "scheme", "name"),
    [
        ("hf:gpt-oss-120b", "hf", "gpt-oss-120b"),
        ("local:rhlm-small", "local", "rhlm-small"),
        ("tf:some-model", "tf", "some-model"),
    ],
)
def test_explicit_scheme(reference: str, scheme: str, name: str) -> None:
    ref = parse_model_ref(reference)
    assert (ref.scheme, ref.name) == (scheme, name)
    assert ref.reference == reference


def test_whitespace_is_stripped() -> None:
    assert parse_model_ref("  local:name  ") == ModelRef("local", "name")
    assert parse_model_ref("  name  ") == ModelRef("hf", "name")


@pytest.mark.parametrize("reference", ["", "   "])
def test_empty_reference_fails(reference: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        parse_model_ref(reference)
    message = str(excinfo.value)
    assert "Empty model reference" in message
    assert "<scheme>:<name>" in message
    assert "hf, local, tf" in message


def test_unknown_scheme_fails() -> None:
    with pytest.raises(ValueError) as excinfo:
        parse_model_ref("bogus:x")
    message = str(excinfo.value)
    assert "Unknown model scheme 'bogus'" in message
    assert "bogus:x" in message
    assert "<scheme>:<name>" in message
    assert "hf, local, tf" in message


def test_missing_name_fails() -> None:
    with pytest.raises(ValueError) as excinfo:
        parse_model_ref("local:")
    message = str(excinfo.value)
    assert "missing a name" in message
    assert "local:" in message
    assert "<scheme>:<name>" in message
    assert "hf, local, tf" in message


def test_extra_colon_in_name_fails() -> None:
    with pytest.raises(ValueError) as excinfo:
        parse_model_ref("local:a:b")
    message = str(excinfo.value)
    assert "Unexpected ':'" in message
    assert "local:a:b" in message
    assert "<scheme>:<name>" in message
    assert "hf, local, tf" in message


@pytest.mark.parametrize("char", [":", "/", "\\", '"', "'"])
def test_validate_model_name_bans_character(char: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        validate_model_name(f"bad{char}name")
    message = str(excinfo.value)
    assert "Invalid character" in message
    assert repr(char) in message
    assert repr(f"bad{char}name") in message
    assert "banned characters" in message


def test_validate_model_name_rejects_empty() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        validate_model_name("")


def test_validate_model_name_accepts_clean_name() -> None:
    validate_model_name("rhlm-small")


# ---- scheme dispatch through get_embedder ----


def test_get_embedder_unknown_local_reports_model_store_error() -> None:
    with pytest.raises(ValueError, match="Unknown model 'definitely-missing'"):
        get_embedder("local:definitely-missing")


def test_get_embedder_local_banned_character_fails_loudly() -> None:
    with pytest.raises(ValueError, match="Invalid character '/"):
        get_embedder("local:bad/name")


def test_get_embedder_hf_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    # Mark the HF implementation as loaded so dispatch is testable without
    # importing torch; register a dummy under the hf registry.
    import neurogen.data.preprocess.embed as embed_mod

    monkeypatch.setattr(embed_mod, "_HF_LOADED", True)

    @embed_mod.register_embedder("unit-dummy")
    class _Dummy:
        output_shape = (1,)

        def encode(self, texts: list[str]) -> list[list[float]]:
            return [[0.0] for _ in texts]

    assert isinstance(get_embedder("hf:unit-dummy"), _Dummy)
    # A bare name defaults to the hf scheme and reaches the same registry.
    assert isinstance(get_embedder("unit-dummy"), _Dummy)


def test_get_embedder_unknown_hf_reports_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neurogen.data.preprocess.embed as embed_mod

    monkeypatch.setattr(embed_mod, "_HF_LOADED", True)
    with pytest.raises(ValueError, match="Unknown hf embedder 'definitely-not-registered'"):
        get_embedder("definitely-not-registered")


def test_get_embedder_tf_scheme_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="tf"):
        get_embedder("tf:some-model")
