"""Tests for tokeniser reference parsing (torch-free)."""

from __future__ import annotations

import pytest

from neurogen.data.tokenisers.ref import (
    BUILTIN_SCHEME,
    DEFAULT_SCHEME,
    HF_SCHEME,
    LOCAL_SCHEME,
    SCHEMES,
    TokeniserRef,
    parse_tokeniser_ref,
)


@pytest.mark.parametrize(
    ("reference", "scheme", "name"),
    [
        ("modernbert-base", HF_SCHEME, "modernbert-base"),
        ("hf:modernbert-base", HF_SCHEME, "modernbert-base"),
        ("hf:openai/gpt-oss-120b", HF_SCHEME, "openai/gpt-oss-120b"),
        ("local:rhlm-small", LOCAL_SCHEME, "rhlm-small"),
        ("builtin:single_byte_level", BUILTIN_SCHEME, "single_byte_level"),
    ],
)
def test_parse_tokeniser_ref(reference: str, scheme: str, name: str) -> None:
    ref = parse_tokeniser_ref(reference)
    assert ref == TokeniserRef(scheme, name)
    assert ref.reference == f"{scheme}:{name}"


def test_bare_name_defaults_to_hf() -> None:
    assert parse_tokeniser_ref("any-tokenizer").scheme == DEFAULT_SCHEME == HF_SCHEME


def test_whitespace_is_trimmed() -> None:
    assert parse_tokeniser_ref("  builtin:single_byte_level  ") == TokeniserRef(
        BUILTIN_SCHEME, "single_byte_level"
    )


def test_schemes_are_stable() -> None:
    assert SCHEMES == (HF_SCHEME, LOCAL_SCHEME, BUILTIN_SCHEME)


@pytest.mark.parametrize("reference", ["", "   "])
def test_empty_reference_raises(reference: str) -> None:
    with pytest.raises(ValueError, match="Empty tokeniser reference"):
        parse_tokeniser_ref(reference)


def test_unknown_scheme_raises() -> None:
    with pytest.raises(ValueError, match="scheme"):
        parse_tokeniser_ref("bogus:thing")


@pytest.mark.parametrize("reference", ["builtin:", "local:"])
def test_missing_name_raises(reference: str) -> None:
    with pytest.raises(ValueError, match="missing a name"):
        parse_tokeniser_ref(reference)


def test_extra_colon_raises() -> None:
    with pytest.raises(ValueError, match="Unexpected ':'"):
        parse_tokeniser_ref("local:a:b")


@pytest.mark.parametrize("reference", ["builtin:a/b", "builtin:a'b", "local:a/b"])
def test_banned_characters_rejected_for_code_and_local(reference: str) -> None:
    with pytest.raises(ValueError, match="Invalid character"):
        parse_tokeniser_ref(reference)
