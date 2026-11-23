"""Contract tests for the local single-byte-level tokenizer.

The layout is load-bearing: ``model.cfg.vocab_size``/``pad_id`` and the
cross-entropy ``ignore_index`` are set against ``259``/``258``, so these tests
pin the id == byte invariant and the fast-tokenizer round trip.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from data.tokenisers import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    TOKENIZER_NAME,
    VOCAB_SIZE,
    build_single_byte_level_tokenizer,
    bytes_to_unicode,
    is_local_tokenizer,
    resolve_tokenizer,
)


@pytest.fixture()
def tokenizer() -> PreTrainedTokenizerFast:
    return build_single_byte_level_tokenizer()


def test_layout_constants(tokenizer: PreTrainedTokenizerFast) -> None:
    assert len(tokenizer) == VOCAB_SIZE == 259
    assert tokenizer.bos_token_id == BOS_TOKEN_ID == 256
    assert tokenizer.eos_token_id == EOS_TOKEN_ID == 257
    assert tokenizer.pad_token_id == PAD_TOKEN_ID == 258
    assert tokenizer.is_fast


def test_bytes_to_unicode_matches_canonical_gpt2() -> None:
    """Non-circular anchor points for the GPT-2 byte -> unicode mapping."""
    byte_to_char = bytes_to_unicode()
    assert len(byte_to_char) == 256
    assert byte_to_char[0] == "\u0100"  # Ā
    assert byte_to_char[32] == "\u0120"  # Ġ
    assert byte_to_char[127] == "\u0121"  # ġ
    assert byte_to_char[255] == "\u00ff"  # ÿ


def test_token_ids_equal_byte_values(tokenizer: PreTrainedTokenizerFast) -> None:
    byte_to_char = bytes_to_unicode()
    for byte in range(256):
        assert tokenizer.convert_tokens_to_ids(byte_to_char[byte]) == byte


def test_is_local_tokenizer_dispatch() -> None:
    assert is_local_tokenizer(TOKENIZER_NAME)
    assert is_local_tokenizer("single-byte-level")
    assert not is_local_tokenizer("openai/gpt-oss-120b")


def test_encoding_is_the_utf8_bytes(tokenizer: PreTrainedTokenizerFast) -> None:
    for text in ["Hello, world", "héllo wörld", "日本語", "a b\tc\n"]:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        assert ids == list(text.encode("utf-8"))


def test_lossless_roundtrip(tokenizer: PreTrainedTokenizerFast) -> None:
    for text in ["", "hello", "héllo wörld", "日本語", "0 ✓ \t", "".join(chr(i) for i in range(1, 128))]:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        decoded = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        assert decoded == text


def test_bos_eos_inserted_on_add_special_tokens(
    tokenizer: PreTrainedTokenizerFast,
) -> None:
    ids = tokenizer("hi", add_special_tokens=True)["input_ids"]
    assert ids[0] == BOS_TOKEN_ID
    assert ids[-1] == EOS_TOKEN_ID
    assert ids[1:-1] == list("hi".encode("utf-8"))


def test_padding_uses_pad_id(tokenizer: PreTrainedTokenizerFast) -> None:
    encoded = tokenizer(
        ["a", "abc"],
        add_special_tokens=False,
        padding="max_length",
        max_length=5,
    )
    assert encoded["input_ids"][0] == [97, PAD_TOKEN_ID, PAD_TOKEN_ID, PAD_TOKEN_ID, PAD_TOKEN_ID]
    assert encoded["attention_mask"][0] == [1, 0, 0, 0, 0]


def test_save_and_reload_from_disk(
    tokenizer: PreTrainedTokenizerFast, tmp_path
) -> None:
    tokenizer.save_pretrained(tmp_path)
    reloaded = AutoTokenizer.from_pretrained(tmp_path, use_fast=True)

    assert isinstance(reloaded, PreTrainedTokenizerFast)
    assert reloaded.is_fast
    assert len(reloaded) == VOCAB_SIZE
    assert reloaded.pad_token_id == PAD_TOKEN_ID

    text = "héllo ✓"
    ids = reloaded(text)["input_ids"]
    assert ids[0] == BOS_TOKEN_ID
    assert ids[-1] == EOS_TOKEN_ID
    assert reloaded.decode(ids[1:-1], clean_up_tokenization_spaces=False) == text


@pytest.mark.parametrize("name", [TOKENIZER_NAME, "single-byte-level"])
def test_resolve_tokenizer_returns_local_build(name: str) -> None:
    resolved = resolve_tokenizer(name)
    assert isinstance(resolved, PreTrainedTokenizerFast)
    assert resolved.pad_token_id == PAD_TOKEN_ID
    assert len(resolved) == VOCAB_SIZE


def test_resolve_tokenizer_falls_back_to_auto() -> None:
    with patch(
        "data.tokenisers.AutoTokenizer.from_pretrained", return_value="sentinel"
    ) as mocked:
        result = resolve_tokenizer("some/hf-tokenizer", cache_dir="/cache")

    assert result == "sentinel"
    mocked.assert_called_once_with("some/hf-tokenizer", cache_dir="/cache")
