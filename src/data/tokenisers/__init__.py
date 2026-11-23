"""Tokenizer registry: locally built tokenizers plus the HF fallback.

``resolve_tokenizer`` is the single selection point for the loader sites, so a
config can pick a local tokenizer by name (``model.cfg.tokenizer_name``) without
any Hub download, while every existing Hugging Face id keeps working.
"""

from __future__ import annotations

from typing import Any

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from .single_byte_level import (
    BOS_TOKEN,
    BOS_TOKEN_ID,
    BYTE_VOCAB_SIZE,
    EOS_TOKEN,
    EOS_TOKEN_ID,
    PAD_TOKEN,
    PAD_TOKEN_ID,
    TOKENIZER_NAME,
    VOCAB_SIZE,
    build_single_byte_level_tokenizer,
    bytes_to_unicode,
)

_LOCAL_BUILDERS = {
    TOKENIZER_NAME: build_single_byte_level_tokenizer,
    "single-byte-level": build_single_byte_level_tokenizer,
}


def is_local_tokenizer(name: str) -> bool:
    """True when ``name`` selects a locally built tokenizer."""
    return name in _LOCAL_BUILDERS


def resolve_tokenizer(name: str, **kwargs: Any) -> PreTrainedTokenizerBase:
    """Return a locally built tokenizer by name, else ``AutoTokenizer``.

    Local names are matched exactly; anything else is treated as a Hugging Face
    id or filesystem path and delegated to ``AutoTokenizer.from_pretrained``
    with the given keyword arguments.
    """
    builder = _LOCAL_BUILDERS.get(name)
    if builder is not None:
        return builder()
    return AutoTokenizer.from_pretrained(name, **kwargs)


__all__ = [
    "BOS_TOKEN",
    "BOS_TOKEN_ID",
    "BYTE_VOCAB_SIZE",
    "EOS_TOKEN",
    "EOS_TOKEN_ID",
    "PAD_TOKEN",
    "PAD_TOKEN_ID",
    "TOKENIZER_NAME",
    "VOCAB_SIZE",
    "build_single_byte_level_tokenizer",
    "bytes_to_unicode",
    "is_local_tokenizer",
    "resolve_tokenizer",
]
