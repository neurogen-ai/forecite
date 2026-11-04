"""Thin wrapper around the gpt-oss-120b tokenizer used by diffusion RHLM inference.

The transformers import is deferred to first load so importing this module
stays cheap and torch-free (docs/design/lazy-import-boundary.md). The
diffusion RHLM's ``encode`` needs fixed-length ``(input_ids, attention_mask)``
pairs; this wrapper pads and truncates to ``max_len`` so the batch always has
the shape the model's ``_encode`` expects.
"""

from __future__ import annotations

from logging import getLogger
from typing import Any

logger = getLogger(__name__)

DEFAULT_TOKENIZER_NAME = "openai/gpt-oss-120b"


class DiffusionRHLMTokenizer:
    """Fixed-length tokenizer: text -> padded ``input_ids``/``attention_mask``."""

    def __init__(
        self,
        model_name: str = DEFAULT_TOKENIZER_NAME,
        max_len: int = 128,
        pad_token_id: int = 0,
        cache_dir: str | None = None,
        _tokenizer: Any = None,
    ) -> None:
        self.model_name = model_name
        self.max_len = max_len
        self._pad_id = pad_token_id
        self.cache_dir = cache_dir
        self._tokenizer = _tokenizer

    def _ensure_loaded(self) -> Any:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            logger.info("DiffusionRHLMTokenizer: loading tokenizer %r", self.model_name)
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
            )
        pad_id = getattr(self._tokenizer, "pad_token_id", None)
        if pad_id is None and getattr(self._tokenizer, "eos_token", None) is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
            pad_id = getattr(self._tokenizer, "pad_token_id", None)
        if pad_id is not None:
            self._pad_id = int(pad_id)
        return self._tokenizer

    @property
    def pad_token_id(self) -> int:
        self._ensure_loaded()
        return int(self._pad_id)

    @property
    def vocab_size(self) -> int:
        return int(len(self._ensure_loaded()))

    def tokenize(self, texts: list[str]) -> tuple[list[list[int]], list[list[int]]]:
        """Tokenise to exactly ``max_len`` tokens per text.

        Returns ``(input_ids, attention_mask)``; the mask is 1 for real
        tokens and 0 for pad positions.
        """
        tokenizer = self._ensure_loaded()
        encoded = tokenizer(
            texts,
            add_special_tokens=True,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_attention_mask=True,
            return_tensors=None,
        )
        input_ids = [[int(t) for t in row] for row in encoded["input_ids"]]
        raw_mask = encoded.get("attention_mask")
        if raw_mask is None:
            pad_id = int(self._pad_id)
            attention_mask = [
                [0 if token == pad_id else 1 for token in row] for row in input_ids
            ]
        else:
            attention_mask = [[int(m) for m in row] for row in raw_mask]
        return input_ids, attention_mask
