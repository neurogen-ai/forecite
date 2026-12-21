"""Locally built single-byte tokenizer (Rust ``tokenizers`` backend).

Token ids ``0..255`` are the raw UTF-8 byte values, so the vocabulary is exact
and OOV-free; ``256``/``257``/``258`` are BOS/EOS/PAD and ``259`` is the mask
token used by masked-language-model objectives. Encoding runs in Rust through
:class:`~transformers.PreTrainedTokenizerFast`.

Decoding follows ByT5's byte tokenizer: ordinary tokens are translated back to
their byte values, the whole sequence is joined into one byte string, and only
then decoded as UTF-8. Decoding token-by-token would turn every incomplete
UTF-8 sequence into a replacement character or drop it, so the sequence-level
join is load-bearing.

There is no Hugging Face Hub tokenizer with this layout; it is assembled here
from ``tokenizers`` primitives. The one subtlety is the vocabulary order:
``ByteLevel`` uses GPT-2's byte -> unicode permutation, so the vocab is built
through the inverse of :func:`bytes_to_unicode` to make token id == byte value.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

BYTE_VOCAB_SIZE = 256
BOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"
PAD_TOKEN = "<pad>"
BOS_TOKEN_ID = 256
EOS_TOKEN_ID = 257
PAD_TOKEN_ID = 258
MASK_TOKEN = "<mask>"
MASK_TOKEN_ID = 259
VOCAB_SIZE = 260
TOKENIZER_NAME = "single_byte"


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte -> unicode mapping (the ``ByteLevel`` alphabet).

    Byte values that map to a printable ASCII/Latin-1 character keep it; the
    remaining values are shifted into the ``U+0100`` range so every byte has a
    distinct, printable codepoint. ``ByteLevel`` applies this same mapping
    internally, so inverting it aligns token ids with byte values.
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codepoints = printable[:]
    offset = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            codepoints.append(256 + offset)
            offset += 1
    return dict(zip(printable, (chr(codepoint) for codepoint in codepoints)))


_BYTE_TO_CHAR = bytes_to_unicode()
_CHAR_TO_BYTE = {char: byte for byte, char in _BYTE_TO_CHAR.items()}


class SingleByteTokenizer(PreTrainedTokenizerFast):
    """Fast single-byte tokenizer with a sequence-level UTF-8 decoder.

    The inherited fast decoder already does this in Rust, but this tokenizer is
    the direct counterpart of ``pl.Binary.cast(pl.String)``: ordinary ids are
    bytes, so decoding is one byte-join followed by one UTF-8 decode. Keeping
    that explicit makes the invariant visible and avoids a token-level decode
    silently corrupting multi-byte characters.

    Special tokens keep their literal text when they are not skipped, matching
    the fast-tokenizer contract.
    """

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        """Join byte-valued tokens, then decode the sequence as UTF-8."""
        byte_string = bytearray()
        for token in tokens:
            if token in self.added_tokens_encoder:
                byte_string.extend(token.encode("utf-8"))
                continue
            for char in token:
                byte = _CHAR_TO_BYTE.get(char)
                if byte is None:
                    # An added/special token character outside the ByteLevel
                    # alphabet keeps its literal UTF-8 bytes.
                    byte_string.extend(char.encode("utf-8"))
                else:
                    byte_string.append(byte)
        return bytes(byte_string).decode("utf-8", errors="ignore")

    def _decode(
        self,
        token_ids: int | list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool | None = None,
        **kwargs: Any,
    ) -> str:
        self._decode_use_source_tokenizer = kwargs.pop("use_source_tokenizer", False)

        if isinstance(token_ids, int):
            token_ids = [token_ids]
        tokens = self.convert_ids_to_tokens(
            token_ids, skip_special_tokens=skip_special_tokens
        )
        text = self.convert_tokens_to_string(tokens)

        clean_up_tokenization_spaces = (
            clean_up_tokenization_spaces
            if clean_up_tokenization_spaces is not None
            else self.clean_up_tokenization_spaces
        )
        if clean_up_tokenization_spaces:
            return self.clean_up_tokenization(text)
        return text

    def save_pretrained(
        self, save_directory: str | Path, **kwargs: Any
    ) -> tuple[str, ...]:
        """Save a standard fast-tokenizer artefact.

        The on-disk Rust ``ByteLevel`` decoder produces the same text as this
        class, so tagging the artefact as ``PreTrainedTokenizerFast`` keeps
        ``AutoTokenizer.from_pretrained`` working without registering this
        project-local class.
        """
        files = super().save_pretrained(save_directory, **kwargs)
        config_path = Path(save_directory) / "tokenizer_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["tokenizer_class"] = "PreTrainedTokenizerFast"
        config_path.write_text(
            json.dumps(config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return files


def build_single_byte_tokenizer() -> SingleByteTokenizer:
    """Build the byte-level tokenizer whose ids ``0..255`` are byte values.

    A no-merge BPE over the ``ByteLevel`` pre-tokenizer is exactly one token
    per byte. The ``TemplateProcessing`` post-processor is what makes
    ``add_special_tokens=True`` insert BOS/EOS; without it a base
    ``PreTrainedTokenizerFast`` silently ignores the special tokens.
    """
    vocab: dict[str, int] = {_BYTE_TO_CHAR[b]: b for b in range(BYTE_VOCAB_SIZE)}
    vocab[BOS_TOKEN] = BOS_TOKEN_ID
    vocab[EOS_TOKEN] = EOS_TOKEN_ID
    vocab[PAD_TOKEN] = PAD_TOKEN_ID
    vocab[MASK_TOKEN] = MASK_TOKEN_ID

    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token=PAD_TOKEN))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.post_processor = processors.TemplateProcessing(
        single=f"{BOS_TOKEN} $A {EOS_TOKEN}",
        special_tokens=[
            (BOS_TOKEN, BOS_TOKEN_ID),
            (EOS_TOKEN, EOS_TOKEN_ID),
            (MASK_TOKEN, MASK_TOKEN_ID),
        ],
    )

    return SingleByteTokenizer(
        tokenizer_object=backend,
        bos_token=BOS_TOKEN,
        eos_token=EOS_TOKEN,
        pad_token=PAD_TOKEN,
        mask_token=MASK_TOKEN,
        unk_token=PAD_TOKEN,
        clean_up_tokenization_spaces=False,
    )
