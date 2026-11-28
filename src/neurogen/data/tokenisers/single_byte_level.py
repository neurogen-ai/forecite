"""Locally built single-byte-level tokenizer (Rust ``tokenizers`` backend).

Token ids ``0..255`` are the raw UTF-8 byte values, so the vocabulary is exact
and OOV-free; ``256``/``257``/``258`` are BOS/EOS/PAD. The Rust backend is
wrapped in :class:`~transformers.PreTrainedTokenizerFast`, so ``encode`` and
``batch_decode`` run in Rust and ``save_pretrained`` /
``AutoTokenizer.from_pretrained`` work with no Hub download and no
``trust_remote_code``.

There is no Hugging Face Hub tokenizer with this layout; it is assembled here
from ``tokenizers`` primitives. The one subtlety is the vocabulary order:
``ByteLevel`` uses GPT-2's byte -> unicode permutation, so the vocab is built
through the inverse of :func:`bytes_to_unicode` to make token id == byte value.
"""

from __future__ import annotations

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

BYTE_VOCAB_SIZE = 256
BOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"
PAD_TOKEN = "<pad>"
BOS_TOKEN_ID = 256
EOS_TOKEN_ID = 257
PAD_TOKEN_ID = 258
VOCAB_SIZE = 259
TOKENIZER_NAME = "single_byte_level"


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


def build_single_byte_level_tokenizer() -> PreTrainedTokenizerFast:
    """Build the byte-level tokenizer whose ids ``0..255`` are byte values.

    A no-merge BPE over the ``ByteLevel`` pre-tokenizer is exactly one token
    per byte. The ``TemplateProcessing`` post-processor is what makes
    ``add_special_tokens=True`` insert BOS/EOS; without it a base
    ``PreTrainedTokenizerFast`` silently ignores the special tokens.
    """
    byte_to_char = bytes_to_unicode()
    vocab: dict[str, int] = {byte_to_char[b]: b for b in range(BYTE_VOCAB_SIZE)}
    vocab[BOS_TOKEN] = BOS_TOKEN_ID
    vocab[EOS_TOKEN] = EOS_TOKEN_ID
    vocab[PAD_TOKEN] = PAD_TOKEN_ID

    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token=PAD_TOKEN))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.post_processor = processors.TemplateProcessing(
        single=f"{BOS_TOKEN} $A {EOS_TOKEN}",
        special_tokens=[(BOS_TOKEN, BOS_TOKEN_ID), (EOS_TOKEN, EOS_TOKEN_ID)],
    )

    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token=BOS_TOKEN,
        eos_token=EOS_TOKEN,
        pad_token=PAD_TOKEN,
        unk_token=PAD_TOKEN,
    )
