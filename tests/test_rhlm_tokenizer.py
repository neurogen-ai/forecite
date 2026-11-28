"""Torch-free tests for the RHLM tokenizer wrapper.

``src/neurogen/models/rhlm_tokenizer.py`` is import-light on its own, but
importing it as ``neurogen.models.rhlm_tokenizer`` executes the heavy
``models`` package __init__. Load the file directly so the wrapper can be
tested without torch.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "neurogen" / "models" / "rhlm_tokenizer.py"
)


def _load_wrapper_type():
    spec = importlib.util.spec_from_file_location("_test_rhlm_tokenizer", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RHLMTokenizer


RHLMTokenizer = _load_wrapper_type()


class _FakeTokenizer:
    """Minimal stand-in recording the kwargs the wrapper passes."""

    pad_token_id = 7
    eos_token = "<eos>"

    def __init__(self, rows: list[list[int]], *, with_mask: bool) -> None:
        self.rows = rows
        self.with_mask = with_mask
        self.calls: list[dict[str, Any]] = []

    def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        out: dict[str, Any] = {"input_ids": [list(row) for row in self.rows]}
        if self.with_mask:
            out["attention_mask"] = [[1] * len(row) for row in self.rows]
        return out

    def __len__(self) -> int:
        return 1234


def test_tokenize_requests_fixed_length_and_returns_ints() -> None:
    fake = _FakeTokenizer([[1, 2, 3]], with_mask=True)
    tokenizer = RHLMTokenizer(max_len=8, pad_token_id=0, _tokenizer=fake)

    ids, mask = tokenizer.tokenize(["hello"])

    assert ids == [[1, 2, 3]]
    assert mask == [[1, 1, 1]]
    call = fake.calls[-1]
    assert call["padding"] == "max_length"
    assert call["max_length"] == 8
    assert call["truncation"] is True
    assert call["add_special_tokens"] is True


def test_tokenize_derives_mask_from_pad_id_when_absent() -> None:
    fake = _FakeTokenizer([[1, 7], [2, 3]], with_mask=False)
    tokenizer = RHLMTokenizer(max_len=2, pad_token_id=7, _tokenizer=fake)

    ids, mask = tokenizer.tokenize(["a", "bb"])

    assert ids == [[1, 7], [2, 3]]
    assert mask == [[1, 0], [1, 1]]


def test_pad_token_id_and_vocab_size_come_from_tokenizer() -> None:
    fake = _FakeTokenizer([[1]], with_mask=True)
    tokenizer = RHLMTokenizer(_tokenizer=fake)

    assert tokenizer.pad_token_id == 7
    assert tokenizer.vocab_size == 1234
