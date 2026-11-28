"""Tests for the tokeniser disk cache and the shared ``load_tokenizer``.

Only Hugging Face tokenisers are cached; builtin and ``local:`` tokenisers must
never be written. The cache lives under ``FORECITE_CACHE_DIR`` so tests point it
at a temp dir and never touch the repository.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from neurogen.data.tokenisers import build_single_byte_level_tokenizer, load_tokenizer
from neurogen.data.tokenisers.cache import (
    TOKENISER_CACHE_SUBDIR,
    tokeniser_cache_dir,
    tokeniser_cache_path,
)


@pytest.fixture(autouse=True)
def cache_root(tmp_path, monkeypatch):
    """Isolate the cache root so no test writes into the repository."""
    root = tmp_path / "cache"
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(root))
    return root


def test_cache_dir_is_under_forecite_cache_dir(cache_root) -> None:
    assert tokeniser_cache_dir() == cache_root / TOKENISER_CACHE_SUBDIR


def test_cache_path_sanitises_separators() -> None:
    path = tokeniser_cache_path("hf:openai/gpt-oss-120b")
    assert path.parent == tokeniser_cache_dir()
    assert path.name == "hf__openai__gpt-oss-120b"
    # A bare Hub id and its explicit hf: form share one cache entry.
    assert path == tokeniser_cache_path("openai/gpt-oss-120b")


def test_builtin_load_writes_nothing_to_cache() -> None:
    tokenizer = load_tokenizer("builtin:single_byte_level")
    assert isinstance(tokenizer, PreTrainedTokenizerFast)
    assert not tokeniser_cache_dir().exists()


def test_bare_builtin_alias_writes_nothing_to_cache() -> None:
    tokenizer = load_tokenizer("single_byte_level")
    assert isinstance(tokenizer, PreTrainedTokenizerFast)
    assert not tokeniser_cache_dir().exists()


def test_hf_load_caches_then_reuses() -> None:
    real = build_single_byte_level_tokenizer()
    cache_path = tokeniser_cache_path("hf:demo/tokenizer")

    with patch(
        "neurogen.data.tokenisers.cache.AutoTokenizer.from_pretrained",
        return_value=real,
    ) as download:
        first = load_tokenizer("hf:demo/tokenizer")

    assert first is real
    download.assert_called_once_with("demo/tokenizer")
    assert cache_path.exists()
    assert any(cache_path.iterdir())

    real_from = AutoTokenizer.from_pretrained
    with patch(
        "neurogen.data.tokenisers.cache.AutoTokenizer.from_pretrained",
        side_effect=real_from,
    ) as reload_mock:
        second = load_tokenizer("hf:demo/tokenizer")

    reload_mock.assert_called_once_with(cache_path)
    assert isinstance(second, PreTrainedTokenizerFast)


def test_hf_load_passes_kwargs_on_download() -> None:
    real = build_single_byte_level_tokenizer()
    with patch(
        "neurogen.data.tokenisers.cache.AutoTokenizer.from_pretrained",
        return_value=real,
    ) as download:
        load_tokenizer("hf:demo/tokenizer", cache_dir="/cache")

    download.assert_called_once_with("demo/tokenizer", cache_dir="/cache")


def test_hf_load_with_kwargs_bypasses_disk_cache() -> None:
    real = build_single_byte_level_tokenizer()
    cache_path = tokeniser_cache_path("hf:demo/tokenizer")

    with patch(
        "neurogen.data.tokenisers.cache.AutoTokenizer.from_pretrained",
        return_value=real,
    ) as download:
        result = load_tokenizer("hf:demo/tokenizer", use_fast=False)

    assert result is real
    download.assert_called_once_with("demo/tokenizer", use_fast=False)
    assert not cache_path.exists()


def test_local_loads_artefact_without_caching(tmp_path) -> None:
    artefact = tmp_path / "artefact"
    build_single_byte_level_tokenizer().save_pretrained(artefact)

    class _FakeStore:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def tokenizer_path(self, name: str):
            assert name == "demo"
            return artefact

    with patch("neurogen.data.preprocess.models.ModelStore", _FakeStore):
        tokenizer = load_tokenizer("local:demo")

    assert isinstance(tokenizer, PreTrainedTokenizerFast)
    assert not tokeniser_cache_dir().exists()
