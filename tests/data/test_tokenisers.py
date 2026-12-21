"""Contract tests for tokeniser references, the shared disk cache and the builtin.

Covers ``data.tokenisers.ref`` (reference parsing), ``data.tokenisers.cache``
(the shared ``load_tokenizer`` entry point and its cache layout),
``data.tokenisers.resolve_tokenizer``/``canonical_tokeniser_ref`` dispatch, and
the local single-byte tokenizer contract.

The byte-level layout is load-bearing: ``model.cfg.vocab_size``/``pad_id`` and
the cross-entropy ``ignore_index`` are set against ``260``/``258``, so these
tests pin the id == byte invariant, the mask token and the fast-tokenizer
round trip.

Torch-free, no network: Hub loads are replaced and the cache root always points
inside ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from neurogen.data.datasets.text_sequence_dataset import _build_bytes_per_token
from neurogen.data.tokenisers import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    MASK_TOKEN_ID,
    PAD_TOKEN_ID,
    TOKENIZER_NAME,
    VOCAB_SIZE,
    build_single_byte_tokenizer,
    bytes_to_unicode,
    canonical_tokeniser_ref,
    is_builtin_tokenizer,
    load_tokenizer,
    resolve_tokenizer,
)
from neurogen.data.tokenisers.cache import (
    TOKENISER_CACHE_SUBDIR,
    tokeniser_cache_dir,
    tokeniser_cache_path,
)
from neurogen.data.tokenisers.ref import (
    BUILTIN_SCHEME,
    DEFAULT_SCHEME,
    HF_SCHEME,
    LOCAL_SCHEME,
    SCHEMES,
    TokeniserRef,
    parse_tokeniser_ref,
)


@pytest.fixture(autouse=True)
def cache_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate the cache root so no test writes into the repository."""
    root = tmp_path / "cache"
    monkeypatch.setenv("FORECITE_CACHE_DIR", str(root))
    return root


@pytest.fixture()
def tokenizer() -> PreTrainedTokenizerFast:
    return build_single_byte_tokenizer()


class _FakeStore:
    """Stand-in for ``ModelStore`` that only resolves the tokenizer artefact."""

    def __init__(self, artefact: Path) -> None:
        self._artefact = artefact

    def __call__(self, *args, **kwargs) -> "_FakeStore":
        return self

    def tokenizer_path(self, name: str) -> Path:
        assert name == "demo"
        return self._artefact


# ---- tokeniser reference parsing ----


class TestTokeniserRefParsing:
    @pytest.mark.parametrize(
        ("reference", "scheme", "name"),
        [
            pytest.param("modernbert-base", HF_SCHEME, "modernbert-base", id="bare"),
            pytest.param(
                "hf:modernbert-base", HF_SCHEME, "modernbert-base", id="hf"
            ),
            pytest.param(
                "hf:openai/gpt-oss-120b", HF_SCHEME, "openai/gpt-oss-120b", id="hf-slash"
            ),
            pytest.param("local:rhlm-small", LOCAL_SCHEME, "rhlm-small", id="local"),
            pytest.param(
                "builtin:single_byte",
                BUILTIN_SCHEME,
                "single_byte",
                id="builtin",
            ),
        ],
    )
    def test_parse(self, reference: str, scheme: str, name: str) -> None:
        ref = parse_tokeniser_ref(reference)
        assert ref == TokeniserRef(scheme, name)
        assert ref.reference == f"{scheme}:{name}"

    def test_bare_name_defaults_to_hf(self) -> None:
        assert parse_tokeniser_ref("any-tokenizer").scheme == DEFAULT_SCHEME == HF_SCHEME

    def test_whitespace_is_trimmed(self) -> None:
        assert parse_tokeniser_ref("  builtin:single_byte  ") == TokeniserRef(
            BUILTIN_SCHEME, "single_byte"
        )

    def test_schemes_are_stable(self) -> None:
        assert SCHEMES == (HF_SCHEME, LOCAL_SCHEME, BUILTIN_SCHEME)

    @pytest.mark.parametrize(
        ("reference", "match"),
        [
            pytest.param("", "Empty tokeniser reference", id="empty"),
            pytest.param("   ", "Empty tokeniser reference", id="whitespace-only"),
            pytest.param("bogus:thing", "scheme", id="unknown-scheme"),
            pytest.param("builtin:", "missing a name", id="builtin-missing-name"),
            pytest.param("local:", "missing a name", id="local-missing-name"),
            pytest.param("local:a:b", "Unexpected ':'", id="extra-colon"),
            pytest.param("builtin:a/b", "Invalid character", id="builtin-slash"),
            pytest.param("builtin:a'b", "Invalid character", id="builtin-quote"),
            pytest.param("local:a/b", "Invalid character", id="local-slash"),
        ],
    )
    def test_malformed_reference_fails(self, reference: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            parse_tokeniser_ref(reference)


# ---- shared disk cache ----


class TestTokeniserDiskCache:
    def test_cache_dir_is_under_forecite_cache_dir(self, cache_root: Path) -> None:
        assert tokeniser_cache_dir() == cache_root / TOKENISER_CACHE_SUBDIR

    def test_cache_path_sanitises_separators(self) -> None:
        path = tokeniser_cache_path("hf:openai/gpt-oss-120b")
        assert path.parent == tokeniser_cache_dir()
        assert path.name == "hf__openai__gpt-oss-120b"
        # A bare Hub id and its explicit hf: form share one cache entry.
        assert path == tokeniser_cache_path("openai/gpt-oss-120b")

    def test_builtin_load_writes_nothing_to_cache(self) -> None:
        tokenizer = load_tokenizer("builtin:single_byte")
        assert isinstance(tokenizer, PreTrainedTokenizerFast)
        assert not tokeniser_cache_dir().exists()

    def test_bare_builtin_alias_writes_nothing_to_cache(self) -> None:
        tokenizer = load_tokenizer("single_byte")
        assert isinstance(tokenizer, PreTrainedTokenizerFast)
        assert not tokeniser_cache_dir().exists()

    def test_hf_load_caches_then_reuses(self) -> None:
        real = build_single_byte_tokenizer()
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

    def test_hf_load_passes_kwargs_on_download(self) -> None:
        real = build_single_byte_tokenizer()
        with patch(
            "neurogen.data.tokenisers.cache.AutoTokenizer.from_pretrained",
            return_value=real,
        ) as download:
            load_tokenizer("hf:demo/tokenizer", cache_dir="/cache")

        download.assert_called_once_with("demo/tokenizer", cache_dir="/cache")

    def test_hf_load_with_kwargs_bypasses_disk_cache(self) -> None:
        real = build_single_byte_tokenizer()
        cache_path = tokeniser_cache_path("hf:demo/tokenizer")

        with patch(
            "neurogen.data.tokenisers.cache.AutoTokenizer.from_pretrained",
            return_value=real,
        ) as download:
            result = load_tokenizer("hf:demo/tokenizer", use_fast=False)

        assert result is real
        download.assert_called_once_with("demo/tokenizer", use_fast=False)
        assert not cache_path.exists()

    def test_local_loads_artefact_without_caching(self, tmp_path: Path) -> None:
        artefact = tmp_path / "artefact"
        build_single_byte_tokenizer().save_pretrained(artefact)

        with patch("neurogen.data.preprocess.models.ModelStore", _FakeStore(artefact)):
            tokenizer = load_tokenizer("local:demo")

        assert isinstance(tokenizer, PreTrainedTokenizerFast)
        assert not tokeniser_cache_dir().exists()


# ---- single-byte tokenizer contract ----


class TestSingleByteTokeniser:
    def test_layout_constants(self, tokenizer: PreTrainedTokenizerFast) -> None:
        assert len(tokenizer) == VOCAB_SIZE == 260
        assert tokenizer.bos_token_id == BOS_TOKEN_ID == 256
        assert tokenizer.eos_token_id == EOS_TOKEN_ID == 257
        assert tokenizer.pad_token_id == PAD_TOKEN_ID == 258
        assert tokenizer.mask_token_id == MASK_TOKEN_ID == 259
        assert tokenizer.all_special_ids == [
            BOS_TOKEN_ID,
            EOS_TOKEN_ID,
            PAD_TOKEN_ID,
            MASK_TOKEN_ID,
        ]
        assert tokenizer.is_fast

    def test_bytes_to_unicode_matches_canonical_gpt2(self) -> None:
        """Non-circular anchor points for the GPT-2 byte -> unicode mapping."""
        byte_to_char = bytes_to_unicode()
        assert len(byte_to_char) == 256
        assert byte_to_char[0] == "\u0100"  # Ā
        assert byte_to_char[32] == "\u0120"  # Ġ
        assert byte_to_char[127] == "\u0121"  # ġ
        assert byte_to_char[255] == "\u00ff"  # ÿ

    def test_token_ids_equal_byte_values(
        self, tokenizer: PreTrainedTokenizerFast
    ) -> None:
        byte_to_char = bytes_to_unicode()
        for byte in range(256):
            assert tokenizer.convert_tokens_to_ids(byte_to_char[byte]) == byte

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("", id="empty"),
            pytest.param("Hello, world", id="ascii"),
            pytest.param("héllo wörld", id="latin-1"),
            pytest.param("日本語", id="multibyte"),
            pytest.param(
                "".join(chr(i) for i in range(1, 128)) + "0 ✓ \t\n",
                id="ascii-range-symbols-whitespace",
            ),
        ],
    )
    def test_python_utf8_bytes_roundtrip(
        self, text: str, tokenizer: PreTrainedTokenizerFast
    ) -> None:
        """Encoding and decoding both match the Python UTF-8 byte counterpart."""
        expected = text.encode("utf-8")

        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        assert ids == list(expected)
        assert bytes(ids) == expected

        decoded = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        assert decoded == expected.decode("utf-8") == text

    def test_decode_joins_the_whole_byte_sequence(
        self, tokenizer: PreTrainedTokenizerFast
    ) -> None:
        """Multi-byte characters must survive as one sequence-level decode."""
        assert tokenizer.decode([195, 169], clean_up_tokenization_spaces=False) == "é"
        assert tokenizer.convert_tokens_to_string(["Ã", "©"]) == "é"

    def test_isolated_partial_utf8_decodes_to_nothing(
        self, tokenizer: PreTrainedTokenizerFast
    ) -> None:
        assert tokenizer.decode([195], clean_up_tokenization_spaces=False) == ""
        assert tokenizer.decode([169], clean_up_tokenization_spaces=False) == ""

    def test_invalid_utf8_bytes_are_ignored(
        self, tokenizer: PreTrainedTokenizerFast
    ) -> None:
        assert tokenizer.decode([255], clean_up_tokenization_spaces=False) == ""

    def test_bos_eos_inserted_on_add_special_tokens(
        self, tokenizer: PreTrainedTokenizerFast
    ) -> None:
        ids = tokenizer("hi", add_special_tokens=True)["input_ids"]
        assert ids[0] == BOS_TOKEN_ID
        assert ids[-1] == EOS_TOKEN_ID
        assert ids[1:-1] == list("hi".encode("utf-8"))

    def test_specials_are_literal_when_not_skipped(
        self, tokenizer: PreTrainedTokenizerFast
    ) -> None:
        ids = tokenizer("hi", add_special_tokens=True)["input_ids"]
        assert (
            tokenizer.decode(
                ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            == "<s>hi</s>"
        )
        assert tokenizer.decode(ids, skip_special_tokens=True) == "hi"

    def test_padding_uses_pad_id(self, tokenizer: PreTrainedTokenizerFast) -> None:
        encoded = tokenizer(
            ["a", "abc"],
            add_special_tokens=False,
            padding="max_length",
            max_length=5,
        )
        assert encoded["input_ids"][0] == [
            97,
            PAD_TOKEN_ID,
            PAD_TOKEN_ID,
            PAD_TOKEN_ID,
            PAD_TOKEN_ID,
        ]
        assert encoded["attention_mask"][0] == [1, 0, 0, 0, 0]

    def test_mask_token_roundtrip(self, tokenizer: PreTrainedTokenizerFast) -> None:
        ids = tokenizer("<mask>", add_special_tokens=False)["input_ids"]
        assert ids == [MASK_TOKEN_ID]
        assert tokenizer.convert_tokens_to_ids("<mask>") == MASK_TOKEN_ID
        assert tokenizer.convert_ids_to_tokens(MASK_TOKEN_ID) == "<mask>"
        assert tokenizer.decode([MASK_TOKEN_ID], skip_special_tokens=False) == "<mask>"
        assert tokenizer.decode([MASK_TOKEN_ID], skip_special_tokens=True) == ""

    def test_byte_table_zeroes_mask_id(
        self, tokenizer: PreTrainedTokenizerFast
    ) -> None:
        table = _build_bytes_per_token(tokenizer, byte_level=True)
        assert len(table) >= VOCAB_SIZE
        assert table[MASK_TOKEN_ID] == 0
        for special_id in tokenizer.all_special_ids:
            assert table[special_id] == 0

    def test_save_and_reload_from_disk(
        self, tokenizer: PreTrainedTokenizerFast, tmp_path: Path
    ) -> None:
        tokenizer.save_pretrained(tmp_path)
        reloaded = AutoTokenizer.from_pretrained(tmp_path, use_fast=True)

        assert isinstance(reloaded, PreTrainedTokenizerFast)
        assert reloaded.is_fast
        assert len(reloaded) == VOCAB_SIZE
        assert reloaded.pad_token_id == PAD_TOKEN_ID
        assert reloaded.mask_token_id == MASK_TOKEN_ID
        assert MASK_TOKEN_ID in reloaded.all_special_ids

        text = "héllo ✓"
        ids = reloaded(text)["input_ids"]
        assert ids[0] == BOS_TOKEN_ID
        assert ids[-1] == EOS_TOKEN_ID
        assert reloaded.decode(ids[1:-1], clean_up_tokenization_spaces=False) == text


# ---- tokeniser dispatch ----


class TestTokeniserDispatch:
    @pytest.mark.parametrize(
        ("reference", "expected"),
        [
            pytest.param(TOKENIZER_NAME, True, id="bare-name"),
            pytest.param("single-byte", True, id="bare-hyphen-alias"),
            pytest.param("builtin:single_byte", True, id="explicit-builtin"),
            pytest.param("builtin:single-byte", True, id="explicit-alias"),
            pytest.param("openai/gpt-oss-120b", False, id="bare-hub-id"),
            pytest.param("hf:single_byte", False, id="explicit-hf"),
            pytest.param("local:single_byte", False, id="explicit-local"),
        ],
    )
    def test_is_builtin_tokenizer(self, reference: str, expected: bool) -> None:
        assert is_builtin_tokenizer(reference) is expected

    @pytest.mark.parametrize(
        ("reference", "canonical"),
        [
            pytest.param(TOKENIZER_NAME, "builtin:single_byte", id="bare-name"),
            pytest.param(
                "single-byte", "builtin:single-byte", id="bare-alias"
            ),
            pytest.param(
                "builtin:single_byte",
                "builtin:single_byte",
                id="explicit-builtin",
            ),
            pytest.param("hf:some/tokenizer", "hf:some/tokenizer", id="explicit-hf"),
            pytest.param("some/tokenizer", "hf:some/tokenizer", id="bare-hub-id"),
            pytest.param("local:demo", "local:demo", id="explicit-local"),
        ],
    )
    def test_canonical_tokeniser_ref(self, reference: str, canonical: str) -> None:
        assert canonical_tokeniser_ref(reference) == canonical

    @pytest.mark.parametrize(
        "reference",
        [
            pytest.param("builtin:definitely-not-a-tokeniser", id="unknown-builtin"),
            pytest.param("bogus:thing", id="unknown-scheme"),
            pytest.param("builtin:", id="missing-name"),
        ],
    )
    def test_canonical_tokeniser_ref_rejects_bad_reference(
        self, reference: str
    ) -> None:
        with pytest.raises(ValueError):
            canonical_tokeniser_ref(reference)

    @pytest.mark.parametrize(
        "name",
        [
            pytest.param(TOKENIZER_NAME, id="bare-name"),
            pytest.param("single-byte", id="bare-alias"),
            pytest.param("builtin:single_byte", id="explicit-builtin"),
            pytest.param("builtin:single-byte", id="explicit-alias"),
        ],
    )
    def test_resolve_returns_builtin_build(self, name: str) -> None:
        resolved = resolve_tokenizer(name)
        assert isinstance(resolved, PreTrainedTokenizerFast)
        assert resolved.pad_token_id == PAD_TOKEN_ID
        assert len(resolved) == VOCAB_SIZE

    def test_resolve_unknown_builtin_raises(self) -> None:
        with pytest.raises(ValueError, match="builtin"):
            resolve_tokenizer("builtin:definitely-not-a-tokeniser")

    def test_resolve_unknown_scheme_raises(self) -> None:
        with pytest.raises(ValueError, match="scheme"):
            resolve_tokenizer("bogus:thing")

    def test_resolve_local_scheme_uses_model_store(self, tmp_path: Path) -> None:
        build_single_byte_tokenizer().save_pretrained(tmp_path)

        with patch("neurogen.data.preprocess.models.ModelStore", _FakeStore(tmp_path)):
            resolved = resolve_tokenizer("local:demo")

        assert isinstance(resolved, PreTrainedTokenizerFast)
        assert resolved.pad_token_id == PAD_TOKEN_ID

    def test_resolve_hf_scheme_falls_back_to_auto(self) -> None:
        with patch(
            "neurogen.data.tokenisers.AutoTokenizer.from_pretrained",
            return_value="sentinel",
        ) as mocked:
            result = resolve_tokenizer("hf:some/tokenizer", cache_dir="/cache")

        assert result == "sentinel"
        mocked.assert_called_once_with("some/tokenizer", cache_dir="/cache")

    def test_resolve_bare_name_falls_back_to_auto(self) -> None:
        with patch(
            "neurogen.data.tokenisers.AutoTokenizer.from_pretrained",
            return_value="sentinel",
        ) as mocked:
            result = resolve_tokenizer("some/hf-tokenizer", cache_dir="/cache")

        assert result == "sentinel"
        mocked.assert_called_once_with("some/hf-tokenizer", cache_dir="/cache")
