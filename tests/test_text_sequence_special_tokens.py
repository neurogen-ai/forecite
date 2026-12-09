"""BOS/EOS injection in ``TextSequenceDataset``.

Injection is opt-in (``add_special_tokens``) and only legal for byte-encoded
``x`` columns, because the preprocess tokenise op already writes specials into
token columns. These tests cover the config surface, the dtype guard, the
row-level injection, and the cache-manifest exclusion.
"""

from __future__ import annotations

import polars as pl
import pytest
import torch
from pydantic import ValidationError

from neurogen.data.datasets.ipc_cache import POST_CACHE_FIELDS, config_manifest
from neurogen.data.datasets.text_sequence_dataset import (
    TextSequenceDataset,
    TextSequenceDatasetConfig,
    cache_manifest as text_sequence_cache_manifest,
    is_byte_encoded,
    validate_special_token_dtype,
)

BOS_ID = 256
EOS_ID = 257


class _SourceStub:
    """Minimal source handler whose identity is stable."""

    def source_identity(self) -> None:
        return None


def _config(**overrides: object) -> TextSequenceDatasetConfig:
    base: dict[str, object] = {
        "loc": "source",
        "x": ["text_bytes"],
        "max_len": 8,
        "pad_token_id": 0,
        "name": "train",
    }
    base.update(overrides)
    return TextSequenceDatasetConfig(**base)  # type: ignore[arg-type]


def _dataset_for_row(
    row: list[int],
    *,
    max_len: int = 8,
    add_special_tokens: bool = True,
    truncate_method: str = "truncate",
) -> TextSequenceDataset:
    """Minimal dataset instance: enough state for ``__getitem__`` only."""
    ds = object.__new__(TextSequenceDataset)
    ds.df_x = pl.DataFrame({"x": [row]})
    ds.as_tensor = lambda value: torch.tensor(value)  # type: ignore[method-assign]
    ds.pad = True
    ds.max_len = max_len
    ds.pad_value = 0
    ds.truncate = True
    ds.truncate_method = truncate_method
    ds.byte_align = "off"
    ds.offset = 0
    ds.add_special_tokens = add_special_tokens
    ds.bos_id = BOS_ID if add_special_tokens else None
    ds.eos_id = EOS_ID if add_special_tokens else None
    ds.return_id = False
    ds.bytes_per_token = None
    ds.special_token_ids = torch.empty(0, dtype=torch.long)
    return ds


def test_config_defaults_disable_injection() -> None:
    config = _config()

    assert config.add_special_tokens is False
    assert config.tokenizer_name is None


def test_config_rejects_specials_without_tokenizer_name() -> None:
    with pytest.raises(ValidationError, match="requires tokenizer_name"):
        _config(add_special_tokens=True)

    # Disabled injection still constructs without a tokeniser ref.
    assert _config(add_special_tokens=False).tokenizer_name is None


def test_config_rejects_misspelled_tokenizer_name() -> None:
    # Pydantic's default extra='ignore' would silently drop the key, leaving
    # tokenizer_name None; extra='forbid' names the offending key instead.
    with pytest.raises(ValidationError, match="tokeniser_name"):
        _config(tokeniser_name="builtin:single_byte_level")


def test_is_byte_encoded_accepts_binary_shapes_only() -> None:
    assert is_byte_encoded(pl.Binary)
    assert is_byte_encoded(pl.List(pl.Binary))
    assert not is_byte_encoded(pl.List(pl.Int64))
    assert not is_byte_encoded(pl.UInt16)


def test_validate_rejects_token_list_when_adding_specials() -> None:
    with pytest.raises(ValueError, match="double special tokens"):
        validate_special_token_dtype(
            pl.List(pl.Int64), add_special_tokens=True, name="train"
        )


def test_validate_allows_byte_encoded_or_disabled() -> None:
    validate_special_token_dtype(pl.Binary, add_special_tokens=True, name="train")
    validate_special_token_dtype(
        pl.List(pl.Binary), add_special_tokens=True, name="train"
    )
    validate_special_token_dtype(
        pl.List(pl.Int64), add_special_tokens=False, name="train"
    )


def test_getitem_prepends_bos_and_appends_eos() -> None:
    batch = _dataset_for_row([1, 2, 3], max_len=8)[0]

    assert batch.x.tolist() == [BOS_ID, 1, 2, 3, EOS_ID, 0, 0, 0]
    assert batch.mask.tolist() == [True, True, True, True, True, False, False, False]
    assert batch.y.tolist() == [BOS_ID, 1, 2, 3, EOS_ID, 0, 0, 0]


def test_getitem_without_injection_is_unchanged() -> None:
    batch = _dataset_for_row([1, 2, 3], max_len=5, add_special_tokens=False)[0]

    assert batch.x.tolist() == [1, 2, 3, 0, 0]


def test_truncation_can_drop_eos_on_over_length_row() -> None:
    # Content (6) plus BOS/EOS exceeds max_len, so head truncation keeps BOS
    # and drops EOS. Documented, expected behaviour.
    batch = _dataset_for_row(
        [1, 2, 3, 4, 5, 6], max_len=5, truncate_method="truncate"
    )[0]

    assert batch.x.tolist() == [BOS_ID, 1, 2, 3, 4]
    assert batch.x.size(0) == 5
    assert EOS_ID not in batch.x.tolist()


def test_manifest_excludes_special_token_fields() -> None:
    config = _config(
        add_special_tokens=True, tokenizer_name="builtin:single_byte_level"
    )

    manifest = config_manifest(config)

    assert "add_special_tokens" not in manifest
    assert "tokenizer_name" not in manifest
    assert manifest["max_len"] == 8
    assert {"add_special_tokens", "tokenizer_name"} <= set(POST_CACHE_FIELDS)


def test_dataset_manifest_excludes_per_item_fields() -> None:
    # Unlike the generic ``config_manifest`` above, the dataset's own manifest
    # drops max_len/offset because they are applied in ``__getitem__``.
    config = _config(max_len=8, offset=0)

    manifest = text_sequence_cache_manifest(
        config,
        name=config.name,
        dataset_class="TextSequenceDataset",
        source=[],
    )

    assert "max_len" not in manifest
    assert "offset" not in manifest
    assert "truncate" not in manifest


def _patch_dataset_io(monkeypatch: pytest.MonkeyPatch, tmp_path, x: pl.DataFrame) -> None:
    dummy = tmp_path / "part.parquet"
    dummy.write_bytes(b"")
    monkeypatch.setattr(
        "neurogen.data.datasets.text_sequence_dataset.assert_dataset_present",
        lambda source, name: tmp_path,
    )
    monkeypatch.setattr(
        "neurogen.data.datasets.text_sequence_dataset.load_or_build",
        lambda **kwargs: {"x": x},
    )


def test_init_rejects_non_byte_encoded_x_when_adding_specials(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_dataset_io(monkeypatch, tmp_path, pl.DataFrame({"x": [[1, 2, 3]]}))
    config = _config(
        add_special_tokens=True, tokenizer_name="builtin:single_byte_level"
    )

    with pytest.raises(ValueError, match="double special tokens"):
        TextSequenceDataset(config=config, source=_SourceStub())


def test_init_stores_only_bos_eos_ids(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_dataset_io(monkeypatch, tmp_path, pl.DataFrame({"x": [b"hi", b"yo"]}))
    config = _config(
        add_special_tokens=True, tokenizer_name="builtin:single_byte_level"
    )

    ds = TextSequenceDataset(config=config, source=_SourceStub())

    assert ds.bos_id == BOS_ID
    assert ds.eos_id == EOS_ID
    assert "tokenizer" not in vars(ds)
