"""Window-helper extraction for ``TextSequenceDataset``.

``_build_window`` composes the per-item work that used to live in
``__getitem__``. A masking subclass reads the returned :class:`TextWindow`
before transforming the content window: ``content_slice`` names the
replaceable positions, and ``y`` is the clean offset target read from the
source. These tests pin the extraction against the public batch, exercise the
helper chain, and cover the special-token window edges.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, override
from unittest import mock

import polars as pl
import pytest
import torch

from neurogen.data.datasets import text_sequence_dataset
from neurogen.data.datasets.text_sequence_dataset import (
    CACHE_EXCLUDE,
    TextSequenceDataset,
    TextSequenceDatasetConfig,
    TextWindow,
    cache_manifest,
)
from neurogen.data.datasets.truncation import random_truncation_offset
from neurogen.data.datasets.types import TextSequenceBatch
from neurogen.data.tokenisers import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    MASK_TOKEN_ID,
)

BOS_ID = BOS_TOKEN_ID
EOS_ID = EOS_TOKEN_ID
MASK_ID = MASK_TOKEN_ID

# UTF-8 test bytes: a = 97; é = C3 A9 = 195, 169.
A = 97
E_ACUTE = [195, 169]


class _SourceStub:
    """Source handler over an already-staged local directory."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def resolve(self) -> Path:
        return self.path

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


def _dataset(
    tmp_path: Path,
    rows: list[list[int]],
    *,
    byte_encoded: bool = False,
    config: TextSequenceDatasetConfig | None = None,
    cls: type[TextSequenceDataset] = TextSequenceDataset,
    **overrides: object,
) -> TextSequenceDataset:
    """A real dataset over fake cached frames, like the main dataset suite."""
    if config is None:
        behaviour: dict[str, object] = {
            "silent": True,
            "return_id": False,
            "min_len": 0,
        }
        behaviour.update(overrides)
        config = _config(**behaviour)
    values = [[bytes(row)] if byte_encoded else list(row) for row in rows]
    frames = {"x": pl.DataFrame({"x": values})}
    with mock.patch.object(
        text_sequence_dataset,
        "load_or_build",
        lambda **kwargs: frames,
    ):
        return cls(config=config, source=_SourceStub(tmp_path))


def _assert_window_matches_batch(window: TextWindow, batch: TextSequenceBatch) -> None:
    """Every batch field is exactly the corresponding window field."""
    assert torch.equal(window.x, batch.x)
    assert torch.equal(window.y, batch.y)
    assert torch.equal(window.mask, batch.mask)
    assert batch.target_mask is not None
    assert torch.equal(window.target_mask, batch.target_mask)
    assert batch.n_bytes is not None
    assert torch.equal(window.n_bytes, batch.n_bytes)
    # ``id`` is NaN when ``return_id`` is false, so compare NaN as equal.
    assert torch.allclose(window.id, batch.id, equal_nan=True)


class _MaskingDataset(TextSequenceDataset):
    """Minimal masking subclass: replace content positions, keep the target."""

    @override
    def __getitem__(self, idx: int) -> TextSequenceBatch:
        window = self._build_window(idx)
        x = window.x.clone()
        x[window.content_slice] = MASK_ID
        return TextSequenceBatch(
            id=window.id,
            x=x,
            y=window.y,
            mask=window.mask,
            target_mask=window.target_mask,
            n_bytes=window.n_bytes,
        )


class _CacheReusingMaskingConfig(TextSequenceDatasetConfig):
    """Masking subclass config with a post-cache field."""

    masking: int = 0


class _CacheReusingMaskingDataset(TextSequenceDataset):
    """Masking subclass that fingerprints the base dataset cache."""

    config = _CacheReusingMaskingConfig

    def _cache_manifest(self, *, source: list[list[Any]]) -> dict[str, Any]:
        return cache_manifest(
            self.config,
            name=self.name,
            dataset_class=TextSequenceDataset.__name__,
            source=source,
            exclude=CACHE_EXCLUDE | {"masking"},
        )


class TestTextWindowShape:
    def test_is_a_frozen_dataclass(self, tmp_path: Path) -> None:
        window = _dataset(tmp_path, [[1, 2, 3]], max_len=5)._build_window(0)

        assert isinstance(window, TextWindow)
        with pytest.raises(FrozenInstanceError):
            setattr(window, "x", torch.tensor([1]))

    def test_is_start_aligns_with_the_unpadded_content(self, tmp_path: Path) -> None:
        window = _dataset(
            tmp_path,
            [[A, *E_ACUTE, A, A, A]],
            byte_encoded=True,
            max_len=3,
            byte_align="both",
        )._build_window(0)

        assert window.x.tolist() == [A, 195, 169]
        assert window.is_start is not None
        assert window.is_start.tolist() == [True, True, False]

    def test_is_start_is_none_without_alignment(self, tmp_path: Path) -> None:
        window = _dataset(tmp_path, [[1, 2, 3]], max_len=5)._build_window(0)

        assert window.is_start is None


class TestContentSlice:
    def test_excludes_padding(self, tmp_path: Path) -> None:
        window = _dataset(tmp_path, [[1, 2, 3]], max_len=5)._build_window(0)

        assert window.content_slice.dtype == torch.bool
        assert window.content_slice.size(0) == window.x.size(0)
        assert window.content_slice.tolist() == [True, True, True, False, False]
        # Without specials the content slice is exactly the input's real mask.
        assert window.content_slice.tolist() == window.mask.tolist()

    def test_excludes_injected_bos_and_eos(self, tmp_path: Path) -> None:
        window = _dataset(
            tmp_path,
            [[65, 66, 67]],
            byte_encoded=True,
            max_len=5,
            add_special_tokens=True,
            tokenizer_name="builtin:single_byte",
        )._build_window(0)

        assert window.x.tolist() == [BOS_ID, 65, 66, 67, EOS_ID]
        # BOS/EOS stay real for attention and training...
        assert window.mask.tolist() == [True] * 5
        # ...but a masking subclass must never replace them.
        assert window.content_slice.tolist() == [False, True, True, True, False]

    def test_excludes_pretokenised_tokenizer_specials(self, tmp_path: Path) -> None:
        # The tokenise op writes specials into the token column; the dataset
        # has add_special_tokens=False but still knows the tokenizer specials.
        window = _dataset(
            tmp_path,
            [[BOS_ID, 65, MASK_ID, EOS_ID]],
            max_len=6,
            tokenizer_name="builtin:single_byte",
        )._build_window(0)

        assert window.x.tolist() == [BOS_ID, 65, MASK_ID, EOS_ID, 0, 0]
        assert window.mask.tolist() == [True, True, True, True, False, False]
        assert window.content_slice.tolist() == [
            False,
            True,
            False,
            False,
            False,
            False,
        ]

    def test_excludes_eos_when_truncation_drops_it(self, tmp_path: Path) -> None:
        window = _dataset(
            tmp_path,
            [[1, 2, 3, 4, 5, 6]],
            byte_encoded=True,
            max_len=5,
            add_special_tokens=True,
            tokenizer_name="builtin:single_byte",
        )._build_window(0)

        assert window.x.tolist() == [BOS_ID, 1, 2, 3, 4]
        assert window.content_slice.tolist() == [False, True, True, True, True]

    def test_excludes_the_configured_pad_token(self, tmp_path: Path) -> None:
        window = _dataset(
            tmp_path, [[1, 2, 3]], max_len=5, pad_token_id=9, offset=1
        )._build_window(0)

        assert window.x.tolist() == [1, 2, 3, 9, 9]
        assert window.content_slice.tolist() == [True, True, True, False, False]

    def test_follows_the_input_not_an_exhausted_target(self, tmp_path: Path) -> None:
        # The offset target runs off the source, but the input is still real.
        window = _dataset(tmp_path, [[1, 2, 3]], max_len=5, offset=3)._build_window(0)

        assert window.x.tolist() == [1, 2, 3, 0, 0]
        assert not window.target_mask.any()
        assert window.content_slice.tolist() == [True, True, True, False, False]

    def test_building_does_not_mutate_the_returned_masks(self, tmp_path: Path) -> None:
        dataset = _dataset(tmp_path, [[1, 2, 3]], max_len=5)
        batch = dataset[0]
        window = dataset._build_window(0)

        # ``content_slice`` is a narrowed copy, never the mask object itself.
        assert window.content_slice is not window.mask
        assert window.mask.tolist() == batch.mask.tolist()


class TestHelperParity:
    @pytest.mark.parametrize(
        ("rows", "overrides", "byte_encoded", "expected_x", "expected_y"),
        [
            pytest.param(
                [list(range(1, 11))],
                {"max_len": 5},
                False,
                [1, 2, 3, 4, 5],
                [1, 2, 3, 4, 5],
                id="truncate",
            ),
            pytest.param(
                [[1, 2, 3]],
                {"max_len": 5, "truncate_method": "drop"},
                False,
                [1, 2, 3, 0, 0],
                [1, 2, 3, 0, 0],
                id="drop",
            ),
            pytest.param(
                [[1, 2, 3, 4, 5, 6, 7]],
                {"max_len": 5, "offset": 2},
                False,
                [1, 2, 3, 4, 5],
                [3, 4, 5, 6, 7],
                id="offset",
            ),
            pytest.param(
                [list(range(1, 11))],
                {"max_len": 5, "offset": 2, "n_targets": 2},
                False,
                [1, 2, 3, 4, 5],
                [6, 7],
                id="n-targets",
            ),
            pytest.param(
                [[65, 66, 67]],
                {
                    "max_len": 5,
                    "add_special_tokens": True,
                    "tokenizer_name": "builtin:single_byte",
                },
                True,
                [BOS_ID, 65, 66, 67, EOS_ID],
                [BOS_ID, 65, 66, 67, EOS_ID],
                id="specials",
            ),
            pytest.param(
                [[A, *E_ACUTE, A, A]],
                {"max_len": 3, "byte_align": "both"},
                True,
                [A, 195, 169],
                [A, 195, 169],
                id="byte-align",
            ),
        ],
    )
    def test_window_matches_the_batch(
        self,
        tmp_path: Path,
        rows: list[list[int]],
        overrides: dict[str, object],
        byte_encoded: bool,
        expected_x: list[int],
        expected_y: list[int],
    ) -> None:
        dataset = _dataset(
            tmp_path, rows, byte_encoded=byte_encoded, **overrides
        )

        window = dataset._build_window(0)
        batch = dataset[0]

        assert window.x.tolist() == expected_x
        assert window.y.tolist() == expected_y
        _assert_window_matches_batch(window, batch)

    def test_random_truncation_window_matches_the_batch(self, tmp_path: Path) -> None:
        row = list(range(1, 21))
        start = random_truncation_offset(
            seed=0,
            epoch=0,
            index=0,
            length=len(row),
            max_len=5,
            offset=2,
            min_len=3,
        )
        dataset = _dataset(
            tmp_path,
            [row],
            max_len=5,
            offset=2,
            truncate_method="random",
            min_len=3,
        )

        window = dataset._build_window(0)
        batch = dataset[0]

        assert window.x.tolist() == row[start : start + 5]
        assert window.y.tolist() == row[start + 2 : start + 7]
        _assert_window_matches_batch(window, batch)

    @pytest.mark.parametrize(
        ("rows", "overrides", "byte_encoded"),
        [
            pytest.param(
                [[1, 2, 3, 4, 5, 6, 7]],
                {"max_len": 5, "offset": 2, "n_targets": 2},
                False,
                id="offset-and-n-targets",
            ),
            pytest.param(
                [[65, 66, 67]],
                {
                    "max_len": 5,
                    "add_special_tokens": True,
                    "tokenizer_name": "builtin:single_byte",
                },
                True,
                id="specials",
            ),
        ],
    )
    def test_helpers_compose_to_build_window(
        self,
        tmp_path: Path,
        rows: list[list[int]],
        overrides: dict[str, object],
        byte_encoded: bool,
    ) -> None:
        # Calling the helper chain directly must reproduce ``_build_window``.
        dataset = _dataset(tmp_path, rows, byte_encoded=byte_encoded, **overrides)

        raw = dataset._read_raw(0)
        x, is_start = dataset._apply_specials(raw)
        x, y, is_start = dataset._truncate_window(x, is_start, 0)
        x, y, mask, target_mask, n_bytes = dataset._pad_window(x, y)
        window = dataset._build_window(0)

        assert torch.equal(window.raw, raw)
        assert torch.equal(window.x, x)
        assert torch.equal(window.y, y)
        assert torch.equal(window.mask, mask)
        assert torch.equal(window.target_mask, target_mask)
        assert torch.equal(window.n_bytes, n_bytes)
        if is_start is None:
            assert window.is_start is None
        else:
            assert window.is_start is not None
            assert torch.equal(window.is_start, is_start)


class TestCleanTarget:
    def test_build_window_target_is_clean_before_a_transform(
        self, tmp_path: Path
    ) -> None:
        window = _dataset(
            tmp_path, [[65, 66, 67, 68]], max_len=5, offset=1
        )._build_window(0)

        # Masking a copy of the content window leaves both the window's input
        # and its clean target untouched.
        masked_x = window.x.clone()
        masked_x[window.content_slice] = MASK_ID

        assert masked_x.tolist() == [MASK_ID, MASK_ID, MASK_ID, MASK_ID, 0]
        assert window.x.tolist() == [65, 66, 67, 68, 0]
        assert window.y.tolist() == [66, 67, 68, 0, 0]
        assert MASK_ID not in window.y.tolist()

    def test_masking_subclass_keeps_the_clean_target(self, tmp_path: Path) -> None:
        rows = [[65, 66, 67]]
        overrides = {
            "max_len": 5,
            "add_special_tokens": True,
            "tokenizer_name": "builtin:single_byte",
        }
        clean = _dataset(tmp_path, rows, byte_encoded=True, **overrides)[0]
        masked = _dataset(
            tmp_path,
            rows,
            byte_encoded=True,
            cls=_MaskingDataset,
            **overrides,
        )[0]

        # BOS/EOS stay untouched; only real content positions take the mask id.
        assert masked.x.tolist() == [BOS_ID, MASK_ID, MASK_ID, MASK_ID, EOS_ID]
        assert masked.y.tolist() == clean.y.tolist()
        assert masked.y.tolist() == [BOS_ID, 65, 66, 67, EOS_ID]
        assert masked.mask.tolist() == clean.mask.tolist()
        assert masked.target_mask is not None
        assert clean.target_mask is not None
        assert masked.target_mask.tolist() == clean.target_mask.tolist()
        assert masked.n_bytes is not None
        assert clean.n_bytes is not None
        assert int(masked.n_bytes.item()) == int(clean.n_bytes.item()) == 3


class TestCacheReuse:
    def test_masked_subclass_reuses_base_manifest(self, tmp_path: Path) -> None:
        frames = {"x": pl.DataFrame({"x": [[1, 2, 3]]})}
        manifests: list[dict[str, Any]] = []

        def fake_load_or_build(**kwargs: Any) -> dict[str, pl.DataFrame]:
            manifests.append(kwargs["manifest"])
            return frames

        with mock.patch.object(
            text_sequence_dataset, "load_or_build", fake_load_or_build
        ):
            base_config = _config(silent=True, return_id=False, min_len=0)
            TextSequenceDataset(config=base_config, source=_SourceStub(tmp_path))
            masked_config = _CacheReusingMaskingConfig(
                **base_config.model_dump(), masking=7
            )
            _CacheReusingMaskingDataset(
                config=masked_config, source=_SourceStub(tmp_path)
            )

        assert manifests[0] == manifests[1]
