"""Behaviour of ``TextSequenceDataset``: config, truncation, specials, target, bytes.

The dataset is driven through its public surface. Construction goes through the
real ``__init__``; only the IPC cache (``load_or_build``) is faked, so the
cached frames are supplied directly and the config validators, the dtype
guards, the truncation window and the per-item target all run for real.

``byte_align`` reworks the per-item window so its edges fall on UTF-8 character
boundaries. The start/continuation mask is computed on the raw byte row before
BOS/EOS injection, so special-token ids never pollute it.
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import polars as pl
import pytest
import torch
from pydantic import ValidationError

from neurogen.data.datasets import text_sequence_dataset
from neurogen.data.datasets.ipc_cache import POST_CACHE_FIELDS, config_manifest
from neurogen.data.datasets.text_sequence_dataset import (
    TextSequenceDataset,
    TextSequenceDatasetConfig,
    align_window,
    cache_manifest,
    is_byte_encoded,
    validate_special_token_dtype,
)
from neurogen.data.datasets.truncation import random_truncation_offset
from neurogen.data.tokenisers import BOS_TOKEN_ID, EOS_TOKEN_ID

BOS_ID = BOS_TOKEN_ID
EOS_ID = EOS_TOKEN_ID

# UTF-8 test bytes: a = 97; é = C3 A9 = 195,169; € = E2 82 AC = 226,130,172;
# 𐍈 = F0 90 8D 88 = 240,144,141,136.
A = 97
E_ACUTE = [195, 169]
EURO = [226, 130, 172]
GOTHIC = [240, 144, 141, 136]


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
    **overrides: object,
) -> TextSequenceDataset:
    """A real dataset over fake cached frames.

    ``byte_encoded`` wraps each row as one ``pl.Binary`` element, matching the
    ``pl.concat_list`` byte-encoded ``x`` column the dataset builds in
    production (``pl.List(pl.Binary)``).
    """
    if config is None:
        behaviour: dict[str, object] = {
            "silent": True,
            "return_id": False,
            "min_len": 0,
        }
        behaviour.update(overrides)
        config = _config(**behaviour)
    values = [
        [bytes(row)] if byte_encoded else list(row)
        for row in rows
    ]
    frames = {"x": pl.DataFrame({"x": values})}
    with mock.patch.object(
        text_sequence_dataset,
        "load_or_build",
        lambda **kwargs: frames,
    ):
        return TextSequenceDataset(config=config, source=_SourceStub(tmp_path))


class TestConfig:
    def test_defaults(self) -> None:
        config = _config()

        assert config.byte_align == "off"
        assert config.add_special_tokens is False
        assert config.tokenizer_name is None
        assert config.truncate_method == "truncate"
        assert config.min_len == 2
        assert config.offset == 0
        assert config.n_targets is None

    @pytest.mark.parametrize("byte_align", ["left", "right", "both"])
    def test_rejects_multiple_x_columns_when_aligning(
        self, byte_align: str
    ) -> None:
        # Concatenation blurs the column boundary, so alignment is undefined.
        with pytest.raises(ValidationError, match="single x column"):
            _config(x=["a", "b"], byte_align=byte_align)

    def test_allows_multiple_x_columns_when_alignment_off(self) -> None:
        assert _config(x=["a", "b"]).byte_align == "off"

    def test_rejects_specials_without_tokenizer_name(self) -> None:
        with pytest.raises(ValidationError, match="requires tokenizer_name"):
            _config(add_special_tokens=True)

        # Disabled injection still constructs without a tokeniser ref.
        assert _config(add_special_tokens=False).tokenizer_name is None

    def test_rejects_misspelled_tokenizer_name(self) -> None:
        """Regression: ``extra='forbid'`` names the key instead of dropping it.

        Pydantic's default ``extra='ignore'`` would silently discard
        ``tokeniser_name`` and leave ``tokenizer_name`` None, so the misspelling
        only surfaced as a confusing "requires tokenizer_name" error.
        """
        with pytest.raises(ValidationError, match="tokeniser_name"):
            _config(tokeniser_name="builtin:single_byte")


class TestDataTypeGuards:
    @pytest.mark.parametrize(
        ("dtype", "expected"),
        [
            pytest.param(pl.Binary, True, id="binary"),
            pytest.param(pl.List(pl.Binary), True, id="list-binary"),
            pytest.param(pl.List(pl.Int64), False, id="token-list"),
            pytest.param(pl.UInt16, False, id="uint16"),
        ],
    )
    def test_is_byte_encoded(self, dtype: pl.DataType, expected: bool) -> None:
        assert is_byte_encoded(dtype) is expected

    @pytest.mark.parametrize(
        ("dtype", "add_special_tokens", "error"),
        [
            pytest.param(pl.List(pl.Int64), True, "double special tokens", id="token-list-with-specials"),
            pytest.param(pl.Binary, True, None, id="binary-with-specials"),
            pytest.param(pl.List(pl.Binary), True, None, id="list-binary-with-specials"),
            pytest.param(pl.List(pl.Int64), False, None, id="token-list-without-specials"),
        ],
    )
    def test_validate_special_token_dtype(
        self,
        dtype: pl.DataType,
        add_special_tokens: bool,
        error: str | None,
    ) -> None:
        # The tokenise op already writes BOS/EOS into token columns; injecting
        # them again would double them, so only byte columns are safe.
        if error is None:
            validate_special_token_dtype(
                dtype, add_special_tokens=add_special_tokens, name="train"
            )
            return
        with pytest.raises(ValueError, match=error):
            validate_special_token_dtype(
                dtype, add_special_tokens=add_special_tokens, name="train"
            )


class TestInit:
    @pytest.mark.parametrize("byte_align", ["left", "right", "both"])
    def test_rejects_non_byte_x_when_aligning(
        self, tmp_path: Path, byte_align: str
    ) -> None:
        with pytest.raises(ValueError, match="byte-encoded"):
            _dataset(
                tmp_path,
                [[1, 2, 3]],
                x=["tokens"],
                byte_align=byte_align,
            )

    def test_accepts_byte_x_when_aligning(self, tmp_path: Path) -> None:
        dataset = _dataset(
            tmp_path,
            [[A, *E_ACUTE], [A, A]],
            byte_encoded=True,
            byte_align="both",
        )

        assert dataset.byte_align == "both"

    def test_allows_non_byte_x_when_alignment_off(self, tmp_path: Path) -> None:
        dataset = _dataset(tmp_path, [[1, 2, 3]], x=["tokens"], byte_align="off")

        assert dataset.byte_align == "off"

    def test_rejects_multi_column_config_copied_around_validator(
        self, tmp_path: Path
    ) -> None:
        """``with_config`` uses ``model_copy``, which skips pydantic validators."""
        bypassed = _config(byte_align="both").model_copy(update={"x": ["a", "b"]})

        with pytest.raises(ValueError, match="single x column"):
            _dataset(
                tmp_path,
                [[A, A]],
                byte_encoded=True,
                config=bypassed,
            )

    def test_rejects_non_byte_x_when_adding_specials(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="double special tokens"):
            _dataset(
                tmp_path,
                [[1, 2, 3]],
                x=["tokens"],
                add_special_tokens=True,
                tokenizer_name="builtin:single_byte",
            )

    def test_stores_only_bos_eos_ids(self, tmp_path: Path) -> None:
        dataset = _dataset(
            tmp_path,
            [[1, 2, 3]],
            byte_encoded=True,
            add_special_tokens=True,
            tokenizer_name="builtin:single_byte",
        )

        assert dataset.bos_id == BOS_ID
        assert dataset.eos_id == EOS_ID

    def test_derived_copies_keep_trunc_seed(self, tmp_path: Path) -> None:
        frames = {"x": pl.DataFrame({"x": [[1, 2, 3]]})}
        with mock.patch.object(
            text_sequence_dataset, "load_or_build", lambda **kwargs: frames
        ):
            dataset = TextSequenceDataset(
                config=_config(silent=True),
                source=_SourceStub(tmp_path),
                trunc_seed=9,
            )
            windowed = dataset.with_window(t_start=None, t_end=None)
            reconfigured = dataset.with_config(silent=True)

        assert windowed.trunc_seed == 9
        assert reconfigured.trunc_seed == 9


class TestAlignWindow:
    """The pure window rule: ``[start, end)`` aligned to character edges."""

    @pytest.mark.parametrize(
        ("is_start", "ind", "max_len", "start_floor", "mode", "expected"),
        [
            pytest.param([True, True, False], 0, 2, 0, "off", (0, 2), id="off-plain-window"),
            pytest.param([True, True, False], 0, 2, 0, "right", (0, 1), id="right-drops-split-tail"),
            pytest.param([True, True, False], 0, 2, 0, "both", (0, 1), id="both-drops-split-tail"),
            pytest.param([True, True, False], 0, 2, 0, "left", (0, 2), id="left-keeps-split-tail"),
            pytest.param([True, False, True], 1, 2, 0, "left", (2, 3), id="left-rounds-start-up"),
            pytest.param([True, False, True], 1, 2, 0, "both", (2, 3), id="both-rounds-start-up"),
            pytest.param([True, True, True, True, False, True], 1, 3, 0, "right", (0, 3), id="right-shifts-start-left"),
            pytest.param([True, True, True, True, False, True], 2, 2, 2, "right", (2, 3), id="right-respects-start-floor"),
            pytest.param([True, True, True, True, False, True], 2, 2, 0, "right", (1, 3), id="right-uses-floor-over-shift"),
            pytest.param([True, False], 0, 1, 0, "both", (0, 1), id="degenerate-falls-back-to-plain"),
            pytest.param([], 0, 4, 0, "both", (0, 0), id="empty-sequence"),
        ],
    )
    def test_align_window(
        self,
        is_start: list[bool],
        ind: int,
        max_len: int,
        start_floor: int,
        mode: str,
        expected: tuple[int, int],
    ) -> None:
        assert (
            align_window(
                n=len(is_start),
                ind=ind,
                max_len=max_len,
                start_floor=start_floor,
                mode=mode,
                is_start=torch.tensor(is_start, dtype=torch.bool),
            )
            == expected
        )


class TestAlignmentInGetitem:
    @pytest.mark.parametrize(
        ("row", "byte_align", "max_len", "expected"),
        [
            pytest.param(
                [A, *E_ACUTE],
                "off",
                2,
                ([A, 195], [A, 195], [True, True]),
                id="off-splits-characters",
            ),
            pytest.param(
                [A, *E_ACUTE],
                "right",
                2,
                ([A, 0], [A, 0], [True, False]),
                id="right-pads-dropped-split-tail",
            ),
            pytest.param(
                [A, *E_ACUTE],
                "both",
                2,
                ([A, 0], [A, 0], [True, False]),
                id="both-pads-dropped-split-tail",
            ),
            pytest.param(
                [A, *E_ACUTE],
                "both",
                5,
                ([A, 195, 169, 0, 0], [A, 195, 169, 0, 0], [True, True, True, False, False]),
                id="short-row-keeps-whole-sequence",
            ),
            pytest.param(
                [A, *EURO, *GOTHIC],
                "both",
                5,
                ([A, 226, 130, 172, 0], [A, 226, 130, 172, 0], [True, True, True, True, False]),
                id="three-and-four-byte-characters",
            ),
            pytest.param(
                [1, 2, 3, 4, 5, 6],
                "off",
                5,
                ([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [True] * 5),
                id="default-off-is-unchanged",
            ),
        ],
    )
    def test_aligned_window(
        self,
        tmp_path: Path,
        row: list[int],
        byte_align: str,
        max_len: int,
        expected: tuple[list[int], list[int], list[bool]],
    ) -> None:
        expected_x, expected_y, expected_mask = expected
        batch = _dataset(
            tmp_path,
            [row],
            byte_encoded=True,
            max_len=max_len,
            byte_align=byte_align,
        )[0]

        assert batch.x.tolist() == expected_x
        assert batch.y.tolist() == expected_y
        assert batch.mask.tolist() == expected_mask
        # ``offset=0`` makes the target a view of the same window.
        assert batch.target_mask is not None
        assert batch.target_mask.tolist() == expected_mask

    def test_rounds_random_window_start_forward(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A drawn start that lands mid-character is rounded to the next start.
        row = [A, A, *E_ACUTE, A, A, A, A]  # é at indices 2, 3
        monkeypatch.setattr(
            text_sequence_dataset,
            "random_truncation_offset",
            lambda **kwargs: 3,
        )
        dataset = _dataset(
            tmp_path,
            [row],
            byte_encoded=True,
            max_len=3,
            truncate_method="random",
            byte_align="both",
        )

        batch = dataset[0]

        assert batch.x.tolist() == [A, A, A]

    def test_offset_target_shares_aligned_end(self, tmp_path: Path) -> None:
        # The input and its offset target use one chosen end, so the input is
        # never padding where the target is real.
        row = E_ACUTE * 4  # 8 bytes
        batch = _dataset(
            tmp_path,
            [row],
            byte_encoded=True,
            offset=1,
            max_len=5,
            byte_align="both",
        )[0]

        assert batch.x.tolist() == [195, 169, 195, 169, 0]
        assert batch.y.tolist() == [169, 195, 169, 195, 0]
        assert not ((~batch.mask) & batch.target_mask).any()

    def test_padding_only_target_when_no_context(self, tmp_path: Path) -> None:
        # The offset runs past the source, so every target position is padding.
        batch = _dataset(
            tmp_path,
            [[A, *E_ACUTE]],
            byte_encoded=True,
            offset=3,
            max_len=4,
            byte_align="both",
        )[0]

        assert batch.x.tolist() == [A, 195, 169, 0]
        assert batch.target_mask is not None
        assert not batch.target_mask.any()


class TestSpecialTokensInGetitem:
    def test_prepends_bos_and_appends_eos(self, tmp_path: Path) -> None:
        batch = _dataset(
            tmp_path,
            [[1, 2, 3]],
            byte_encoded=True,
            max_len=8,
            add_special_tokens=True,
            tokenizer_name="builtin:single_byte",
        )[0]

        assert batch.x.tolist() == [BOS_ID, 1, 2, 3, EOS_ID, 0, 0, 0]
        assert batch.mask.tolist() == [True, True, True, True, True, False, False, False]
        assert batch.y.tolist() == [BOS_ID, 1, 2, 3, EOS_ID, 0, 0, 0]

    def test_without_injection_is_unchanged(self, tmp_path: Path) -> None:
        batch = _dataset(
            tmp_path,
            [[1, 2, 3]],
            byte_encoded=True,
            max_len=5,
            add_special_tokens=False,
        )[0]

        assert batch.x.tolist() == [1, 2, 3, 0, 0]

    def test_truncation_can_drop_eos_on_over_length_row(self, tmp_path: Path) -> None:
        # Content (6) plus BOS/EOS exceeds max_len, so head truncation keeps BOS
        # and drops EOS. Documented, expected behaviour.
        batch = _dataset(
            tmp_path,
            [[1, 2, 3, 4, 5, 6]],
            byte_encoded=True,
            max_len=5,
            add_special_tokens=True,
            tokenizer_name="builtin:single_byte",
            truncate_method="truncate",
        )[0]

        assert batch.x.tolist() == [BOS_ID, 1, 2, 3, 4]
        assert batch.x.size(0) == 5
        assert EOS_ID not in batch.x.tolist()

    def test_specials_are_boundaries_not_continuations(self, tmp_path: Path) -> None:
        """Regression: the alignment mask is built on raw bytes, pre-injection.

        EOS id 0x85 looks like a UTF-8 continuation byte, so a mask built from
        the special-augmented sequence would pull the window edge back and drop
        the trailing character.
        """
        dataset = _dataset(
            tmp_path,
            [[A, *E_ACUTE]],
            byte_encoded=True,
            max_len=4,
            add_special_tokens=True,
            tokenizer_name="builtin:single_byte",
            byte_align="both",
        )
        dataset.eos_id = 0x85

        batch = dataset[0]

        assert batch.x.tolist() == [BOS_ID, A, 195, 169]


class TestTargetWindow:
    def test_offset_zero_keeps_target_equal_to_input(self, tmp_path: Path) -> None:
        batch = _dataset(tmp_path, [[1, 2, 3]], offset=0, max_len=5)[0]

        assert batch.x.tolist() == [1, 2, 3, 0, 0]
        assert batch.y is batch.x
        assert batch.target_mask is not None
        assert batch.target_mask.tolist() == batch.mask.tolist()

    @pytest.mark.parametrize(
        ("row", "offset", "max_len", "pad", "pad_value", "truncate", "expected"),
        [
            pytest.param(
                [1, 2, 3, 4, 5, 6, 7],
                1,
                5,
                True,
                0,
                True,
                ([1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [True] * 5, [True] * 5),
                id="borrows-right-context",
            ),
            pytest.param(
                [1, 2, 3, 4, 5],
                2,
                5,
                True,
                0,
                True,
                (
                    [1, 2, 3, 4, 5],
                    [3, 4, 5, 0, 0],
                    [True] * 5,
                    [True, True, True, False, False],
                ),
                id="pads-when-context-runs-out",
            ),
            pytest.param(
                [1, 2, 3],
                1,
                5,
                True,
                0,
                True,
                (
                    [1, 2, 3, 0, 0],
                    [2, 3, 0, 0, 0],
                    [True, True, True, False, False],
                    [True, True, False, False, False],
                ),
                id="short-row-pads-input-and-target",
            ),
            pytest.param(
                [1, 2, 3],
                1,
                5,
                True,
                9,
                True,
                (
                    [1, 2, 3, 9, 9],
                    [2, 3, 9, 9, 9],
                    [True, True, True, False, False],
                    [True, True, False, False, False],
                ),
                id="configured-pad-token",
            ),
            pytest.param(
                [1, 2, 3],
                3,
                5,
                True,
                0,
                True,
                (
                    [1, 2, 3, 0, 0],
                    [0, 0, 0, 0, 0],
                    [True, True, True, False, False],
                    [False] * 5,
                ),
                id="offset-at-end-is-all-pad",
            ),
            pytest.param(
                [1, 2, 3],
                1,
                5,
                False,
                0,
                True,
                ([1, 2, 3], [2, 3], [True, True, True], [True, True]),
                id="no-pad-copy-leaves-target-short",
            ),
            pytest.param(
                [1, 2, 3, 4, 5, 6, 7],
                2,
                5,
                False,
                0,
                False,
                ([1, 2, 3, 4, 5, 6, 7], [3, 4, 5, 6, 7], [True] * 7, [True] * 5),
                id="truncate-false-keeps-full-input",
            ),
        ],
    )
    def test_target_window(
        self,
        tmp_path: Path,
        row: list[int],
        offset: int,
        max_len: int,
        pad: bool,
        pad_value: int,
        truncate: bool,
        expected: tuple[list[int], list[int], list[bool], list[bool]],
    ) -> None:
        expected_x, expected_y, expected_mask, expected_target_mask = expected
        batch = _dataset(
            tmp_path,
            [row],
            offset=offset,
            max_len=max_len,
            pad=pad,
            pad_token_id=pad_value,
            truncate=truncate,
        )[0]

        assert batch.x.tolist() == expected_x
        assert batch.y.tolist() == expected_y
        assert batch.mask.tolist() == expected_mask
        assert batch.target_mask is not None
        assert batch.target_mask.tolist() == expected_target_mask

    def test_random_truncation_keeps_target_unpadded(self, tmp_path: Path) -> None:
        """The random start leaves room for the target, so it needs no padding."""
        row = list(range(1, 21))
        start = random_truncation_offset(
            seed=0, epoch=0, index=0, length=len(row), max_len=5, offset=2, min_len=3
        )
        batch = _dataset(
            tmp_path,
            [row],
            offset=2,
            max_len=5,
            truncate_method="random",
            min_len=3,
        )[0]

        assert batch.x.tolist() == row[start : start + 5]
        assert batch.y.tolist() == row[start + 2 : start + 7]
        assert batch.target_mask is not None
        assert batch.target_mask.all()


class TestNTargets:
    def test_none_stores_max_len_and_keeps_target(
        self, tmp_path: Path
    ) -> None:
        dataset = _dataset(
            tmp_path,
            [[1, 2, 3, 4, 5, 6, 7]],
            offset=2,
            max_len=5,
        )

        batch = dataset[0]

        assert dataset.n_targets == 5
        assert batch.x.tolist() == [1, 2, 3, 4, 5]
        assert batch.y.tolist() == [3, 4, 5, 6, 7]
        assert batch.target_mask is not None
        assert batch.target_mask.all()

    def test_explicit_keeps_last_target_tokens(self, tmp_path: Path) -> None:
        batch = _dataset(
            tmp_path,
            [list(range(1, 11))],
            offset=2,
            max_len=5,
            n_targets=2,
        )[0]

        assert batch.x.tolist() == [1, 2, 3, 4, 5]
        assert batch.y.tolist() == [6, 7]
        assert batch.target_mask is not None
        assert batch.target_mask.tolist() == [True, True]

    def test_larger_than_target_keeps_whole_target(
        self, tmp_path: Path
    ) -> None:
        batch = _dataset(
            tmp_path,
            [[1, 2, 3]],
            offset=1,
            max_len=5,
            n_targets=8,
        )[0]

        assert batch.y.tolist() == [2, 3, 0, 0, 0]
        assert batch.target_mask is not None
        assert batch.target_mask.tolist() == [True, True, False, False, False]

    def test_source_short_keeps_real_target_tail(
        self, tmp_path: Path
    ) -> None:
        # The offset target runs out before ``max_len``; trim the real tail
        # rather than the padding added to reach the target length.
        batch = _dataset(
            tmp_path,
            [[1, 2, 3, 4, 5]],
            offset=2,
            max_len=5,
            n_targets=2,
        )[0]

        assert batch.x.tolist() == [1, 2, 3, 4, 5]
        assert batch.y.tolist() == [4, 5]
        assert batch.target_mask is not None
        assert batch.target_mask.tolist() == [True, True]

    def test_none_keeps_long_truncate_false_target(
        self, tmp_path: Path
    ) -> None:
        # ``None`` must preserve the historical target, which can be longer
        # than ``max_len`` when ``truncate=False`` keeps the full input.
        batch = _dataset(
            tmp_path,
            [list(range(1, 8))],
            offset=2,
            max_len=5,
            truncate=False,
        )[0]

        assert batch.x.tolist() == [1, 2, 3, 4, 5, 6, 7]
        assert batch.y.tolist() == [3, 4, 5, 6, 7, 0, 0]
        assert batch.target_mask is not None
        assert batch.target_mask.tolist() == [True] * 5 + [False] * 2

    def test_mask_and_bytes_follow_trimmed_target(
        self, tmp_path: Path
    ) -> None:
        batch = _dataset(
            tmp_path,
            [list(range(65, 75))],
            offset=2,
            max_len=5,
            n_targets=2,
            tokenizer_name="builtin:single_byte",
        )[0]

        assert batch.y.tolist() == [70, 71]
        assert batch.target_mask is not None
        assert batch.target_mask.all()
        assert int(batch.n_bytes.item()) == 2

    def test_offset_zero_trims_plain_autoencoder_target(
        self, tmp_path: Path
    ) -> None:
        batch = _dataset(
            tmp_path,
            [[1, 2, 3, 4, 5]],
            offset=0,
            max_len=5,
            n_targets=2,
        )[0]

        assert batch.x.tolist() == [1, 2, 3, 4, 5]
        assert batch.y.tolist() == [4, 5]
        assert batch.target_mask is not None
        assert batch.target_mask.tolist() == [True, True]

    def test_truncate_false_without_padding_trims_full_target(
        self, tmp_path: Path
    ) -> None:
        batch = _dataset(
            tmp_path,
            [list(range(1, 8))],
            offset=2,
            max_len=5,
            truncate=False,
            pad=False,
            n_targets=2,
        )[0]

        assert batch.x.tolist() == [1, 2, 3, 4, 5, 6, 7]
        assert batch.y.tolist() == [6, 7]
        assert batch.target_mask is not None
        assert batch.target_mask.tolist() == [True, True]

    def test_truncate_false_with_padding_trims_before_padding(
        self, tmp_path: Path
    ) -> None:
        # The trim runs on the unpadded target, so padding cannot hide the
        # real tail when ``truncate=False`` leaves x longer than max_len.
        batch = _dataset(
            tmp_path,
            [list(range(1, 8))],
            offset=2,
            max_len=5,
            truncate=False,
            n_targets=2,
        )[0]

        assert batch.x.tolist() == [1, 2, 3, 4, 5, 6, 7]
        assert batch.y.tolist() == [6, 7]
        assert batch.target_mask is not None
        assert batch.target_mask.tolist() == [True, True]

    def test_random_truncation_keeps_last_target_tokens(
        self, tmp_path: Path
    ) -> None:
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
        batch = _dataset(
            tmp_path,
            [row],
            offset=2,
            max_len=5,
            truncate_method="random",
            min_len=3,
            n_targets=2,
        )[0]

        assert batch.x.tolist() == row[start : start + 5]
        assert batch.y.tolist() == row[start + 5 : start + 7]
        assert batch.target_mask is not None
        assert batch.target_mask.all()

    def test_aligned_window_trims_aligned_target(
        self, tmp_path: Path
    ) -> None:
        row = [A] * 7 + E_ACUTE * 2
        batch = _dataset(
            tmp_path,
            [row],
            byte_encoded=True,
            offset=1,
            max_len=5,
            byte_align="both",
            n_targets=2,
        )[0]

        assert batch.x.tolist() == [A] * 5
        assert batch.y.tolist() == [A, A]
        assert batch.target_mask is not None
        assert batch.target_mask.all()

    @pytest.mark.parametrize("n_targets", [0, -1])
    def test_rejects_nonpositive_n_targets(
        self, tmp_path: Path, n_targets: int
    ) -> None:
        with pytest.raises(ValueError, match="n_targets"):
            _dataset(tmp_path, [[1, 2, 3]], n_targets=n_targets)


class _StubTokenizer:
    """A general (non byte-level) tokeniser with known decoded lengths.

    Ids ``0``/``1`` decode to ``a`` (1 UTF-8 byte) and ``é`` (2 bytes); id ``2``
    decodes to nothing (``None``), so it contributes no bytes; ``10``/``11`` are
    the BOS/EOS specials and are zeroed by the dataset.
    """

    all_special_ids = [10, 11]
    bos_token_id = 10
    eos_token_id = 11

    def __init__(self) -> None:
        self._tokens: list[str | None] = ["a", "é", None] + ["x"] * 7 + [
            "<bos>",
            "<eos>",
        ]

    def __len__(self) -> int:
        return len(self._tokens)

    def convert_ids_to_tokens(self, token_id: int) -> str | None:
        return self._tokens[token_id]

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return "".join(tokens)


class TestByteCounts:
    @pytest.mark.parametrize(
        "tokenizer_name",
        [
            pytest.param("builtin:single_byte", id="scheme"),
            pytest.param("single_byte", id="bare"),
            pytest.param("single-byte", id="dashed-alias"),
        ],
    )
    def test_counts_the_offset_target_window(
        self, tmp_path: Path, tokenizer_name: str
    ) -> None:
        # x is [A, B, C, D, E]; the offset-2 target is [C, D, E, pad, pad].
        batch = _dataset(
            tmp_path,
            [[65, 66, 67, 68, 69]],
            offset=2,
            max_len=5,
            tokenizer_name=tokenizer_name,
        )[0]

        assert batch.y.tolist() == [67, 68, 69, 0, 0]
        assert int(batch.n_bytes.item()) == 3

    def test_counts_decoded_token_lengths_for_a_general_tokenizer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Non byte-level ids are decoded and measured in UTF-8 bytes.

        The ``single_byte`` table can assume one byte per id; every other
        tokeniser must decode the token, so a 2-byte character counts 2 while an
        undecodable token and the BOS/EOS specials count 0.
        """
        monkeypatch.setattr(
            text_sequence_dataset,
            "load_tokenizer",
            lambda reference: _StubTokenizer(),
        )
        batch = _dataset(
            tmp_path,
            [[10, 0, 1, 2, 11]],
            max_len=5,
            # Token id 0 is a real token here, so keep it distinct from padding.
            pad_token_id=99,
            tokenizer_name="hf:stub/utf8",
        )[0]

        assert batch.y.tolist() == [10, 0, 1, 2, 11]
        assert int(batch.n_bytes.item()) == 3  # 0 (BOS) + 1 + 2 + 0 + 0 (EOS)
        assert batch.target_mask is not None
        # The empty-decoding token is dropped from the scored positions.
        assert batch.target_mask.tolist() == [True, True, True, False, True]

    def test_excludes_specials_and_padding(self, tmp_path: Path) -> None:
        batch = _dataset(
            tmp_path,
            [[65, 66, 67]],
            byte_encoded=True,
            max_len=5,
            add_special_tokens=True,
            tokenizer_name="builtin:single_byte",
        )[0]

        assert batch.x.tolist() == [BOS_ID, 65, 66, 67, EOS_ID]
        assert batch.y.tolist() == [BOS_ID, 65, 66, 67, EOS_ID]
        # BOS/EOS are in target_mask for training, but contribute no text bytes.
        assert batch.target_mask is not None and batch.target_mask.all()
        assert int(batch.n_bytes.item()) == 3

    def test_zero_without_a_tokenizer_table(self, tmp_path: Path) -> None:
        batch = _dataset(tmp_path, [[65, 66, 67]])[0]

        assert int(batch.n_bytes.item()) == 0

    def test_init_builds_byte_table_without_special_injection(
        self, tmp_path: Path
    ) -> None:
        dataset = _dataset(
            tmp_path,
            [[ord("h"), ord("i")]],
            byte_encoded=True,
            max_len=4,
            tokenizer_name="builtin:single_byte",
        )

        assert dataset.bytes_per_token is not None
        assert int(dataset.bytes_per_token[ord("h")]) == 1
        assert int(dataset.bytes_per_token[BOS_ID]) == 0
        assert int(dataset[0].n_bytes.item()) == 2


class TestCacheManifest:
    @pytest.mark.parametrize(
        "field",
        [
            "byte_align",
            "max_len",
            "offset",
            "n_targets",
            "truncate",
            "truncate_method",
        ],
    )
    def test_dataset_manifest_excludes_per_item_fields(self, field: str) -> None:
        # Per-item truncation is applied in ``__getitem__`` and never shapes the
        # cached frame, so a copy with different values must hit the same cache.
        config = _config(
            max_len=8, offset=0, byte_align="both", n_targets=2
        )

        manifest = cache_manifest(
            config,
            name=config.name,
            dataset_class="TextSequenceDataset",
            source=[],
        )

        assert field not in manifest

    def test_generic_manifest_excludes_special_token_fields(self) -> None:
        config = _config(
            add_special_tokens=True, tokenizer_name="builtin:single_byte"
        )

        manifest = config_manifest(config)

        assert "add_special_tokens" not in manifest
        assert "tokenizer_name" not in manifest
        assert manifest["max_len"] == 8
        assert {"add_special_tokens", "tokenizer_name"} <= set(POST_CACHE_FIELDS)
