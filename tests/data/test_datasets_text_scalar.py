"""Behaviour of ``TextScalarDataset``: config, formatter wiring, target, build.

The scalar dataset is the classification sibling of ``TextSequenceDataset``:
``y`` comes from one or more target columns and is passed through a per-row
formatter. Construction goes through the real ``__init__``; only the IPC cache
is faked.
"""

from __future__ import annotations

import pickle
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from unittest import mock

import polars as pl
import pytest
import torch
from pydantic import ValidationError

from neurogen.data.datasets import text_scalar_dataset
from neurogen.data.datasets.text_scalar_dataset import (
    TextScalarDataset,
    TextScalarDatasetConfig,
    cache_manifest,
)
from neurogen.data.datasets.types import TokenBatch, collate_token_batches
from neurogen.data.formaters.scalar import (
    ThresholdTargetFormater,
    cast_scalar_target,
    cast_target,
)
from neurogen.data.sources.local import LocalDataSource
from neurogen.data.tokenisers import BOS_TOKEN_ID, EOS_TOKEN_ID

BOS_ID = BOS_TOKEN_ID
EOS_ID = EOS_TOKEN_ID


class _SourceStub:
    """Source handler over an already-staged local directory."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def resolve(self) -> Path:
        return self.path

    def source_identity(self) -> None:
        return None


def _config(**overrides: object) -> TextScalarDatasetConfig:
    base: dict[str, object] = {
        "loc": "source",
        "x": ["text_bytes"],
        "y": "label",
        "max_len": 8,
        "pad_token_id": 0,
        "name": "train",
    }
    base.update(overrides)
    return TextScalarDatasetConfig(**base)  # type: ignore[arg-type]


@contextmanager
def _fake_cache(
    row: list[int],
    target: object,
    *,
    byte_encoded: bool = False,
) -> Iterator[None]:
    """Serve the cached ``x``/``y`` frames instead of building them."""
    x_value = [bytes(row)] if byte_encoded else list(row)
    frames = {
        "x": pl.DataFrame({"x": [x_value]}),
        "y": pl.DataFrame({"y": [target]}),
    }
    with mock.patch.object(
        text_scalar_dataset, "load_or_build", lambda **kwargs: frames
    ):
        yield


def _dataset(
    tmp_path: Path,
    row: list[int],
    target: object,
    *,
    byte_encoded: bool = False,
    formatter: object = cast_target,
    thresholds: list[float] | None = None,
    **overrides: object,
) -> TextScalarDataset:
    behaviour: dict[str, object] = {
        "silent": True,
        "return_id": False,
        "min_len": 0,
    }
    behaviour.update(overrides)
    with _fake_cache(row, target, byte_encoded=byte_encoded):
        return TextScalarDataset(
            config=_config(**behaviour),
            source=_SourceStub(tmp_path),
            formatter=formatter,  # type: ignore[arg-type]
            thresholds=thresholds,
        )


def _manifest(config: TextScalarDatasetConfig) -> dict[str, object]:
    return cache_manifest(
        config,
        name=config.name,
        dataset_class="TextScalarDataset",
        source=[],
    )


class TestConfig:
    def test_defaults_disable_injection(self) -> None:
        config = _config()

        assert config.add_special_tokens is False
        assert config.tokenizer_name is None
        assert config.y == "label"

    def test_rejects_specials_without_tokenizer_name(self) -> None:
        with pytest.raises(ValidationError, match="requires tokenizer_name"):
            _config(add_special_tokens=True)

        assert _config(add_special_tokens=False).tokenizer_name is None

    def test_rejects_unknown_offset_field(self) -> None:
        # ``offset`` belongs to the sequence dataset; the scalar config must not
        # silently accept it.
        with pytest.raises(ValidationError):
            _config(offset=3)

    def test_accepts_a_list_of_target_columns(self) -> None:
        config = _config(y=["left", "right"])

        assert config.y == ["left", "right"]

    def test_rejects_an_empty_target_list(self) -> None:
        with pytest.raises(ValidationError, match="at least one target column"):
            _config(y=[])


class TestCacheManifest:
    def test_excludes_per_item_fields(self) -> None:
        manifest = _manifest(_config())

        assert "max_len" not in manifest
        assert "offset" not in manifest
        assert "truncate" not in manifest
        assert "truncate_method" not in manifest
        # The target column shapes the cached frame and stays in the manifest.
        assert manifest["y"] == "label"
        assert manifest["drop_over_length"] is False
        assert manifest["drop_max_len"] is None

    def test_records_target_column_order(self) -> None:
        manifest = _manifest(_config(y=["left", "right"]))

        assert manifest["y"] == ["left", "right"]
        assert manifest["y"] != _manifest(_config(y=["right", "left"]))["y"]

    def test_records_drop_max_len_only_when_dropping(self) -> None:
        dropping = _manifest(_config(max_len=16, truncate_method="drop"))
        assert dropping["drop_over_length"] is True
        assert dropping["drop_max_len"] == 16

        truncating = _manifest(_config(max_len=16, truncate_method="truncate"))
        assert truncating["drop_over_length"] is False
        assert truncating["drop_max_len"] is None


class TestFormatterWiring:
    def test_default_formatter_returns_raw_values(self, tmp_path: Path) -> None:
        dataset = _dataset(tmp_path, [1, 2, 3], 1.0, max_len=5)
        batch = dataset[0]

        assert dataset.formatter is cast_target
        assert isinstance(batch, TokenBatch)
        assert batch.y.shape == ()
        assert batch.y.dtype == torch.float32
        assert batch.y.item() == 1.0
        assert collate_token_batches([batch]).y.shape == (1,)

    def test_default_formatter_keeps_multiple_values(self, tmp_path: Path) -> None:
        batch = _dataset(tmp_path, [1, 2, 3], [0.25, 0.75], max_len=5)[0]

        assert batch.y.shape == (2,)
        assert batch.y.dtype == torch.float32
        assert batch.y.tolist() == [0.25, 0.75]
        assert collate_token_batches([batch]).y.shape == (1, 2)

    def test_thresholds_convenience_builds_the_formatter(self, tmp_path: Path) -> None:
        with _fake_cache([1, 2, 3], 0.5):
            dataset = TextScalarDataset(
                config=_config(return_id=False, silent=True),
                source=_SourceStub(tmp_path),
                thresholds=[0.5],
            )
            copied = dataset.with_config(pad=False)
            windowed = dataset.with_window(t_start=None, t_end=None)

        assert isinstance(dataset.formatter, ThresholdTargetFormater)
        assert dataset.formatter.thresholds == (0.5,)
        assert dataset[0].y.tolist() == 0
        assert copied.formatter is dataset.formatter
        assert windowed.formatter is dataset.formatter

    def test_rejects_formatter_and_thresholds_together(self, tmp_path: Path) -> None:
        formatter = ThresholdTargetFormater(thresholds=[0.5])

        with pytest.raises(ValueError, match="either formatter or thresholds"):
            TextScalarDataset(
                config=_config(),
                source=_SourceStub(tmp_path),
                formatter=formatter,
                thresholds=[0.25],
            )

    def test_forwards_formatter_through_config_copies(self, tmp_path: Path) -> None:
        formatter = ThresholdTargetFormater(thresholds=[0.3])
        with _fake_cache([1, 2, 3], 0.5):
            dataset = TextScalarDataset(
                config=_config(return_id=False, silent=True),
                source=_SourceStub(tmp_path),
                formatter=formatter,
            )
            copied = dataset.with_config(pad=False)
            windowed = dataset.with_window(t_start=None, t_end=None)

        assert copied.formatter is formatter
        assert windowed.formatter is formatter


class TestCastTarget:
    def test_scalar_stays_zero_dimensional(self) -> None:
        y = cast_target(3)

        assert y.shape == ()
        assert y.dtype == torch.long
        assert y.item() == 3

    def test_sequence_keeps_values_and_shape(self) -> None:
        y = cast_target([0.25, 0.75])

        assert y.shape == (2,)
        assert y.dtype == torch.float32
        assert y.tolist() == [0.25, 0.75]

    def test_tensor_keeps_values_and_shape(self) -> None:
        values = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)

        y = cast_target(values)

        assert y.shape == values.shape
        assert y.dtype == values.dtype
        assert torch.equal(y, values)

    def test_legacy_scalar_formatter_still_casts_to_float(self) -> None:
        y = cast_scalar_target(3)

        assert y.shape == (1,)
        assert y.dtype == torch.float32
        assert y.tolist() == [3.0]


class TestThresholdFormater:
    def test_normalises_to_picklable_tuple(self) -> None:
        formatter = ThresholdTargetFormater(thresholds=[0.25, 0.5])

        assert formatter.thresholds == (0.25, 0.5)
        assert pickle.loads(pickle.dumps(formatter)) == formatter

    def test_rejects_empty_boundaries(self) -> None:
        with pytest.raises(ValueError, match="at least one boundary"):
            ThresholdTargetFormater(thresholds=[])

    @pytest.mark.parametrize(
        "thresholds",
        [
            pytest.param([0.5, 0.5], id="duplicate"),
            pytest.param([0.5, 0.25], id="descending"),
            pytest.param([0.25, 0.5, 0.5], id="duplicate-tail"),
        ],
    )
    def test_rejects_non_increasing_boundaries(
        self, thresholds: list[float]
    ) -> None:
        with pytest.raises(ValueError, match="strictly increasing"):
            ThresholdTargetFormater(thresholds=thresholds)

    @pytest.mark.parametrize(
        "bad",
        [
            pytest.param(float("nan"), id="nan"),
            pytest.param(float("inf"), id="inf"),
            pytest.param(float("-inf"), id="-inf"),
        ],
    )
    def test_rejects_non_finite_boundaries(self, bad: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            ThresholdTargetFormater(thresholds=[bad])

    @pytest.mark.parametrize(
        ("thresholds", "value", "expected"),
        [
            pytest.param([0.5], 0.7, 1, id="binary-above"),
            # ``right=False`` keeps an exact boundary value in the lower class.
            pytest.param([0.5], 0.5, 0, id="binary-boundary"),
            pytest.param([0.0], 0.0, 0, id="single-boundary-at-zero"),
            pytest.param([0.0], 1e-9, 1, id="single-boundary-above-zero"),
            pytest.param([0.25, 0.5, 0.75], -1.0, 0, id="three-class-below-all"),
            pytest.param([0.25, 0.5, 0.75], 0.0, 0, id="three-class-zero"),
            pytest.param([0.25, 0.5, 0.75], 0.25, 0, id="three-class-first-boundary"),
            pytest.param([0.25, 0.5, 0.75], 0.2501, 1, id="three-class-second-class"),
            pytest.param([0.25, 0.5, 0.75], 0.50, 1, id="three-class-second-boundary"),
            pytest.param([0.25, 0.5, 0.75], 0.5001, 2, id="three-class-third-class"),
            pytest.param([0.25, 0.5, 0.75], 0.75, 2, id="three-class-third-boundary"),
            pytest.param([0.25, 0.5, 0.75], 0.7501, 3, id="three-class-top-class"),
            pytest.param([0.25, 0.5, 0.75], 99.0, 3, id="three-class-above-all"),
        ],
    )
    def test_binarises_the_target(
        self,
        tmp_path: Path,
        thresholds: list[float],
        value: float,
        expected: int,
    ) -> None:
        formatter = ThresholdTargetFormater(thresholds=thresholds)

        y = _dataset(
            tmp_path,
            [1, 2, 3],
            value,
            max_len=5,
            formatter=formatter,
        )[0].y

        assert y.item() == expected
        assert y.shape == ()
        assert y.dtype == torch.long

    def test_thresholds_each_element_independently(self) -> None:
        formatter = ThresholdTargetFormater(thresholds=[0.5])

        y = formatter(torch.tensor([[0.1, 0.5], [0.6, 0.9]]))

        assert y.tolist() == [[0, 0], [1, 1]]
        assert y.shape == (2, 2)
        assert y.dtype == torch.long

    def test_accepts_a_list_of_values(self) -> None:
        formatter = ThresholdTargetFormater(thresholds=[0.25, 0.75])

        y = formatter([0.1, 0.5, 0.9])

        assert y.tolist() == [0, 1, 2]
        assert y.shape == (3,)
        assert y.dtype == torch.long

    def test_zero_dimensional_tensor_stays_zero_dimensional(self) -> None:
        formatter = ThresholdTargetFormater(thresholds=[0.5])

        y = formatter(torch.tensor(0.7))

        assert y.item() == 1
        assert y.shape == ()
        assert y.dtype == torch.long


class TestGetitem:
    def test_target_is_independent_of_truncation(self, tmp_path: Path) -> None:
        # x is truncated to max_len, but y is read whole from its own column.
        batch = _dataset(tmp_path, [1, 2, 3, 4, 5, 6, 7], 1.0, max_len=5)[0]

        assert batch.x.tolist() == [1, 2, 3, 4, 5]
        assert batch.y.tolist() == 1.0

    def test_no_truncate_keeps_full_source(self, tmp_path: Path) -> None:
        batch = _dataset(
            tmp_path, [1, 2, 3, 4, 5, 6], 0.0, max_len=5, truncate=False
        )[0]

        assert batch.x.tolist() == [1, 2, 3, 4, 5, 6]
        assert batch.mask.tolist() == [True] * 6

    def test_special_tokens_wrap_x_but_not_y(self, tmp_path: Path) -> None:
        batch = _dataset(
            tmp_path,
            [1, 2, 3],
            7.0,
            byte_encoded=True,
            max_len=8,
            add_special_tokens=True,
            tokenizer_name="builtin:single_byte",
        )[0]

        assert batch.x.tolist() == [BOS_ID, 1, 2, 3, EOS_ID, 0, 0, 0]
        assert batch.mask.tolist() == [True, True, True, True, True, False, False, False]
        # The target is a separate column, unaffected by BOS/EOS wrapping.
        assert batch.y.tolist() == 7.0

    def test_threshold_formatter_handles_a_list_target(self, tmp_path: Path) -> None:
        batch = _dataset(
            tmp_path,
            [1, 2, 3],
            [0.1, 0.9],
            max_len=5,
            y=["left", "right"],
            formatter=ThresholdTargetFormater(thresholds=[0.5]),
        )[0]

        assert batch.y.tolist() == [0, 1]
        assert batch.y.shape == (2,)
        assert batch.y.dtype == torch.long


class TestRealBuild:
    def test_reads_the_configured_target_column(self, tmp_path: Path) -> None:
        """Regression: ``build`` selects ``config.y``, not a literal ``y`` column.

        The dataset is built from a real parquet so the cache build path runs,
        and the ``TokenBatch`` optional fields collate for a ``DataLoader``.
        """
        dataset_dir = tmp_path / "example"
        dataset_dir.mkdir()
        pl.DataFrame(
            {
                "id": [1, 2],
                "tokens": [[1, 2, 3], [4, 5]],
                "targets": [0.0, 1.0],
            }
        ).write_parquet(dataset_dir / "data.parquet")

        dataset = TextScalarDataset(
            config=_config(
                loc="example",
                x=["tokens"],
                y="targets",
                name="example",
                id_col="id",
                time_col=None,
                max_len=8,
                pad_token_id=0,
            ),
            source=LocalDataSource(base_dir=tmp_path, name="example"),
        )

        batches = [dataset[index] for index in range(len(dataset))]
        assert [batch.y.tolist() for batch in batches] == [0.0, 1.0]

        collated = collate_token_batches(batches)
        assert collated.y.shape == (2,)
        assert collated.weight is None
        assert collated.date is None
        assert collated.x.shape[0] == 2

    def test_concatenates_multiple_target_columns(self, tmp_path: Path) -> None:
        dataset_dir = tmp_path / "example"
        dataset_dir.mkdir()
        pl.DataFrame(
            {
                "id": [1, 2],
                "tokens": [[1, 2, 3], [4, 5]],
                "left": [0.0, 1.0],
                "right": [2.0, 3.0],
            }
        ).write_parquet(dataset_dir / "data.parquet")

        dataset = TextScalarDataset(
            config=_config(
                loc="example",
                x=["tokens"],
                y=["left", "right"],
                name="example",
                id_col="id",
                time_col=None,
                max_len=8,
                pad_token_id=0,
            ),
            source=LocalDataSource(base_dir=tmp_path, name="example"),
        )

        batches = [dataset[index] for index in range(len(dataset))]
        assert [batch.y.tolist() for batch in batches] == [[0.0, 2.0], [1.0, 3.0]]

        collated = collate_token_batches(batches)
        assert collated.y.shape == (2, 2)

    def test_drops_rows_with_a_null_in_any_target_column(
        self, tmp_path: Path
    ) -> None:
        dataset_dir = tmp_path / "example"
        dataset_dir.mkdir()
        pl.DataFrame(
            {
                "id": [1, 2],
                "tokens": [[1, 2, 3], [4, 5]],
                "left": [0.0, None],
                "right": [2.0, 3.0],
            }
        ).write_parquet(dataset_dir / "data.parquet")

        dataset = TextScalarDataset(
            config=_config(
                loc="example",
                x=["tokens"],
                y=["left", "right"],
                name="example",
                id_col="id",
                time_col=None,
                max_len=8,
                pad_token_id=0,
            ),
            source=LocalDataSource(base_dir=tmp_path, name="example"),
        )

        assert len(dataset) == 1
        assert dataset[0].y.tolist() == [0.0, 2.0]
