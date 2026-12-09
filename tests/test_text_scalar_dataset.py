"""``TextScalarDataset``: target formatting and cache-manifest exclusions.

The scalar dataset is the classification sibling of ``TextSequenceDataset``:
``y`` comes from a dedicated column and is passed through a per-row formatter.
These tests cover the config surface, the formatter wiring, the truncation
window, and the cache allowlist (``max_len``/``offset`` no longer invalidate).
"""

from __future__ import annotations

import multiprocessing
import pickle

import polars as pl
import pytest
import torch
from pydantic import ValidationError

from neurogen.data.datasets.text_scalar_dataset import (
    TextScalarDataset,
    TextScalarDatasetConfig,
    cache_manifest,
)
from neurogen.data.datasets.types import TokenBatch
from neurogen.data.formaters.scalar import (
    ThresholdTargetFormater,
    cast_scalar_target,
)

BOS_ID = 256
EOS_ID = 257


class _SourceStub:
    """Minimal source handler whose identity is stable."""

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


def _manifest(config: TextScalarDatasetConfig) -> dict[str, object]:
    return cache_manifest(
        config,
        name=config.name,
        dataset_class="TextScalarDataset",
        source=[],
    )


def _dataset_for_row(
    row: list[int],
    y: object,
    *,
    max_len: int = 5,
    pad: bool = True,
    truncate: bool = True,
    pad_value: int = 0,
    truncate_method: str = "truncate",
    min_len: int = 0,
    formatter: object = cast_scalar_target,
) -> TextScalarDataset:
    """Minimal dataset instance: enough state for ``__getitem__`` only."""
    ds = object.__new__(TextScalarDataset)
    ds.df_x = pl.DataFrame({"x": [row]})
    ds.df_y = pl.DataFrame({"y": [y]})
    ds.as_tensor = lambda value: torch.tensor(value)  # type: ignore[method-assign]
    ds.pad = pad
    ds.max_len = max_len
    ds.min_len = min_len
    ds.pad_value = pad_value
    ds.truncate = truncate
    ds.truncate_method = truncate_method
    ds.trunc_seed = 0
    ds.epoch_counter = multiprocessing.Value("i", 0)
    ds.add_special_tokens = False
    ds.bos_id = None
    ds.eos_id = None
    ds.return_id = False
    ds.formatter = formatter
    return ds


# --- config ---------------------------------------------------------------


def test_config_defaults_disable_injection() -> None:
    config = _config()

    assert config.add_special_tokens is False
    assert config.tokenizer_name is None
    assert config.y == "label"


def test_config_rejects_specials_without_tokenizer_name() -> None:
    with pytest.raises(ValidationError, match="requires tokenizer_name"):
        _config(add_special_tokens=True)

    assert _config(add_special_tokens=False).tokenizer_name is None


def test_config_rejects_unknown_offset_field() -> None:
    # ``offset`` belongs to the sequence dataset; the scalar config must not
    # silently accept it.
    with pytest.raises(ValidationError):
        _config(offset=3)


# --- manifest -------------------------------------------------------------


def test_manifest_excludes_per_item_fields() -> None:
    manifest = _manifest(_config())

    assert "max_len" not in manifest
    assert "offset" not in manifest
    assert "truncate" not in manifest
    assert "truncate_method" not in manifest
    # The target column shapes the cached frame and stays in the manifest.
    assert manifest["y"] == "label"
    assert manifest["drop_over_length"] is False
    assert manifest["drop_max_len"] is None


def test_manifest_records_drop_max_len_only_when_dropping() -> None:
    dropping = _manifest(_config(max_len=16, truncate_method="drop"))
    assert dropping["drop_over_length"] is True
    assert dropping["drop_max_len"] == 16

    truncating = _manifest(_config(max_len=16, truncate_method="truncate"))
    assert truncating["drop_over_length"] is False
    assert truncating["drop_max_len"] is None


# --- getitem --------------------------------------------------------------


def test_default_formatter_returns_one_float() -> None:
    batch = _dataset_for_row([1, 2, 3], 1.0)[0]

    assert isinstance(batch, TokenBatch)
    assert batch.y.shape == (1,)
    assert batch.y.dtype == torch.float32
    assert batch.y.tolist() == [1.0]


def test_threshold_formatter_binarises_the_target() -> None:
    formatter = ThresholdTargetFormater(thresholds=[0.5])

    upper = _dataset_for_row([1, 2, 3], 0.7, formatter=formatter)[0].y
    boundary = _dataset_for_row([1, 2, 3], 0.5, formatter=formatter)[0].y

    assert upper.tolist() == [1]
    assert upper.shape == (1,)
    assert upper.dtype == torch.long
    # ``right=False`` keeps an exact boundary value in the lower class.
    assert boundary.tolist() == [0]


def test_threshold_formatter_three_class_boundaries() -> None:
    formatter = ThresholdTargetFormater(thresholds=[0.25, 0.50, 0.75])

    cases = {
        -1.0: 0,
        0.0: 0,
        0.25: 0,
        0.2501: 1,
        0.50: 1,
        0.5001: 2,
        0.75: 2,
        0.7501: 3,
        99.0: 3,
    }
    for value, expected in cases.items():
        y = _dataset_for_row([1, 2, 3], value, formatter=formatter)[0].y
        assert y.tolist() == [expected], value
        assert y.shape == (1,)
        assert y.dtype == torch.long


def test_threshold_formatter_single_boundary() -> None:
    formatter = ThresholdTargetFormater(thresholds=[0.0])

    assert _dataset_for_row([1, 2, 3], 0.0, formatter=formatter)[0].y.tolist() == [0]
    assert _dataset_for_row([1, 2, 3], 1e-9, formatter=formatter)[0].y.tolist() == [1]


def test_threshold_formatter_normalises_to_picklable_tuple() -> None:
    formatter = ThresholdTargetFormater(thresholds=[0.25, 0.5])

    assert formatter.thresholds == (0.25, 0.5)
    assert pickle.loads(pickle.dumps(formatter)) == formatter


def test_threshold_formatter_rejects_empty_boundaries() -> None:
    with pytest.raises(ValueError, match="at least one boundary"):
        ThresholdTargetFormater(thresholds=[])


@pytest.mark.parametrize(
    "thresholds",
    [
        [0.5, 0.5],
        [0.5, 0.25],
        [0.25, 0.5, 0.5],
    ],
)
def test_threshold_formatter_rejects_non_increasing_boundaries(
    thresholds: list[float],
) -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        ThresholdTargetFormater(thresholds=thresholds)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_threshold_formatter_rejects_non_finite_boundaries(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        ThresholdTargetFormater(thresholds=[bad])


def test_target_is_independent_of_truncation() -> None:
    # x is truncated to max_len, but y is read whole from its own column.
    batch = _dataset_for_row([1, 2, 3, 4, 5, 6, 7], 1.0, max_len=5)[0]

    assert batch.x.tolist() == [1, 2, 3, 4, 5]
    assert batch.y.tolist() == [1.0]


def test_no_truncate_keeps_full_source() -> None:
    batch = _dataset_for_row([1, 2, 3, 4, 5, 6], 0.0, max_len=5, truncate=False)[0]

    assert batch.x.tolist() == [1, 2, 3, 4, 5, 6]
    assert batch.mask.tolist() == [True] * 6


def test_special_tokens_wrap_x_but_not_y() -> None:
    ds = _dataset_for_row([1, 2, 3], 7.0, max_len=8)
    ds.add_special_tokens = True
    ds.bos_id = BOS_ID
    ds.eos_id = EOS_ID

    batch = ds[0]

    assert batch.x.tolist() == [BOS_ID, 1, 2, 3, EOS_ID, 0, 0, 0]
    assert batch.mask.tolist() == [True, True, True, True, True, False, False, False]
    # The target is a separate column, unaffected by BOS/EOS wrapping.
    assert batch.y.tolist() == [7.0]


def test_formatter_is_forwarded_through_config_copies(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy = tmp_path / "part.parquet"
    dummy.write_bytes(b"")
    monkeypatch.setattr(
        "neurogen.data.datasets.text_scalar_dataset.assert_dataset_present",
        lambda source, name: tmp_path,
    )
    monkeypatch.setattr(
        "neurogen.data.datasets.text_scalar_dataset.load_or_build",
        lambda **kwargs: {
            "x": pl.DataFrame({"x": [[1, 2, 3]]}),
            "y": pl.DataFrame({"y": [0.5]}),
        },
    )
    formatter = ThresholdTargetFormater(thresholds=[0.3])
    ds = TextScalarDataset(
        config=_config(),
        source=_SourceStub(),
        formatter=formatter,
    )

    assert ds.with_config(pad=False).formatter is formatter
    assert ds.with_window(t_start=None, t_end=None).formatter is formatter


def test_dataset_thresholds_convenience_builds_the_formatter(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "neurogen.data.datasets.text_scalar_dataset.assert_dataset_present",
        lambda source, name: tmp_path,
    )
    monkeypatch.setattr(
        "neurogen.data.datasets.text_scalar_dataset.load_or_build",
        lambda **kwargs: {
            "x": pl.DataFrame({"x": [[1, 2, 3]]}),
            "y": pl.DataFrame({"y": [0.5]}),
        },
    )

    ds = TextScalarDataset(
        config=_config(return_id=False),
        source=_SourceStub(),  # type: ignore[arg-type]
        thresholds=[0.5],
    )

    assert isinstance(ds.formatter, ThresholdTargetFormater)
    assert ds.formatter.thresholds == (0.5,)
    assert ds[0].y.tolist() == [0]
    assert ds.with_config(pad=False).formatter is ds.formatter
    assert ds.with_window(t_start=None, t_end=None).formatter is ds.formatter


def test_dataset_rejects_formatter_and_thresholds_together() -> None:
    formatter = ThresholdTargetFormater(thresholds=[0.5])

    with pytest.raises(ValueError, match="either formatter or thresholds"):
        TextScalarDataset(
            config=_config(),
            source=_SourceStub(),  # type: ignore[arg-type]
            formatter=formatter,
            thresholds=[0.25],
        )


# --- real build path ------------------------------------------------------


def test_build_reads_the_configured_target_column(tmp_path) -> None:
    """Regression: ``build`` selects ``config.y``, not a literal ``y`` column.

    The dataset is built from a real parquet so the cache build path runs, and
    the ``TokenBatch`` optional fields collate for a ``DataLoader``.
    """
    from neurogen.data.datasets.types import collate_token_batches
    from neurogen.data.sources.local import LocalDataSource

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
    assert [batch.y.tolist() for batch in batches] == [[0.0], [1.0]]

    collated = collate_token_batches(batches)
    assert collated.weight is None
    assert collated.date is None
    assert collated.x.shape[0] == 2
