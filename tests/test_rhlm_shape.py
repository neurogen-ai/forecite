"""Torch-free tests for RHLM output-shape math.

``src/neurogen/models/rhlm_shape.py`` is standalone, so load it by path;
importing it as ``neurogen.models.rhlm_shape`` would execute the heavy
``models`` package __init__.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "neurogen" / "models" / "rhlm_shape.py"
)


def _load_shape_module():
    spec = importlib.util.spec_from_file_location("_test_rhlm_shape", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SHAPE = _load_shape_module()
CFG = {"d_model": 512, "max_len": 128, "block_widths": [8, 16]}


def test_feature_dim_flattens_pooled_tokens() -> None:
    # 128 // (8 * 16) = 1 pooled token, so the flattened width is d_model.
    assert SHAPE.state_feature_dim(**CFG) == 512


def test_feature_dim_scales_with_max_len() -> None:
    assert (
        SHAPE.state_feature_dim(d_model=512, max_len=256, block_widths=[8, 16])
        == 1024
    )


def test_last_hidden_state_shape() -> None:
    assert SHAPE.output_shape_for(
        output="last_hidden_state", hidden_cutoff=1, n_cycles=16, **CFG
    ) == (512,)


def test_selected_hidden_shape_uses_cutoff() -> None:
    assert SHAPE.output_shape_for(
        output="selected_hidden", hidden_cutoff=4, n_cycles=16, **CFG
    ) == (4, 512)


def test_hidden_states_shape_uses_n_cycles() -> None:
    assert SHAPE.output_shape_for(
        output="hidden_states", hidden_cutoff=4, n_cycles=16, **CFG
    ) == (16, 512)


def test_unknown_output_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown output"):
        SHAPE.output_shape_for(
            output="nope", hidden_cutoff=1, n_cycles=16, **CFG
        )


def test_selected_hidden_cutoff_out_of_range() -> None:
    with pytest.raises(ValueError, match="hidden_cutoff"):
        SHAPE.output_shape_for(
            output="selected_hidden", hidden_cutoff=99, n_cycles=16, **CFG
        )


def test_last_hidden_state_ignores_cutoff_range() -> None:
    # The cutoff only constrains selected_hidden; the final state is always one.
    assert SHAPE.output_shape_for(
        output="last_hidden_state", hidden_cutoff=99, n_cycles=16, **CFG
    ) == (512,)


def test_block_reduction_larger_than_max_len_rejected() -> None:
    with pytest.raises(ValueError, match="no pooled state"):
        SHAPE.state_feature_dim(d_model=512, max_len=4, block_widths=[8, 16])
