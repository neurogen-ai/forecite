"""Unit tests for the experiment-level ``NumericsConfig``."""

import pytest
import torch
from pydantic import ValidationError

from config.numerics import NumericsConfig


def test_defaults_match_the_previous_cli_defaults() -> None:
    config = NumericsConfig()
    assert config.dtype == "bf16"
    assert config.mat_mul_precision == "high"
    assert config.allow_bf16_reduced_precision_reduction is True


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("fp32", torch.float32),
        ("bf16", torch.bfloat16),
        ("fp16", torch.float16),
    ],
)
def test_torch_dtype_mapping(name: str, expected: torch.dtype) -> None:
    assert NumericsConfig(dtype=name).torch_dtype is expected


def test_validation_rejects_unknown_values() -> None:
    with pytest.raises(ValidationError):
        NumericsConfig(dtype="fp8")
    with pytest.raises(ValidationError):
        NumericsConfig(mat_mul_precision="fast")


def test_apply_sets_matmul_precision_and_bf16_flag(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(torch, "set_float32_matmul_precision", calls.append)
    monkeypatch.setattr(
        torch.backends.cuda.matmul,
        "allow_bf16_reduced_precision_reduction",
        True,
    )

    NumericsConfig(
        dtype="fp32",
        mat_mul_precision="medium",
        allow_bf16_reduced_precision_reduction=False,
    ).apply()

    assert calls == ["medium"]
    assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
