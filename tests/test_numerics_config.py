"""Unit tests for the experiment-level ``NumericsConfig``."""

import logging

import pytest
import torch
from pydantic import ValidationError

from neurogen.config.numerics import NumericsConfig


class _Recorder:
    """Records attribute assignments so an order-sensitive apply is testable."""

    def __init__(self, name: str, calls: list[tuple[str, str, object]]) -> None:
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_calls", calls)

    def __setattr__(self, name: str, value: object) -> None:
        self._calls.append((self._name, name, value))
        object.__setattr__(self, name, value)


def _recording_backends(monkeypatch) -> list[tuple[str, str, object]]:
    """Install recording stand-ins for the cuda/cudnn backend modules."""
    calls: list[tuple[str, str, object]] = []
    matmul = _Recorder("cuda.matmul", calls)
    cudnn = _Recorder("cudnn", calls)
    conv = _Recorder("cudnn.conv", calls)
    object.__setattr__(cudnn, "conv", conv)
    monkeypatch.setattr(torch.backends.cuda, "matmul", matmul)
    monkeypatch.setattr(torch.backends, "cudnn", cudnn)
    return calls


def test_defaults_leave_torch_untouched() -> None:
    config = NumericsConfig()
    assert config.dtype == "bf16"
    assert config.matmul_fp32_precision is None
    assert config.cudnn_fp32_precision is None
    assert config.cudnn_conv_fp32_precision is None
    assert config.allow_bf16_reduced_precision_reduction is None
    assert config.allow_fp16_reduced_precision_reduction is None
    assert config.autocast is False
    assert config.autocast_dtype == "bf16"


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


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dtype", "fp8"),
        ("matmul_fp32_precision", "fast"),
        ("matmul_fp32_precision", "none"),
        ("cudnn_fp32_precision", "bf16"),
        ("cudnn_fp32_precision", "none"),
        ("cudnn_conv_fp32_precision", "none"),
        ("autocast_dtype", "fp32"),
    ],
)
def test_validation_rejects_unknown_values(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        NumericsConfig(**{field: value})


def test_apply_skips_none_fields(monkeypatch) -> None:
    calls = _recording_backends(monkeypatch)

    NumericsConfig().apply()

    assert calls == []


def test_apply_sets_five_flags_in_order(monkeypatch) -> None:
    calls = _recording_backends(monkeypatch)

    NumericsConfig(
        matmul_fp32_precision="ieee",
        cudnn_fp32_precision="ieee",
        cudnn_conv_fp32_precision="tf32",
        allow_bf16_reduced_precision_reduction=False,
        allow_fp16_reduced_precision_reduction=False,
    ).apply()

    assert calls == [
        ("cuda.matmul", "fp32_precision", "ieee"),
        ("cudnn", "fp32_precision", "ieee"),
        ("cudnn.conv", "fp32_precision", "tf32"),
        ("cuda.matmul", "allow_bf16_reduced_precision_reduction", False),
        ("cuda.matmul", "allow_fp16_reduced_precision_reduction", False),
    ]


def _fake_autocast(monkeypatch) -> list[tuple[object, object, object]]:
    """Record the kwargs ``autocast_context`` passes to ``torch.autocast``."""
    seen: list[tuple[object, object, object]] = []

    class _FakeAutocast:
        def __init__(self, device_type, dtype=None, enabled=True):
            seen.append((device_type, dtype, enabled))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(torch, "autocast", _FakeAutocast)
    return seen


def test_autocast_context_disabled_by_default(monkeypatch) -> None:
    seen = _fake_autocast(monkeypatch)
    with NumericsConfig().autocast_context("cpu"):
        pass
    assert seen == [("cpu", None, False)]


def test_autocast_context_enabled_uses_autocast_dtype(monkeypatch) -> None:
    seen = _fake_autocast(monkeypatch)
    config = NumericsConfig(autocast=True, autocast_dtype="fp16")
    with config.autocast_context("cuda"):
        pass
    assert seen == [("cuda", torch.float16, True)]


def test_warns_when_autocast_fp16(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="neurogen.config.numerics"):
        NumericsConfig(autocast=True, autocast_dtype="fp16")
    assert "GradScaler" in caplog.text


def test_warns_when_autocast_matches_dtype(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="neurogen.config.numerics"):
        NumericsConfig(autocast=True, autocast_dtype="bf16", dtype="bf16")
    assert "no-op" in caplog.text


def test_warns_when_fp16_params_with_bf16_autocast(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="neurogen.config.numerics"):
        NumericsConfig(autocast=True, autocast_dtype="bf16", dtype="fp16")
    assert "mixes parameter" in caplog.text


def test_warns_when_autocast_dtype_set_but_disabled(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="neurogen.config.numerics"):
        NumericsConfig(autocast=False, autocast_dtype="bf16")
    assert "ignored" in caplog.text


def test_warns_when_cudnn_conv_overrides_coarse(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="neurogen.config.numerics"):
        NumericsConfig(cudnn_fp32_precision="tf32", cudnn_conv_fp32_precision="ieee")
    assert "overrides" in caplog.text


def test_warns_when_conv_remains_tf32(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="neurogen.config.numerics"):
        NumericsConfig(cudnn_fp32_precision="ieee", cudnn_conv_fp32_precision="tf32")
    assert "remains TF32" in caplog.text
