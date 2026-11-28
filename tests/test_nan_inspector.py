"""Unit tests for the NaN diagnostics inspector (CPU only)."""

from __future__ import annotations

import torch
from torch import nn

from training.diagnostics import (
    NaNInspector,
    NaNDiagnosticsConfig,
    TensorProbe,
    render_report,
    report_nan,
)


def _probe(**overrides: object) -> TensorProbe:
    base = {
        "name": "p",
        "shape": (2,),
        "dtype": "float32",
        "nan_count": 0,
        "inf_count": 0,
        "total": 0.0,
        "absmax": 0.0,
    }
    base.update(overrides)
    return TensorProbe(**base)  # type: ignore[arg-type]


def test_tensor_probe_status_and_is_finite() -> None:
    assert _probe().status == "ok"
    assert _probe().is_finite is True
    assert _probe(nan_count=1).status == "NAN"
    assert _probe(nan_count=1).is_finite is False
    assert _probe(inf_count=1).status == "INF"
    assert _probe(inf_count=1).is_finite is False
    assert _probe(nan_count=1, inf_count=1).status == "NAN+INF"
    assert _probe(nan_count=1, inf_count=1).is_finite is False


class _WeightModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, 2))
        with torch.no_grad():
            self.weight[0, 0] = float("nan")
            self.weight[1, 1] = float("inf")


def test_weight_nan_and_inf_detection(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    inspector = NaNInspector(_WeightModel())
    text = inspector.report(loss=float("nan"))
    assert "--- WEIGHTS ---" in text
    assert "NAN+INF" in text
    assert "weight" in text


def test_grad_detection(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = nn.Linear(2, 2)
    model.weight.grad = torch.zeros_like(model.weight)
    model.weight.grad[0, 0] = float("nan")
    inspector = NaNInspector(model)
    text = inspector.report(loss=float("nan"))
    grad_section = text.split("--- GRADIENTS (accumulated weight deltas) ---")[1]
    assert "NAN" in grad_section
    assert "weight" in grad_section


class _ActivationModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.lin.weight.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


def test_activation_hook_capture_then_remove(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = _ActivationModel()
    inspector = NaNInspector(
        model, config=NaNDiagnosticsConfig(capture_activations=True)
    )
    inspector.install_hooks()
    assert inspector._handles

    model(torch.tensor([[float("nan"), 1.0]]))
    text = inspector.report(loss=float("nan"))
    activation_section = text.split("--- ACTIVATIONS ---")[1]
    assert "NAN" in activation_section
    assert "lin" in activation_section
    # The module class name is surfaced in the ``type`` column.
    assert "Linear" in activation_section

    inspector.remove_hooks()
    assert inspector._handles == []
    text_after = inspector.report(loss=float("nan"))
    assert "activation capture disabled" in text_after


def test_render_report_orders_non_finite_first() -> None:
    probes = [
        _probe(name="a"),
        _probe(name="b", nan_count=1),
        _probe(name="c"),
        _probe(name="d", inf_count=1),
    ]
    text = render_report(float("nan"), None, probes, [], None, 50)
    rows = [
        line for line in text.splitlines() if line.startswith(("NAN", "INF", "ok"))
    ]
    assert "b" in rows[0]
    assert "d" in rows[1]
    assert "a" in rows[2]
    assert "c" in rows[3]


def test_render_report_caps_rows() -> None:
    probes = [_probe(name=f"p{i}") for i in range(5)]
    text = render_report(float("nan"), None, probes, [], None, 2)
    assert "(+3 more)" in text


def test_render_report_section_headers() -> None:
    text = render_report(float("nan"), None, [], [], None, 50)
    assert "=" in text
    assert "--- WEIGHTS ---" in text
    assert "--- GRADIENTS (accumulated weight deltas) ---" in text
    assert "--- ACTIVATIONS ---" in text
    assert "activation capture disabled" in text


def test_report_nan_convenience_probes_weights_and_grads_only(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    text = report_nan(nn.Linear(2, 2), loss=float("nan"))
    assert "--- WEIGHTS ---" in text
    assert "--- GRADIENTS (accumulated weight deltas) ---" in text
    assert "activation capture disabled" in text
