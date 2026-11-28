"""Unit tests for the NaN diagnostics inspector (CPU only)."""

from __future__ import annotations

import torch
from torch import nn

from neurogen.training.diagnostics import (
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


class _RepeatedModuleModel(nn.Module):
    """Linear model that invokes the same submodule twice per forward."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.lin.weight.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(self.lin(x))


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
    assert "--- HIGH-LEVEL SUMMARY ---" in text
    assert "--- WEIGHTS ---" in text
    assert "--- GRADIENTS (accumulated weight deltas) ---" in text
    assert "--- ACTIVATIONS ---" in text
    assert "activation capture disabled" in text


def test_render_report_high_level_groups_by_top_level() -> None:
    probes = [
        _probe(name="encoder.a"),
        _probe(name="encoder.b"),
        _probe(name="decoder.c", nan_count=1),
    ]
    text = render_report(float("nan"), None, probes, [], None, 50)
    section = text.split("--- HIGH-LEVEL SUMMARY ---")[1].split("--- WEIGHTS ---")[0]
    rows = [
        line
        for line in section.splitlines()
        if line.startswith(("encoder", "decoder"))
    ]
    # The non-finite group is listed first.
    assert rows[0].startswith("decoder")
    assert "1/1" in rows[0]
    assert rows[1].startswith("encoder")


def test_activation_capture_keeps_repeated_invocations(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    model = _RepeatedModuleModel()
    inspector = NaNInspector(
        model, config=NaNDiagnosticsConfig(capture_activations=True)
    )
    inspector.install_hooks()

    model(torch.ones(1, 2))

    assert len(inspector._activations) == 2
    assert [capture.order for capture in inspector._activations] == [1, 2]
    text = inspector.report(loss=float("nan"))
    activation_section = text.split("--- ACTIVATIONS ---")[1]
    rows = [line for line in activation_section.splitlines() if line.startswith("ok")]
    assert len(rows) == 2
    assert rows[0].endswith("1")
    assert rows[1].endswith("2")


def test_activation_capture_resets_each_forward(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = _RepeatedModuleModel()
    inspector = NaNInspector(
        model, config=NaNDiagnosticsConfig(capture_activations=True)
    )
    inspector.install_hooks()

    model(torch.ones(1, 2))
    model(torch.ones(1, 2))

    # Only the most recent forward is retained, not both.
    assert len(inspector._activations) == 2
    assert [capture.order for capture in inspector._activations] == [1, 2]


def test_activation_capture_resets_when_forward_called_directly(
    tmp_path, monkeypatch
) -> None:
    """Strategies call ``model.forward(...)``, which must still reset.

    A root ``register_forward_pre_hook`` never fires for that call style, so
    the capture grew across the whole run instead of one forward pass.
    """
    monkeypatch.chdir(tmp_path)
    model = _RepeatedModuleModel()
    inspector = NaNInspector(
        model, config=NaNDiagnosticsConfig(capture_activations=True)
    )
    inspector.install_hooks()

    model.forward(torch.ones(1, 2))
    model.forward(torch.ones(1, 2))

    assert len(inspector._activations) == 2
    assert [capture.order for capture in inspector._activations] == [1, 2]


def test_remove_hooks_restores_original_forward(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = _ActivationModel()
    original_forward = model.forward
    inspector = NaNInspector(
        model, config=NaNDiagnosticsConfig(capture_activations=True)
    )
    inspector.install_hooks()
    assert model.forward is not original_forward

    inspector.remove_hooks()

    assert model.forward == original_forward


class _BareModel(nn.Module):
    """No submodules: ``named_modules`` yields only the skipped root."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def test_install_hooks_is_idempotent(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = _RepeatedModuleModel()
    original_forward = model.forward
    inspector = NaNInspector(
        model, config=NaNDiagnosticsConfig(capture_activations=True)
    )
    inspector.install_hooks()
    inspector.install_hooks()

    model.forward(torch.ones(1, 2))

    # A double wrap would reset twice and lose the first capture.
    assert [capture.order for capture in inspector._activations] == [1, 2]

    inspector.remove_hooks()
    assert model.forward == original_forward


def test_install_hooks_idempotent_without_submodules(
    tmp_path, monkeypatch
) -> None:
    """A model with no submodules leaves ``_handles`` empty after install."""
    monkeypatch.chdir(tmp_path)
    model = _BareModel()
    original_forward = model.forward
    inspector = NaNInspector(
        model, config=NaNDiagnosticsConfig(capture_activations=True)
    )
    inspector.install_hooks()
    assert inspector._handles == []
    inspector.install_hooks()

    inspector.remove_hooks()

    assert model.forward == original_forward


def test_report_nan_convenience_probes_weights_and_grads_only(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    text = report_nan(nn.Linear(2, 2), loss=float("nan"))
    assert "--- WEIGHTS ---" in text
    assert "--- GRADIENTS (accumulated weight deltas) ---" in text
    assert "activation capture disabled" in text


def test_approx_reflects_activation_capture(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = _ActivationModel()

    inspector = NaNInspector(model)
    assert inspector.approx is True

    inspector = NaNInspector(
        model, config=NaNDiagnosticsConfig(capture_activations=True)
    )
    assert inspector.approx is True
    inspector.install_hooks()
    # Hooks alone are not enough: nothing is captured until a forward runs.
    assert inspector.approx is True
    model(torch.ones(1, 2))
    assert inspector.approx is False
    inspector.remove_hooks()
    assert inspector.approx is True


def test_approx_true_when_capture_enabled_but_nothing_captured(
    tmp_path, monkeypatch
) -> None:
    """Hooks installed with no captured activation must still mark ``-approx``.

    Some modules are reached only through ``forward()`` and so never fire a
    hook; an empty capture is a weights-and-gradients-only report.
    """
    monkeypatch.chdir(tmp_path)
    model = _ActivationModel()
    inspector = NaNInspector(
        model, config=NaNDiagnosticsConfig(capture_activations=True)
    )
    inspector.install_hooks()

    assert inspector.approx is True
    inspector.report(loss=float("nan"))
    files = list((tmp_path / "logs").glob("nan_report_*.txt"))
    assert len(files) == 1
    assert files[0].name.endswith("-approx.txt")


def test_report_filename_marks_approx(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    NaNInspector(_WeightModel()).report(loss=float("nan"))
    files = list((tmp_path / "logs").glob("nan_report_*.txt"))
    assert len(files) == 1
    assert files[0].name.endswith("-approx.txt")


def test_report_filename_omits_approx_when_capturing(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = _ActivationModel()
    inspector = NaNInspector(
        model, config=NaNDiagnosticsConfig(capture_activations=True)
    )
    inspector.install_hooks()
    model(torch.ones(1, 2))
    inspector.report(loss=float("nan"))
    files = list((tmp_path / "logs").glob("nan_report_*.txt"))
    assert len(files) == 1
    assert not files[0].name.endswith("-approx.txt")
