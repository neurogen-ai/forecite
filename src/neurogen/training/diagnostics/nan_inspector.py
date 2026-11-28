"""NaN/Inf diagnostics for training failures.

Probes model weights, accumulated gradients, and (optionally) forward
activations so a non-finite loss can be traced to the module that first
produced it.  The module is deliberately standalone: it depends only on
``torch`` and the standard library, so it can be imported from a strategy,
a callback, or a one-off debugging script without pulling in the training
engine.

Design notes:

- Weight and gradient probes are free until a failure: they are read from
  ``named_parameters`` only when :meth:`NaNInspector.report` runs.
- Activation capture is opt-in.  Hooks keep 0-dim summary tensors on the
  device and never call ``.item()`` in the hook, so a capture-enabled run
  adds no host syncs to the training step.  The root module's ``forward`` is
  wrapped so the capture clears at the start of each pass: the strategies
  call ``model.forward(...)`` directly, which skips ``Module.__call__`` and
  therefore a ``register_forward_pre_hook``.  Repeated invocations of the
  same module are kept as separate, execution-ordered entries while memory
  stays bounded to one forward pass.
- The report opens with a high-level summary that rolls the probes up to the
  highest-level module names, so the first divergent part of the model is
  visible before the per-tensor tables.
- The report is rendered as plain text so it is readable in a terminal, a
  log file, or an MLflow artifact.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TensorProbe:
    """One probed tensor with its non-finite counts and summary statistics."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    nan_count: int
    inf_count: int
    total: float
    absmax: float
    # Module class name for activation probes; empty for weights/gradients.
    module_type: str = ""
    # Forward-execution index for activation probes; ``None`` otherwise.
    order: int | None = None

    @property
    def is_finite(self) -> bool:
        """Whether the tensor contains neither NaN nor Inf."""
        return self.nan_count == 0 and self.inf_count == 0

    @property
    def status(self) -> str:
        """Human-readable non-finite status for the report row."""
        if self.nan_count and self.inf_count:
            return "NAN+INF"
        if self.nan_count:
            return "NAN"
        if self.inf_count:
            return "INF"
        return "ok"


@dataclass
class NaNDiagnosticsConfig:
    """Configuration for :class:`NaNInspector`."""

    max_rows: int = 50
    capture_activations: bool = False


@dataclass
class _ActivationCapture:
    """Per-module activation summary kept on the device until report time."""

    name: str
    module_type: str
    shape: tuple[int, ...]
    dtype: str
    nan_count: Tensor
    inf_count: Tensor
    total: Tensor
    absmax: Tensor
    order: int


def _first_float_tensor(output: Any) -> Tensor | None:
    """Return the first floating-point tensor in a forward output, if any."""
    if isinstance(output, Tensor):
        return output if output.is_floating_point() else None
    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, Tensor) and item.is_floating_point():
                return item
    return None


def _probe_tensor(name: str, tensor: Tensor) -> TensorProbe:
    """Build a :class:`TensorProbe` from a tensor at report time."""
    if tensor.is_floating_point():
        nan_count = int(torch.isnan(tensor).sum().item())
        inf_count = int(torch.isinf(tensor).sum().item())
        total = float(tensor.sum().item())
        absmax = float(tensor.abs().max().item()) if tensor.numel() else 0.0
    elif tensor.is_complex():
        nan_count = int(torch.isnan(tensor).sum().item())
        inf_count = int(torch.isinf(tensor).sum().item())
        total = float(tensor.real.sum().item())
        absmax = float(tensor.abs().max().item()) if tensor.numel() else 0.0
    else:
        nan_count = 0
        inf_count = 0
        total = float(tensor.sum().item())
        absmax = (
            float(tensor.to(torch.float64).abs().max().item())
            if tensor.numel()
            else 0.0
        )
    return TensorProbe(
        name=name,
        shape=tuple(tensor.shape),
        dtype=str(tensor.dtype),
        nan_count=nan_count,
        inf_count=inf_count,
        total=total,
        absmax=absmax,
    )


class NaNInspector:
    """Inspect a model for NaN/Inf weights, gradients, and activations.

    Parameters
    ----------
    model:
        The model to inspect.
    config:
        Optional diagnostics configuration.  Defaults to
        :class:`NaNDiagnosticsConfig`.
    logger:
        Optional logger used for the report.  Defaults to the module logger.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        config: NaNDiagnosticsConfig | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.model = model
        self.config = config or NaNDiagnosticsConfig()
        self.logger = logger or logging.getLogger(__name__)
        self._handles: list[Any] = []
        self._activations: list[_ActivationCapture] = []
        self._order: int = 0
        self._original_forward: Callable[..., Any] | None = None

    @property
    def approx(self) -> bool:
        """Whether a report has no activations, i.e. is approximate.

        True when capture is disabled, no hooks are installed, or nothing was
        captured (submodules reached via ``forward()`` bypass the hooks), so a
        weights-and-gradients-only report is not mistaken for a full one.
        """
        return not (
            self.config.capture_activations
            and self._handles
            and self._activations
        )

    def install_hooks(self) -> None:
        """Register a forward hook on every named submodule.

        The root module's ``forward`` is wrapped so the capture clears and the
        execution counter restarts at the start of each pass.  The strategies
        call ``model.forward(...)`` rather than ``model(...)``, so a
        ``register_forward_pre_hook`` would never fire; wrapping the bound
        ``forward`` resets on either call style without touching the compiled
        ``__call__`` path.  The root module itself (empty name) is not probed.
        Calling this method twice is a no-op; call :meth:`remove_hooks` first
        to refresh hooks.
        """
        if self._handles or self._original_forward is not None:
            return
        self._install_forward_reset()
        for name, module in self.model.named_modules():
            if not name:
                continue
            handle = module.register_forward_hook(self._make_hook(name))
            self._handles.append(handle)

    def _install_forward_reset(self) -> None:
        """Wrap the model's ``forward`` so each call resets the capture."""
        original = self.model.forward
        self._original_forward = original

        def resetting_forward(*args: Any, **kwargs: Any) -> Any:
            self._reset_activations()
            return original(*args, **kwargs)

        setattr(self.model, "forward", resetting_forward)

    def remove_hooks(self) -> None:
        """Remove all registered hooks and clear captured activations.

        Idempotent: calling it when no hooks are installed is safe.
        """
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if self._original_forward is not None:
            setattr(self.model, "forward", self._original_forward)
            self._original_forward = None
        self._activations.clear()
        self._order = 0

    def _reset_activations(self) -> None:
        """Clear captured activations at the start of each forward pass."""
        self._activations.clear()
        self._order = 0

    def _make_hook(self, name: str) -> Callable[..., None]:
        """Build a forward hook that stores device-side summary tensors."""

        def hook(module: nn.Module, inputs: Any, output: Any) -> None:
            tensor = _first_float_tensor(output)
            if tensor is None:
                return
            absmax = (
                tensor.abs().max()
                if tensor.numel()
                else torch.zeros((), dtype=tensor.dtype, device=tensor.device)
            )
            self._order += 1
            self._activations.append(
                _ActivationCapture(
                    name=name,
                    module_type=type(module).__name__,
                    shape=tuple(tensor.shape),
                    dtype=str(tensor.dtype),
                    nan_count=torch.isnan(tensor).sum(),
                    inf_count=torch.isinf(tensor).sum(),
                    total=tensor.sum(),
                    absmax=absmax,
                    order=self._order,
                )
            )

        return hook

    def _probe_parameters(self) -> list[TensorProbe]:
        """Probe every parameter's current value."""
        return [
            _probe_tensor(name, param.data)
            for name, param in self.model.named_parameters()
        ]

    def _probe_grads(self) -> list[TensorProbe]:
        """Probe every accumulated gradient, skipping parameters without one."""
        probes: list[TensorProbe] = []
        for name, param in self.model.named_parameters():
            if param.grad is None:
                continue
            probes.append(_probe_tensor(name, param.grad))
        return probes

    def _probe_activations(self) -> list[TensorProbe]:
        """Materialise captured activation summaries into probes."""
        probes: list[TensorProbe] = []
        for capture in self._activations:
            probes.append(
                TensorProbe(
                    name=capture.name,
                    shape=capture.shape,
                    dtype=capture.dtype,
                    nan_count=int(capture.nan_count.item()),
                    inf_count=int(capture.inf_count.item()),
                    total=float(capture.total.item()),
                    absmax=float(capture.absmax.item()),
                    module_type=capture.module_type,
                    order=capture.order,
                )
            )
        return probes

    def report(self, *, loss: float | Tensor, step: int | None = None) -> str:
        """Render and log a diagnostics report for a non-finite loss.

        Weights and gradients are always probed.  Activations are included
        only when ``config.capture_activations`` is true and hooks are
        installed.  The rendered text is returned so callers can attach it to
        an exception or an artifact.
        """
        weight_probes = self._probe_parameters()
        grad_probes = self._probe_grads()
        activation_probes: list[TensorProbe] | None
        if self.config.capture_activations and self._handles:
            activation_probes = self._probe_activations()
        else:
            activation_probes = None

        text = render_report(
            loss,
            step,
            weight_probes,
            grad_probes,
            activation_probes,
            self.config.max_rows,
        )
        self.logger.error("%s", text)

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        suffix = "-approx" if self.approx else ""
        path = Path("logs") / f"nan_report_{stamp}{suffix}.txt"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 - diagnostics must never mask the crash
            self.logger.warning("failed to write NaN report to %s: %s", path, exc)
        return text


def _fmt_float(value: float | Tensor) -> str:
    """Format a scalar for the report, handling NaN and Inf explicitly."""
    if isinstance(value, Tensor):
        value = float(value.detach().item())
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.4g}"


def _section_count(label: str, probes: Sequence[TensorProbe]) -> str:
    """Render ``label: non-finite/total non-finite`` for the summary line."""
    total = len(probes)
    non_finite = sum(1 for probe in probes if not probe.is_finite)
    return f"{label}: {non_finite}/{total} non-finite"


def _render_rows(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Render a header and rows with left-aligned, auto-sized columns."""
    widths = [len(column) for column in header]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    lines = [
        "  ".join(cell.ljust(width) for cell, width in zip(header, widths)).rstrip()
    ]
    for row in rows:
        lines.append(
            "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
        )
    return lines


def _render_table(probes: Sequence[TensorProbe]) -> list[str]:
    """Render rows with the fixed diagnostics column set."""
    header = [
        "status",
        "nan",
        "inf",
        "sum",
        "absmax",
        "shape",
        "dtype",
        "type",
        "name",
        "idx",
    ]
    rows = [
        [
            probe.status,
            str(probe.nan_count),
            str(probe.inf_count),
            _fmt_float(probe.total),
            _fmt_float(probe.absmax),
            str(probe.shape),
            probe.dtype,
            probe.module_type or "-",
            probe.name,
            str(probe.order) if probe.order is not None else "-",
        ]
        for probe in probes
    ]
    return _render_rows(header, rows)


def _render_section(
    title: str,
    probes: Sequence[TensorProbe],
    max_rows: int,
    *,
    disabled: bool = False,
) -> list[str]:
    """Render one section header, pointer, table, and overflow marker."""
    lines = [f"--- {title} ---"]
    if disabled:
        lines.append(
            "activation capture disabled (no hooks installed or "
            "config.capture_activations=False)"
        )
        return lines
    non_finite = [probe for probe in probes if not probe.is_finite]
    pointer = non_finite[0].name if non_finite else "none"
    lines.append(f"first non-finite: {pointer}")
    ordered = sorted(probes, key=lambda probe: probe.is_finite)
    shown = ordered[:max_rows]
    lines.extend(_render_table(shown))
    if len(ordered) > max_rows:
        lines.append(f"(+{len(ordered) - max_rows} more)")
    return lines


def _top_level(name: str) -> str:
    """Highest-level module name for a probe: the first dotted component."""
    return name.split(".", 1)[0]


_STATUS_RANK = {"ok": 0, "NAN": 1, "INF": 1, "NAN+INF": 2}


def _probe_order_key(probe: TensorProbe) -> tuple[float, str]:
    """Sort key preferring execution order, falling back to name."""
    order = math.inf if probe.order is None else float(probe.order)
    return (order, probe.name)


def _render_high_level(
    weight_probes: Sequence[TensorProbe],
    grad_probes: Sequence[TensorProbe],
    activation_probes: Sequence[TensorProbe] | None,
    max_rows: int,
) -> list[str]:
    """Roll probes up to the highest-level module names.

    Non-finite groups come first, each ordered by its earliest non-finite
    probe (execution order for activations, name otherwise), so the section
    narrows down where something first diverged before the per-tensor tables.
    """
    lines = ["--- HIGH-LEVEL SUMMARY ---"]
    sources: list[tuple[str, Sequence[TensorProbe] | None]] = [
        ("weights", weight_probes),
        ("grads", grad_probes),
        ("acts", activation_probes),
    ]
    groups: dict[str, dict[str, list[TensorProbe]]] = {}
    for label, probes in sources:
        if not probes:
            continue
        for probe in probes:
            groups.setdefault(_top_level(probe.name), {}).setdefault(label, []).append(
                probe
            )

    if not groups:
        lines.append("(no probes)")
        return lines

    def _counts(probes: list[TensorProbe] | None) -> str:
        if probes is None:
            return "-"
        non_finite = sum(1 for probe in probes if not probe.is_finite)
        return f"{non_finite}/{len(probes)}"

    entries: list[tuple[bool, tuple[float, str], list[str]]] = []
    for group, by_source in groups.items():
        all_probes = [probe for probes in by_source.values() for probe in probes]
        non_finite = [probe for probe in all_probes if not probe.is_finite]
        first = min(non_finite or all_probes, key=_probe_order_key)
        worst = max(
            (probe.status for probe in all_probes),
            key=lambda status: _STATUS_RANK[status],
        )
        if non_finite:
            source = next(
                (
                    label
                    for label, probes in by_source.items()
                    if any(first is probe for probe in probes)
                ),
                "-",
            )
            first_name = first.name
            index = str(first.order) if first.order is not None else "-"
        else:
            source = "-"
            first_name = "none"
            index = "-"
        entries.append(
            (
                bool(non_finite),
                _probe_order_key(first),
                [
                    group,
                    _counts(by_source.get("weights")),
                    _counts(by_source.get("grads")),
                    _counts(by_source.get("acts")),
                    worst,
                    first_name,
                    source,
                    index,
                ],
            )
        )
    # Non-finite groups first, each by its earliest non-finite probe.
    entries.sort(key=lambda entry: (not entry[0], entry[1]))

    header = [
        "group",
        "weights",
        "grads",
        "acts",
        "worst",
        "first non-finite",
        "src",
        "idx",
    ]
    rows = [entry[2] for entry in entries]
    lines.extend(_render_rows(header, rows[:max_rows]))
    if len(rows) > max_rows:
        lines.append(f"(+{len(rows) - max_rows} more)")
    lines.append(
        "(first non-finite: execution order for activations, name order otherwise)"
    )
    return lines


def render_report(
    loss: float | Tensor,
    step: int | None,
    weight_probes: Sequence[TensorProbe],
    grad_probes: Sequence[TensorProbe],
    activation_probes: Sequence[TensorProbe] | None,
    max_rows: int,
) -> str:
    """Render a NaN diagnostics report as plain text.

    Pure function: it does not touch the model, the logger, or the filesystem.
    ``activation_probes`` is ``None`` when activation capture is disabled.
    """
    banner = "=" * 80
    header = f"NaN DIAGNOSTICS — loss={_fmt_float(loss)}"
    if step is not None:
        header += f" step={step}"

    summary_parts = [
        _section_count("weights", weight_probes),
        _section_count("gradients", grad_probes),
    ]
    if activation_probes is None:
        summary_parts.append("activations: capture disabled")
    else:
        summary_parts.append(_section_count("activations", activation_probes))

    lines = [banner, header, " | ".join(summary_parts), banner]
    lines.extend(
        _render_high_level(weight_probes, grad_probes, activation_probes, max_rows)
    )
    lines.append("")
    lines.extend(_render_section("WEIGHTS", weight_probes, max_rows))
    lines.append("")
    lines.extend(
        _render_section(
            "GRADIENTS (accumulated weight deltas)", grad_probes, max_rows
        )
    )
    lines.append("")
    lines.extend(
        _render_section(
            "ACTIVATIONS",
            activation_probes or [],
            max_rows,
            disabled=activation_probes is None,
        )
    )
    return "\n".join(lines) + "\n"


def report_nan(
    model: nn.Module,
    *,
    loss: float | Tensor,
    config: NaNDiagnosticsConfig | None = None,
    logger: logging.Logger | None = None,
) -> str:
    """Convenience wrapper that probes weights and gradients only."""
    inspector = NaNInspector(model, config=config, logger=logger)
    return inspector.report(loss=loss)
