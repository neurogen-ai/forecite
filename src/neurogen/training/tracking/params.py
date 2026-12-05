"""Scalar param collection and guarded MLflow param logging.

The walker owns "what counts as a param": a new param source is one root at
the call site, a new field on any config dataclass or pydantic model is
picked up with no code change, and a new exotic field type is one branch in
the scalar filter. Nothing outside this module knows how collection works.

Contracts live in plans/legacy/implementation/v2.3.1.md (Foundational contracts);
the guarded log exists because the train pipeline reuses job.run_id on
resume (AD9), and MLflow params are immutable per run.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import fields as dataclass_fields, is_dataclass
from datetime import date, datetime
from typing import NamedTuple

import torch

try:  # polars support degrades gracefully; filter expressions log repr
    import polars as pl
except ImportError:  # pragma: no cover - polars is a hard dependency
    pl = None  # type: ignore[assignment]

from .param_keys import SUFFIX_RULES

logger = logging.getLogger(__name__)

LeafValue = bool | int | float | str

# MLflow caps param key and value lengths (mlflow 3.x validation limits:
# 250 chars for keys, 6000 for values). Truncate instead of raising; only
# exotic fields can hit this (release doc, friction points).
MLFLOW_MAX_PARAM_KEY_LENGTH = 250
MLFLOW_MAX_PARAM_VALUE_LENGTH = 6000

# Marker appended inside the value cap when a param is truncated, so a
# shortened filter expression is never mistaken for the whole expression.
_TRUNCATION_MARKER = "[truncated]"

# Machine-level values the checkpoint processor carries but that are never
# run wiring; the full-graph roots expose the processor, so these bare keys
# are dropped by the walker itself (AD9). ``showcase`` is pruned for the same
# reason: it is harness config whose bare ``offset``/``seed`` fields collide
# with the dataset offset and experiment seed and would raise at run start.
_NEVER_LOG_KEYS = frozenset(
    {"tracking_uri", "artifact_loc", "artifact_uri", "showcase"}
)

# Unset NumericsConfig precision fields mean "leave torch's defaults in
# place". They render as TORCH DEFAULT rather than None so a run's numeric
# contract is auditable without reading the config source; collect_scalars
# pairs the marker with the torch version the defaults resolve against.
# Origin paths match compose_train_params' ("strategy", strategy.config)
# root, plus the experiment module's harvested ``NUMERICS`` constant (AD8),
# which carries the same instance under ``module.NUMERICS``. Both origins
# must render the marker or the differing values raise as a bare-key
# collision in ``_add_leaf``.
_NUMERICS_FIELDS = (
    "matmul_fp32_precision",
    "cudnn_fp32_precision",
    "cudnn_conv_fp32_precision",
    "allow_bf16_reduced_precision_reduction",
    "allow_fp16_reduced_precision_reduction",
)
_TORCH_DEFAULT_PATHS = frozenset(
    f"{root}.{field}"
    for root in ("strategy.numerics", "module.NUMERICS")
    for field in _NUMERICS_FIELDS
)

_SCALAR_TYPES = (bool, int, float, str)


class Leaf(NamedTuple):
    value: LeafValue
    origin: str  # component path, e.g. "model.config.embedder" or "train"


try:  # pydantic support degrades gracefully in dataclass-only environments
    from pydantic import BaseModel
except ImportError:  # pragma: no cover - exercised only without pydantic
    BaseModel = None  # type: ignore[assignment, misc]


def _is_pydantic_model(obj: object) -> bool:
    return BaseModel is not None and isinstance(obj, BaseModel)


def _instance_fields(obj: object) -> list[str]:
    if is_dataclass(obj) and not isinstance(obj, type):
        return [f.name for f in dataclass_fields(obj)]  # type: ignore[arg-type]
    if _is_pydantic_model(obj):
        return list(type(obj).model_fields)
    return []


def _add_leaf(
    leaves: dict[str, Leaf], value: LeafValue, path: tuple[str, ...]
) -> None:
    origin = ".".join(path)
    bare_key = path[-1]
    existing = leaves.get(origin)
    if existing is not None:
        if existing.value == value:
            return
        raise KeyError(
            f"colliding paths {existing.origin!r} and {origin!r} share the "
            f"bare key {bare_key!r} but carry different values "
            f"({existing.value!r} vs {value!r})"
        )
    for other_origin, other in leaves.items():
        other_bare = other_origin.rsplit(".", 1)[-1]
        if other_bare == bare_key and other.value != value:
            if bare_key in SUFFIX_RULES:
                break  # tabled ambiguity; resolve_keys disambiguates
            raise KeyError(
                f"colliding paths {other_origin!r} and {origin!r} share the "
                f"bare key {bare_key!r} but carry different values "
                f"({other.value!r} vs {value!r})"
            )
    leaves[origin] = Leaf(value=value, origin=origin)


def _visit(obj: object, path: tuple[str, ...], leaves: dict[str, Leaf]) -> None:
    if path and path[-1] in _NEVER_LOG_KEYS:
        return
    if obj is None:
        # Unset numerics precision fields render as a marker instead of
        # "None"; every other None leaf keeps the plain rendering.
        origin = ".".join(path)
        value = "TORCH DEFAULT" if origin in _TORCH_DEFAULT_PATHS else "None"
        _add_leaf(leaves, value, path)
    elif isinstance(obj, _SCALAR_TYPES):
        _add_leaf(leaves, obj, path)
    elif isinstance(obj, Mapping):
        for key, value in obj.items():
            _visit(value, (*path, str(key)), leaves)
    elif (fields := _instance_fields(obj)):
        for name in fields:
            _visit(getattr(obj, name, None), (*path, name), leaves)
    elif isinstance(obj, (date, datetime)):
        # Dates stringify as their ISO form (e.g. "2015-01-01"), the value
        # the config source declares.
        _add_leaf(leaves, obj.isoformat(), path)
    elif pl is not None and isinstance(obj, pl.Expr):
        # Filter expressions log their repr under the existing cap;
        # log_params_guarded marks the truncation honestly.
        _add_leaf(leaves, repr(obj), path)
    elif isinstance(obj, torch.Tensor):
        # Tensors log shape and dtype, never values.
        _add_leaf(leaves, f"shape={tuple(obj.shape)}, dtype={obj.dtype}", path)
    elif isinstance(obj, (torch.device, torch.dtype)):
        # Allow list of torch scalars whose str() form is the run
        # information. Admission rule: add a type here only together with
        # its known string form and the transform for it. torch.dtype is
        # always "torch.<name>" ("torch.bfloat16" -> "bfloat16");
        # torch.device has no module prefix ("cpu", "cuda:0"). The
        # class-name fallback would record "dtype"/"device", which
        # distinguishes nothing between runs.
        if isinstance(obj, torch.dtype):
            _add_leaf(leaves, str(obj).rsplit(".", 1)[-1], path)
        else:
            _add_leaf(leaves, str(obj), path)
    elif isinstance(obj, (tuple, list)) and all(
        isinstance(x, _SCALAR_TYPES) for x in obj
    ):
        # Containers of scalars (e.g. WarmupCosineSpec.milestones) record
        # their repr instead of the useless "tuple"/"list" class name.
        _add_leaf(leaves, repr(obj), path)
    else:
        # Live objects (model, tracker, stream, ...) stringify as their
        # class name so run start never raises on a config that holds them
        # (release doc, friction points).
        _add_leaf(leaves, type(obj).__name__, path)


def collect_scalars(*roots: tuple[str, object]) -> dict[str, Leaf]:
    """Collect scalar leaves from param roots, keyed by component path.

    Recurse dataclass and pydantic BaseModel instances field by field;
    treat Mapping[str, scalar] roots as explicit leaves. Keep
    str/int/float/bool leaves; shorten allow-listed torch scalars
    (dtype -> "bfloat16", device -> "cuda:0") and containers of scalars
    via repr(); stringify other objects as their class name, with None as
    "None". Unset NumericsConfig precision fields render as "TORCH DEFAULT"
    instead, and when any such marker is present a "runtime.torch_version"
    leaf carrying torch.__version__ is added so the marker resolves against
    a concrete build. Raise KeyError naming the colliding paths when two
    bare leaves carry different values, except for bare keys named in
    SUFFIX_RULES, which resolve_keys disambiguates.

    The returned dict is keyed by full origin path, so a tabled leaf may
    appear under several origins with differing values.
    """
    leaves: dict[str, Leaf] = {}
    for name, obj in roots:
        _visit(obj, (name,), leaves)
    if any(leaf.value == "TORCH DEFAULT" for leaf in leaves.values()):
        # The marker is only meaningful against a concrete torch build. A
        # runtime root that already carries torch_version wins; nothing
        # declares one today.
        if "runtime.torch_version" not in leaves:
            _add_leaf(leaves, torch.__version__, ("runtime", "torch_version"))
    return leaves


def log_params_guarded(params: dict[str, str]) -> None:
    """Log params to the active MLflow run, truncating values to the MLflow
    cap instead of raising. Identical values are a no-op; changed values log
    a warning and keep the original (params are immutable per run). Empty
    values are skipped with a warning: some MLflow backends reject them
    ("Param value cannot be empty"), and a rejected log_params would raise
    out of run start, the one failure mode this guard exists to prevent.
    """
    import mlflow  # lazy so importing this module needs no mlflow

    run = mlflow.active_run()
    if run is None:
        raise RuntimeError("log_params_guarded requires an active MLflow run")
    existing: dict[str, str] = mlflow.get_run(run.info.run_id).data.params
    payload: dict[str, str] = {}
    for raw_key, raw_value in params.items():
        key = str(raw_key)[:MLFLOW_MAX_PARAM_KEY_LENGTH]
        value = str(raw_value)
        if len(value) > MLFLOW_MAX_PARAM_VALUE_LENGTH:
            value = (
                value[: MLFLOW_MAX_PARAM_VALUE_LENGTH - len(_TRUNCATION_MARKER)]
                + _TRUNCATION_MARKER
            )
        if value == "":
            logger.warning(
                "param %s has an empty value; skipping it (some MLflow "
                "backends reject empty param values)",
                key,
            )
            continue
        if key in existing:
            if existing[key] == value:
                continue
            logger.warning(
                "param %s already logged as %r on this run; keeping the "
                "original and ignoring %r (params are immutable per run; "
                "a changed value on resume means the run_id should have "
                "been new)",
                key,
                existing[key],
                value,
            )
            continue
        payload[key] = value
    if payload:
        mlflow.log_params(payload)


def log_resolved_batch_sizes(*, train_loader: object, val_loader: object) -> None:
    """Record the loader batch sizes the run actually uses as tags.

    Params carry the declared value (for example ``auto``) and are immutable
    per run. The resolved values are runtime observations, so they go in tags,
    which MLflow allows a resumed run to update. Logging them here keeps the
    declared and resolved values separately searchable.
    """
    import mlflow  # lazy so importing this module needs no mlflow

    if mlflow.active_run() is None:
        raise RuntimeError("log_resolved_batch_sizes requires an active MLflow run")
    tags: dict[str, str] = {}
    for name, loader in (("train", train_loader), ("val", val_loader)):
        batch_size = getattr(loader, "batch_size", None)
        if isinstance(batch_size, int):
            tags[f"resolved.batch_size_{name}"] = str(batch_size)
    if tags:
        mlflow.set_tags(tags)
