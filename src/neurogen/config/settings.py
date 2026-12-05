"""Resolve the root ``--settings`` machine-settings document.

The document is TOML fetched through :func:`neurogen.config.source.resolve_config_source`,
so local paths, ``file://``, ``http(s)://``, ``s3://`` and ``mlflow://`` all use
the same transport policy and provenance rules as ``--config``. A supplied
document *replaces* the project ``config.toml``; it never merges with it.

The document carries the ``[env]``, ``[models]``, ``[runtime]``, ``[source]``,
and ``[image]`` tables; ``[image]`` holds the machine-specific build inputs
for ``neurogen image export`` and is independent of ``[runtime.modal]``.

Module scope stays standard-library plus :mod:`neurogen.config.source` so
``import neurogen.config.settings`` keeps the CLI import-weight guarantee.
Provider SDKs are still imported lazily by the source resolver's branches.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit

from neurogen.config.source import resolve_config_source

if TYPE_CHECKING:
    from neurogen.config.env import Env

#: Top-level tables the machine-settings document may contain. They mirror the
#: keys ``load_env`` reads from the project document.
SUPPORTED_SETTINGS_TABLES = frozenset(
    {"env", "image", "models", "runtime", "source"}
)


@dataclass(frozen=True)
class _SourceEnv:
    """The slice of :class:`Env` the config resolver reads for ``mlflow://``."""

    tracking_uri: str
    artifact_uri: str = "mlflow://"


def resolve_settings(
    spec: str | None, *, tracking_uri: str | None = None
) -> dict[str, Any]:
    """Resolve a ``--settings`` spec to the parsed TOML document.

    ``None`` means no explicit document; the caller falls back to the project
    ``config.toml``. ``mlflow://`` sources need a tracking URI from the app
    flag or ``MLFLOW_TRACKING_URI`` and fail before any fetch when neither is
    present, because the server address is never embedded in the source.
    """
    if spec is None:
        return {}
    if not spec:
        raise ValueError(
            "Machine settings source is empty; pass a path, file://, "
            "http(s)://, s3://, or mlflow:// location"
        )

    resolved_tracking_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
    scheme = urlsplit(spec).scheme.lower()
    if scheme == "mlflow" and not resolved_tracking_uri:
        raise ValueError(
            "mlflow:// machine settings require a tracking URI from "
            "--tracking-uri or MLFLOW_TRACKING_URI; the server address is "
            "never embedded in the settings source"
        )

    source_env = cast(
        "Env",
        _SourceEnv(tracking_uri=resolved_tracking_uri or ""),
    )
    resolved = resolve_config_source(spec, env=source_env)

    try:
        document = tomllib.loads(resolved.data.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(
            f"Machine settings at {resolved.location} are not valid TOML: {exc}"
        ) from exc

    _validate_document(document, location=resolved.location)
    return document


def _validate_document(document: dict[str, Any], *, location: str) -> None:
    """Reject unknown top-level tables and non-table known sections."""
    unknown = sorted(set(document) - SUPPORTED_SETTINGS_TABLES)
    if unknown:
        supported = ", ".join(sorted(SUPPORTED_SETTINGS_TABLES))
        raise ValueError(
            f"Machine settings at {location} contain unsupported top-level "
            f"tables {unknown}; supported tables: {supported}"
        )
    for name in sorted(SUPPORTED_SETTINGS_TABLES & set(document)):
        if not isinstance(document[name], dict):
            raise ValueError(
                f"Machine settings at {location}: [{name}] must be a TOML "
                f"table, got {type(document[name]).__name__}"
            )
