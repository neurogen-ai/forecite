"""Common source-handler contract and shared error formatting.

A source handler is a lazy, backend-specific description of where a dataset
lives. Constructing one never touches another backend's config; ``resolve()``
is the single place that validates the selected backend and makes the data
available on the local disk.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any, Literal, Self

Purpose = Literal["input", "output"]


class SourceConfigError(ValueError):
    """The selected source section is missing or invalid."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.hint = hint


class SourceNotFoundError(FileNotFoundError):
    """The selected source resolved, but the data or mount is not present."""


class SourceConfig:
    """Base for typed, validated source-section config objects."""

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> Self:
        """Build a config object from a raw TOML-style mapping."""
        raw = dict(data or {})
        allowed = {field.name for field in fields(cls)}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise SourceConfigError(
                f"unknown config key(s): {', '.join(unknown)}"
            )
        return cls(**raw)


def source_error_message(
    *,
    backend: str,
    loc: str,
    name: str,
    config_section: str,
    reason: str,
    dataset: str | None = None,
    resolved_path: Path | None = None,
    hint: str | None = None,
) -> str:
    """Canonical multi-line source error shared by every backend."""
    lines = [
        "Source resolution failed.",
        f"loc: {loc!r}",
        f"backend: {backend}",
        f"config: {config_section}",
    ]
    if dataset:
        lines.append(f"dataset: {dataset!r}")
    if name:
        lines.append(f"name: {name!r}")
    if resolved_path is not None:
        lines.append(f"resolved path: {resolved_path}")
    lines.append(f"reason: {reason}")
    if hint:
        lines.append(f"hint: {hint}")
    return "\n".join(lines)


class SourceHandler(ABC):
    """A lazy source definition that resolves to a local path on demand."""

    backend: str
    config_section: str
    config_type: type[SourceConfig]

    def __init__(
        self,
        *,
        loc: str,
        name: str,
        config: Mapping[str, Any] | SourceConfig | None = None,
        dataset: str | None = None,
        require_exists: bool = True,
    ) -> None:
        self.loc = loc
        self.name = name
        self.dataset = dataset
        self.require_exists = require_exists
        if isinstance(config, self.config_type):
            self.config = config
        else:
            try:
                self.config = self.config_type.from_mapping(config)
            except SourceConfigError as exc:
                raise self.config_error(str(exc), hint=exc.hint) from exc

    def config_error(
        self,
        reason: str,
        *,
        hint: str | None = None,
        resolved_path: Path | None = None,
    ) -> SourceConfigError:
        """Build a canonical error for the selected source."""
        return SourceConfigError(
            source_error_message(
                backend=self.backend,
                loc=self.loc,
                name=self.name,
                dataset=self.dataset,
                config_section=self.config_section,
                resolved_path=resolved_path,
                reason=reason,
                hint=hint,
            )
        )

    @abstractmethod
    def resolve(self) -> Path:
        """Validate this source and return the local path holding its data."""

    def source_identity(self) -> Mapping[Path, object] | None:
        """Optional identity map used by the dataset IPC cache stamp."""
        return None

    def describe(self) -> dict[str, object]:
        """Stable source description for diagnostics and the ``source`` app."""
        return {
            "backend": self.backend,
            "loc": self.loc,
            "name": self.name,
            "dataset": self.dataset,
            "config_section": self.config_section,
            "purpose": "input" if self.require_exists else "output",
        }


# The public API name used by dataset and pipeline type hints predates the
# handler split. It now names the abstract handler.
DataSource = SourceHandler


def get_source_identity(
    source: SourceHandler,
) -> Mapping[Path, object] | None:
    """Source identity mapping for a staged source, or ``None``."""
    return source.source_identity()
