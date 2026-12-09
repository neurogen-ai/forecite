"""Common source-handler contract and shared error formatting.

A source handler is a lazy, backend-specific description of where a dataset
lives. It owns dataset input and output paths, not artifact transport.
Constructing one never touches another backend's config; ``resolve()`` is the
single place that validates the selected backend and returns the local dataset
path. Input resolution acquires the data. Output resolution only names the path
the ETL pipeline writes. S3 dataset upload is not implemented yet. Artifact and
checkpoint uploads belong to the artifact processors and never go through this
module.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError


class SourceConfigError(ValueError):
    """The selected source section is missing or invalid."""


class SourceNotFoundError(FileNotFoundError):
    """The selected source resolved, but the data or mount is not present."""


def _validation_reason(exc: ValidationError) -> str:
    """One concise line from a Pydantic config validation failure."""
    error = exc.errors()[0]
    location = ".".join(str(part) for part in error.get("loc", ()))
    message = str(error.get("msg", "invalid value"))
    return f"{location}: {message}" if location else message


class SourceConfig(BaseModel):
    """Base for typed source-section config objects."""

    model_config = ConfigDict(extra="forbid", frozen=True)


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
    """A dataset source or destination that resolves to a local path.

    ``resolve()`` acquires and validates input data. ``resolve_output()``
    returns the local path an ETL pipeline writes. Artifact processors own
    artifact transport and are a separate concern.
    """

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
    ) -> None:
        self.loc = loc
        self.name = name
        self.dataset = dataset
        if isinstance(config, self.config_type):
            self.config = config
        else:
            try:
                self.config = self.config_type.model_validate(config or {})
            except ValidationError as exc:
                raise self.config_error(_validation_reason(exc)) from exc

    def __eq__(self, other: object) -> bool:
        """Compare handlers by description, not by object identity.

        Jobs are pickled across the Modal boundary, so a restored handler is a
        different object holding the same description. Equality therefore
        compares the handler type and the constructor inputs. Resolved state
        (staging paths, clients) is not part of the description.
        """
        if not isinstance(other, SourceHandler):
            return NotImplemented
        return (
            type(self) is type(other)
            and self.loc == other.loc
            and self.name == other.name
            and self.dataset == other.dataset
            and self.config == other.config
        )

    # Defining __eq__ drops the inherited object.__hash__. The config values
    # can hold a live client (see S3SourceConfig), so handlers stay unhashable
    # rather than gaining a hash built from unsafe fields.
    __hash__ = None  # type: ignore[assignment]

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

    def resolve_output(self) -> Path:
        """Return a local output path for this dataset destination."""
        raise NotImplementedError(
            f"{self.backend} dataset output is not implemented"
        )

    def source_identity(self) -> Mapping[Path, object] | None:
        """Optional identity map used by the dataset IPC cache stamp."""
        return None

    def describe(self) -> dict[str, object]:
        """Stable source description for diagnostics and logs."""
        return {
            "backend": self.backend,
            "loc": self.loc,
            "name": self.name,
            "dataset": self.dataset,
            "config_section": self.config_section,
        }


# The public API name used by dataset and pipeline type hints predates the
# handler split. It now names the abstract handler.
DataSource = SourceHandler


def get_source_identity(
    source: SourceHandler,
) -> Mapping[Path, object] | None:
    """Source identity mapping for a staged source, or ``None``."""
    return source.source_identity()
