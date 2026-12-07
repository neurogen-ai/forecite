"""Local filesystem source handler."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .base import (
    SourceConfig,
    SourceConfigError,
    SourceHandler,
    SourceNotFoundError,
    source_error_message,
)


@dataclass(frozen=True, kw_only=True)
class LocalSourceConfig(SourceConfig):
    """Typed view of ``[source.local]``."""

    base_dir: Path | None = None

    def __post_init__(self) -> None:
        raw = self.base_dir
        if raw is None or str(raw).strip() == "":
            raise SourceConfigError(
                "base_dir is missing or empty, but the local source backend "
                "was selected",
                hint=(
                    "set [source.local].base_dir, or use an s3:// or "
                    "modal: loc so the local section is not involved"
                ),
            )
        object.__setattr__(self, "base_dir", Path(str(raw)).expanduser())


class LocalSourceHandler(SourceHandler):
    """Resolve a dataset under ``[source.local].base_dir``.

    The section is read only when this handler is selected. Input resolution
    requires the dataset directory to exist; output resolution does not.
    """

    backend = "local"
    config_section = "[source.local]"
    config_type = LocalSourceConfig

    @property
    def base_dir(self) -> Path:
        """Return the configured local base directory."""
        base_dir = self.config.base_dir
        assert base_dir is not None  # guaranteed by LocalSourceConfig
        return base_dir

    def _base_dir(self) -> Path:
        base_dir = self.base_dir
        if not base_dir.exists():
            raise SourceNotFoundError(
                source_error_message(
                    backend=self.backend,
                    loc=self.loc,
                    name=self.name,
                    dataset=self.dataset,
                    config_section=self.config_section,
                    resolved_path=base_dir,
                    reason="base_dir does not exist",
                    hint=(
                        "create it or point [source.local].base_dir at a "
                        "directory that exists"
                    ),
                )
            )
        if not base_dir.is_dir():
            raise SourceConfigError(
                source_error_message(
                    backend=self.backend,
                    loc=self.loc,
                    name=self.name,
                    dataset=self.dataset,
                    config_section=self.config_section,
                    resolved_path=base_dir,
                    reason="base_dir is not a directory",
                )
            )
        return base_dir

    def _relative_name(self) -> Path:
        path = Path(self.name)
        if path.is_absolute():
            raise SourceConfigError(
                source_error_message(
                    backend=self.backend,
                    loc=self.loc,
                    name=self.name,
                    dataset=self.dataset,
                    config_section=self.config_section,
                    reason="dataset name must be relative to base_dir",
                )
            )
        if any(part == ".." for part in path.parts):
            raise SourceConfigError(
                source_error_message(
                    backend=self.backend,
                    loc=self.loc,
                    name=self.name,
                    dataset=self.dataset,
                    config_section=self.config_section,
                    reason="dataset name must not escape base_dir with '..'",
                )
            )
        return path

    def resolve(self) -> Path:
        base_dir = self._base_dir()
        path = (base_dir / self._relative_name()).resolve()
        if self.require_exists and not path.exists():
            raise SourceNotFoundError(
                source_error_message(
                    backend=self.backend,
                    loc=self.loc,
                    name=self.name,
                    dataset=self.dataset,
                    config_section=self.config_section,
                    resolved_path=path,
                    reason="dataset directory does not exist",
                    hint=(
                        "produce it with 'neurogen preprocess', or point the "
                        "dataset loc at data that exists"
                    ),
                )
            )
        return path

    def describe(self) -> dict[str, object]:
        info = super().describe()
        info["base_dir"] = str(self.config.base_dir)
        return info


class LocalDataSource(LocalSourceHandler):
    """Compatibility constructor for callers that already know base_dir and name.

    New code should go through ``SourceResolver``. This form remains useful in
    tests and generated project datasets that construct a source directly.
    """

    def __init__(
        self,
        *,
        base_dir: str | Path,
        name: str,
        dataset: str | None = None,
        require_exists: bool = False,
    ) -> None:
        super().__init__(
            loc=name,
            name=name,
            config=LocalSourceConfig(base_dir=Path(str(base_dir)).expanduser()),
            dataset=dataset,
            require_exists=require_exists,
        )
