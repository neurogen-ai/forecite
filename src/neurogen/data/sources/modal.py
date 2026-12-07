"""Modal volume source handler."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator

from .base import (
    SourceConfig,
    SourceConfigError,
    SourceHandler,
    SourceNotFoundError,
    source_error_message,
)


class ModalSourceConfig(SourceConfig):
    """Typed view of ``[source.modal]``."""

    volume: str = Field(min_length=1)

    @field_validator("volume")
    @classmethod
    def _strip_volume(cls, value: str) -> str:
        volume = value.strip()
        if not volume:
            raise ValueError("volume is required")
        return volume


class ModalSourceHandler(SourceHandler):
    """Resolve a dataset on a Modal volume mounted at ``/modal/<volume>``.

    Volume attachment happens when the Modal image and function are built. This
    handler verifies that the expected mount exists; it does not mount
    anything itself.
    """

    backend = "modal"
    config_section = "[source.modal]"
    config_type = ModalSourceConfig

    def _volume(self) -> str:
        return self.config.volume

    def _relative_name(self) -> Path:
        path = Path(self.name)
        if path.is_absolute() or any(part == ".." for part in path.parts):
            raise SourceConfigError(
                source_error_message(
                    backend=self.backend,
                    loc=self.loc,
                    name=self.name,
                    dataset=self.dataset,
                    config_section=self.config_section,
                    reason="dataset name must stay inside the mounted volume",
                )
            )
        return path

    def resolve(self) -> Path:
        volume = self._volume()
        mount = Path("/modal") / volume
        if not mount.exists():
            raise SourceNotFoundError(
                source_error_message(
                    backend=self.backend,
                    loc=self.loc,
                    name=self.name,
                    dataset=self.dataset,
                    config_section=self.config_section,
                    resolved_path=mount,
                    reason="Modal volume is not mounted at the expected path",
                    hint=(
                        "the runtime mounts volumes at function/image build "
                        "time; check [source.modal].volume and the dispatched "
                        "function's volume configuration"
                    ),
                )
            )
        path = mount / self._relative_name()
        if not path.exists():
            raise SourceNotFoundError(
                source_error_message(
                    backend=self.backend,
                    loc=self.loc,
                    name=self.name,
                    dataset=self.dataset,
                    config_section=self.config_section,
                    resolved_path=path,
                    reason="dataset directory does not exist on the mounted volume",
                    hint="stage it onto the volume before dispatch",
                )
            )
        return path

    def resolve_output(self) -> Path:
        mount = Path("/modal") / self._volume()
        if not mount.exists():
            raise SourceNotFoundError(
                source_error_message(
                    backend=self.backend,
                    loc=self.loc,
                    name=self.name,
                    dataset=self.dataset,
                    config_section=self.config_section,
                    resolved_path=mount,
                    reason="Modal volume is not mounted at the expected path",
                    hint=(
                        "the runtime mounts volumes at function/image build "
                        "time; check [source.modal].volume and the dispatched "
                        "function's volume configuration"
                    ),
                )
            )
        return mount / self._relative_name()

    def describe(self) -> dict[str, object]:
        info = super().describe()
        volume = self.config.volume
        info["volume"] = volume
        info["mount"] = f"/modal/{volume}" if volume else None
        return info


class ModalDataSource(ModalSourceHandler):
    """Compatibility constructor for callers that already know volume and name."""

    def __init__(
        self,
        *,
        volume: str,
        name: str,
        dataset: str | None = None,
    ) -> None:
        super().__init__(
            loc=f"modal:{name}",
            name=name,
            config=ModalSourceConfig(volume=volume),
            dataset=dataset,
        )
