"""Modal volume source handler."""

from __future__ import annotations

from pathlib import Path

from .base import (
    SourceConfigError,
    SourceHandler,
    SourceNotFoundError,
    source_error_message,
)


class ModalSourceHandler(SourceHandler):
    """Resolve a dataset on a Modal volume mounted at ``/modal/<volume>``.

    Volume attachment happens when the Modal image and function are built. This
    handler verifies that the expected mount exists; it does not mount
    anything itself.
    """

    backend = "modal"
    config_section = "[source.modal]"

    def _volume(self) -> str:
        raw = self.config.get("volume")
        if raw is None or str(raw).strip() == "":
            raise SourceConfigError(
                source_error_message(
                    backend=self.backend,
                    loc=self.loc,
                    name=self.name,
                    dataset=self.dataset,
                    config_section=self.config_section,
                    reason=(
                        "volume is missing or empty, but the Modal source "
                        "was selected"
                    ),
                    hint="set [source.modal].volume to the staged volume label",
                )
            )
        return str(raw).strip()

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
        if self.require_exists and not path.exists():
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

    def describe(self) -> dict[str, object]:
        info = super().describe()
        volume = self.config.get("volume")
        info["volume"] = None if volume is None else str(volume)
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
        require_exists: bool = False,
    ) -> None:
        super().__init__(
            loc=f"modal:{name}",
            name=name,
            config={"volume": volume},
            dataset=dataset,
            require_exists=require_exists,
        )
