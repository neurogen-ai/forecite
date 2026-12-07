"""Lazy source-location parsing and handler selection.

The resolver reads only the config section for the selected source type. A
dataset using ``s3://`` therefore never validates ``[source.local].base_dir``,
and a bare name follows the machine-level ``[source].default``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from .base import Purpose, SourceConfigError, SourceHandler, source_error_message
from .local import LocalSourceHandler
from .modal import ModalSourceHandler
from .s3 import S3SourceConfig, S3SourceHandler

if TYPE_CHECKING:
    from neurogen.config.env import Env


#: Scheme to handler class. Explicit locs dispatch through this table; a bare
#: name is first resolved to a backend through ``[source].default``.
SOURCE_HANDLERS: dict[str, type[SourceHandler]] = {
    "local": LocalSourceHandler,
    "modal": ModalSourceHandler,
    "s3": S3SourceHandler,
}

SUPPORTED_SOURCE_FORMS = (
    "s3://<bucket>[/<prefix>], modal:<name>, "
    "modal://<volume>/<name>, local:<name>, or a bare name"
)


@dataclass(frozen=True)
class SourceSpec:
    """Parsed, not-yet-validated source location."""

    loc: str
    backend: str
    name: str
    config_section: str
    config: dict[str, Any]
    dataset: str | None = None
    require_exists: bool = True


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(value, dict) and key in base and isinstance(base[key], dict):
            _deep_update(base[key], value)
        else:
            base[key] = value


def parse_source_options(opts: list[str]) -> dict[str, Any]:
    """Parse ``--source-opt key=value`` flags into a nested dict."""
    result: dict[str, Any] = {}
    for opt in opts:
        if "=" not in opt:
            raise SourceConfigError(
                f"Invalid --source-opt {opt!r}; expected key=value"
            )
        key, value = opt.split("=", 1)
        if value.isdigit():
            value = int(value)
        parts = key.split(".")
        target = result
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return result


class SourceResolver:
    """Select one source handler lazily, based on a dataset loc."""

    def __init__(self, env: "Env") -> None:
        self.env = env

    def parse(
        self,
        loc: str,
        *,
        purpose: Purpose = "input",
        dataset: str | None = None,
        backend: str | None = None,
        source_options: dict[str, Any] | None = None,
        staging: dict[str, Any] | None = None,
    ) -> SourceSpec:
        if purpose not in {"input", "output"}:
            raise SourceConfigError(
                f"Source purpose must be 'input' or 'output', got {purpose!r}"
            )
        raw = loc.strip()
        if not raw:
            raise SourceConfigError("Source loc must be a non-empty string")
        parts = urlsplit(raw)
        scheme = parts.scheme.lower()
        require_exists = purpose == "input"
        options = dict(source_options or {})

        if scheme == "s3":
            if backend is not None and backend != "s3":
                raise SourceConfigError(
                    source_error_message(
                        backend="s3",
                        loc=raw,
                        name=parts.path.strip("/"),
                        dataset=dataset,
                        config_section="[source.s3]",
                        reason=(
                            f"explicit s3:// loc conflicts with requested "
                            f"backend {backend!r}"
                        ),
                    )
                )
            config = dict(self.env.source.get("s3") or {})
            _deep_update(config, options)
            _deep_update(config, staging or {})
            return SourceSpec(
                loc=raw,
                backend="s3",
                name=parts.path.strip("/"),
                config_section="[source.s3]",
                config=config,
                dataset=dataset,
                require_exists=require_exists,
            )

        if scheme == "local":
            name = raw.split(":", 1)[1]
            if not name:
                raise SourceConfigError(
                    "local: source locations must name a dataset. "
                    f"Supported source forms: {SUPPORTED_SOURCE_FORMS}."
                )
            if backend is not None and backend != "local":
                raise SourceConfigError(
                    f"Explicit local: loc conflicts with requested backend {backend!r}"
                )
            config = dict(self.env.source.get("local") or {})
            _deep_update(config, options)
            return SourceSpec(
                loc=raw,
                backend="local",
                name=name,
                config_section="[source.local]",
                config=config,
                dataset=dataset,
                require_exists=require_exists,
            )

        if scheme == "modal":
            if raw.lower().startswith("modal://"):
                volume = parts.netloc
                name = parts.path.lstrip("/")
                if not volume or not name:
                    raise SourceConfigError(
                        "modal:// source locations must use "
                        "modal://<volume>/<name>. "
                        f"Supported source forms: {SUPPORTED_SOURCE_FORMS}."
                    )
                config = dict(self.env.source.get("modal") or {})
                config["volume"] = volume
            else:
                name = raw.split(":", 1)[1]
                if not name:
                    raise SourceConfigError(
                        "modal: source locations must name a dataset. "
                        f"Supported source forms: {SUPPORTED_SOURCE_FORMS}."
                    )
                config = dict(self.env.source.get("modal") or {})
            if backend is not None and backend != "modal":
                raise SourceConfigError(
                    f"Explicit modal loc conflicts with requested backend {backend!r}"
                )
            _deep_update(config, options)
            return SourceSpec(
                loc=raw,
                backend="modal",
                name=name,
                config_section="[source.modal]",
                config=config,
                dataset=dataset,
                require_exists=require_exists,
            )

        if scheme and "://" in raw:
            raise SourceConfigError(
                f"Unsupported source loc scheme {scheme!r} in {raw!r}. "
                f"Supported source forms: {SUPPORTED_SOURCE_FORMS}."
            )

        selected = backend or str(self.env.source.get("default", "local"))
        if selected == "s3":
            raise SourceConfigError(
                source_error_message(
                    backend="s3",
                    loc=raw,
                    name=raw,
                    dataset=dataset,
                    config_section="[source.s3]",
                    reason=(
                        "a bare dataset name cannot select the S3 backend because "
                        "S3 needs an explicit bucket and prefix"
                    ),
                    hint="use s3://<bucket>[/<prefix>]",
                )
            )
        if selected not in SOURCE_HANDLERS:
            raise SourceConfigError(
                f"Unknown source backend {selected!r}; use one of "
                f"{sorted(SOURCE_HANDLERS)} or an explicit s3:// loc"
            )
        config = dict(self.env.source.get(selected) or {})
        _deep_update(config, options)
        return SourceSpec(
            loc=raw,
            backend=selected,
            name=raw,
            config_section=f"[source.{selected}]",
            config=config,
            dataset=dataset,
            require_exists=require_exists,
        )

    def handler(self, spec: SourceSpec) -> SourceHandler:
        handler_cls = SOURCE_HANDLERS.get(spec.backend)
        if handler_cls is None:
            raise SourceConfigError(
                f"Unknown source backend {spec.backend!r}; use one of "
                f"{sorted(SOURCE_HANDLERS)}"
            )
        return handler_cls(
            loc=spec.loc,
            name=spec.name,
            config=spec.config,
            dataset=spec.dataset,
            require_exists=spec.require_exists,
        )

    def resolve(
        self,
        loc: str,
        *,
        purpose: Purpose = "input",
        dataset: str | None = None,
        backend: str | None = None,
        source_options: dict[str, Any] | None = None,
        staging: dict[str, Any] | None = None,
    ) -> SourceHandler:
        spec = self.parse(
            loc,
            purpose=purpose,
            dataset=dataset,
            backend=backend,
            source_options=source_options,
            staging=staging,
        )
        return self.handler(spec)


def resolve_source(
    loc: str,
    env: "Env",
    *,
    purpose: Purpose = "input",
    dataset: str | None = None,
    backend: str | None = None,
    source_options: dict[str, Any] | None = None,
    staging: dict[str, Any] | None = None,
) -> SourceHandler:
    """Resolve one loc through the selected backend."""
    return SourceResolver(env).resolve(
        loc,
        purpose=purpose,
        dataset=dataset,
        backend=backend,
        source_options=source_options,
        staging=staging,
    )


def resolve_dataset_source(
    loc: str,
    env: "Env",
    *,
    dataset: str | None = None,
    max_workers: int = S3SourceConfig.max_workers,
    retries: int = S3SourceConfig.retries,
    disk_reserve: int | str = S3SourceConfig.disk_reserve,
) -> SourceHandler:
    """Resolve an input dataset loc, keeping experiment staging options."""
    return resolve_source(
        loc,
        env,
        purpose="input",
        dataset=dataset,
        staging={
            "max_workers": max_workers,
            "retries": retries,
            "disk_reserve": disk_reserve,
        },
    )


def build_source_from_cli(
    env: "Env",
    *,
    loc: str,
    source_backend: str | None,
    source_opts: list[str],
    source_base_dir: Path | None,
    source_volume: str | None,
    purpose: Purpose = "input",
    dataset: str | None = None,
) -> SourceHandler:
    """Resolve data-app source flags through the same lazy resolver."""
    overrides = parse_source_options(source_opts)
    explicit_backend = source_backend

    if source_base_dir is not None:
        if source_backend is not None and source_backend != "local":
            raise SourceConfigError("--source-base-dir implies --source-backend local")
        explicit_backend = "local"
        overrides.setdefault("local", {})["base_dir"] = str(source_base_dir)

    if source_volume is not None:
        if source_backend is not None and source_backend != "modal":
            raise SourceConfigError("--source-volume implies --source-backend modal")
        explicit_backend = "modal"
        overrides.setdefault("modal", {})["volume"] = source_volume

    scheme = urlsplit(loc.strip()).scheme.lower()
    effective = explicit_backend or (
        "s3"
        if scheme == "s3"
        else "local"
        if scheme == "local"
        else "modal"
        if scheme == "modal"
        else str(env.source.get("default", "local"))
    )
    return resolve_source(
        loc,
        env,
        purpose=purpose,
        dataset=dataset,
        backend=explicit_backend,
        source_options=overrides.get(effective, {}),
    )
