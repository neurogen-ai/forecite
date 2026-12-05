"""Environment / machine settings.

Typed :class:`Env` dataclass loaded from ``config.toml`` at the project root
(``<project root>/config.toml``, or the legacy ``<project root>/config/config.toml``)
with optional CLI overrides. A directory with no project marker reads no config
and falls back to the library defaults (plan section 7.3).  No module-level
singletons or PEP 562 shims remain.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from neurogen.config.credentials import load_dotenv_if_present
from neurogen.config.settings import resolve_settings
from neurogen.project import project_config_path, resolve_project


@dataclass(frozen=True, kw_only=True)
class GpuConfig:
    """Typed view of ``[runtime.modal.gpu]``.

    ``default`` applies to every remote GPU workload. Each optional key
    overrides it for one workload. ``preprocess`` controls the embedding
    container; the preprocess pipeline itself runs on CPU.
    """

    default: str = "L4"
    preprocess: str | None = None
    train: str | None = None
    eval: str | None = None

    def __post_init__(self) -> None:
        for name in ("default", "preprocess", "train", "eval"):
            value = getattr(self, name)
            if name == "default":
                if not isinstance(value, str) or not value:
                    raise ValueError(
                        "[runtime.modal.gpu].default must be a non-empty string"
                    )
            elif value is not None and (
                not isinstance(value, str) or not value
            ):
                raise ValueError(
                    f"[runtime.modal.gpu].{name} must be a non-empty string "
                    "or omitted"
                )

    def resolve(self, workload: Literal["preprocess", "train", "eval"]) -> str:
        """Return the GPU for ``workload``, falling back to ``default``."""
        override = getattr(self, workload)
        return override if override is not None else self.default


@dataclass(frozen=True, kw_only=True)
class ModalRuntimeConfig:
    """Typed view of ``[runtime.modal]`` from the project ``config.toml``.

    Defaults mirror the historical module-level fallbacks in
    ``runtime.modal_runtime``. ``tracking_uri`` is ``None`` when unset, meaning
    inherit ``[env].tracking_uri``.
    """

    project: str = "forecite"
    gpu: GpuConfig = field(default_factory=GpuConfig)
    # Modal app name: config, then project distribution, then "neurogen".
    app_name: str | None = None
    # Image torch pin and its index. A locally tagged build such as +cu124
    # needs an explicit index URL because PyPI has no local-tag wheels.
    torch_version: str = "2.6.0+cu124"
    torch_index_url: str | None = "https://download.pytorch.org/whl/cu124"
    embedder_batch_size: int = 64
    # The image Python is independent of the client interpreter. The train/eval
    # payload is kept free of ``pathlib`` objects so a 3.13 client can dispatch
    # to a 3.12 image (see ``runtime.modal_env.wire_env``).
    python_version: str = "3.12"
    raw_volume: str = "openalex-raw"
    staged_volume: str = "openalex-staged"
    checkpoint_volume: str | None = None
    timeout: int = 86400
    tracking_uri: str | None = None
    secrets: list[str] = field(default_factory=list)


@dataclass(frozen=True, kw_only=True)
class Env:
    """Machine-specific settings that are not experiment-relevant.

    ``artifact_uri`` is the user-facing artifact destination. It selects the
    experiment's processor stack and carries no server address: ``mlflow://``
    uses ``tracking_uri`` for the MLflow server, and
    ``s3://<bucket>[/<prefix>]`` addresses object storage.

    ``image`` is the raw ``[image]`` table. It stays unparsed here so this
    module carries no image semantics; :mod:`neurogen.image.plan` owns the
    typed view.
    """

    tracking_uri: str
    artifact_uri: str = "mlflow://"
    runtime: dict[str, Any] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)
    models: dict[str, Any] = field(default_factory=dict)
    image: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        raw = self.artifact_uri
        if not isinstance(raw, str):
            _validate_artifact_uri(raw)
        canonical = canonical_artifact_uri(raw)
        _validate_artifact_uri(canonical)
        # Frozen dataclass: store the canonical value so every later
        # ``mlflow://``/``s3://`` comparison sees the same scheme casing.
        object.__setattr__(self, "artifact_uri", canonical)


def canonical_artifact_uri(artifact_uri: str) -> str:
    """Lowercase only the artifact URI scheme.

    Bucket, key and path components keep their case: S3 object keys are
    case-sensitive, and the backend grammar only names the scheme in
    lowercase. Strings without a scheme separator are returned unchanged.
    """
    scheme, separator, rest = artifact_uri.partition(":")
    if not separator:
        return artifact_uri
    return scheme.lower() + separator + rest


def _validate_artifact_uri(artifact_uri: object) -> None:
    """Reject artifact destinations outside the supported backend schemes."""
    if not isinstance(artifact_uri, str) or not artifact_uri:
        raise ValueError(
            "Env.artifact_uri must be a non-empty string; use mlflow:// or "
            "s3://<bucket>[/<prefix>]"
        )
    parts = urlsplit(artifact_uri)
    scheme = parts.scheme.lower()
    if scheme in {"http", "https"}:
        raise ValueError(
            f"Unsupported artifact URI {artifact_uri!r}: an HTTP(S) artifact "
            "URL belongs in --tracking-uri or [env].tracking_uri, not in the "
            "artifact URI. Use mlflow:// or s3://<bucket>[/<prefix>]."
        )
    if scheme == "mlflow":
        if parts.netloc or parts.path.strip("/"):
            raise ValueError(
                f"Unsupported artifact URI {artifact_uri!r}: mlflow:// carries "
                "no server address. Set the server with --tracking-uri or "
                "[env].tracking_uri and keep the artifact URI as mlflow://."
            )
        return
    if scheme == "s3":
        if not parts.netloc:
            raise ValueError(
                f"Unsupported artifact URI {artifact_uri!r}: s3:// must name "
                "a bucket, as in s3://<bucket>[/<prefix>]"
            )
        if parts.query or parts.fragment:
            raise ValueError(
                f"Unsupported artifact URI {artifact_uri!r}: s3:// artifact "
                "URIs are s3://<bucket>[/<prefix>] with no query or fragment"
            )
        return
    raise ValueError(
        f"Unsupported artifact URI scheme {scheme!r} in {artifact_uri!r}; "
        "use mlflow:// or s3://<bucket>[/<prefix>]"
    )


def _config_toml_path() -> Path | None:
    """The user config file, resolved at the project root (section 7.3).

    ``None`` when no project is found; the builtin defaults then apply, so a
    builtin experiment runs with no project on disk.
    """
    return project_config_path(resolve_project())


def _load_toml() -> dict[str, Any]:
    path = _config_toml_path()
    if path is None:
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> None:
    """Merge ``updates`` into ``base`` recursively."""
    for key, value in updates.items():
        if isinstance(value, dict) and key in base and isinstance(base[key], dict):
            _deep_update(base[key], value)
        else:
            base[key] = value


def load_env(
    overrides: dict[str, Any] | None = None,
    source_overrides: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
) -> Env:
    """Load ``[env]``, ``[source]``, ``[runtime]``, ``[models]`` and ``[image]``.

    ``[source]`` defines the default data-source backend and its config. CLI
    flags can override ``tracking_uri``/``artifact_uri`` via ``overrides`` and
    source-backend options via ``source_overrides``. ``[models]`` is the local
    model registry consumed by the ``local:`` embedder scheme. ``[image]`` is
    the ``neurogen image export`` section, passed through raw.

    ``settings`` is the parsed root ``--settings`` document. When supplied it
    *replaces* the project ``config.toml`` instead of merging with it, so a
    rented container does not need a project file on disk. ``None`` keeps the
    project document and its no-file defaults.
    """
    overrides = overrides or {}
    # Cloudflare Access service tokens and other MLflow env ride the gitignored
    # repo-root .env; basic auth is scrubbed on load. Missing file is a no-op
    # (containers use a Modal secret instead).
    load_dotenv_if_present()
    data = settings if settings is not None else _load_toml()
    env_data = data.get("env", {})
    if "artifact_loc" in env_data:
        raise ValueError(
            "[env].artifact_loc was removed; use [env].artifact_uri with "
            "mlflow:// or s3://<bucket>[/<prefix>]"
        )

    models = data.get("models", {})
    if not isinstance(models, dict):
        raise ValueError(
            "[models] must be a table of name -> entry in config.toml, got "
            f"{type(models).__name__}"
        )

    # ``settings`` belongs to the caller; defaults and source overrides must
    # not mutate that document.
    source = copy.deepcopy(data.get("source", {}))
    source.setdefault("default", "local")
    source.setdefault("local", {})
    source["local"].setdefault("base_dir", "/tmp/data")
    if source_overrides:
        _deep_update(source, source_overrides)

    tracking_uri = overrides.get("tracking_uri")
    if tracking_uri is None:
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if tracking_uri is None:
        tracking_uri = env_data.get("tracking_uri", "sqlite:///mlflow.db")

    return Env(
        tracking_uri=tracking_uri,
        artifact_uri=overrides.get(
            "artifact_uri", env_data.get("artifact_uri", "mlflow://")
        ),
        runtime=data.get("runtime", {}),
        source=source,
        models=models,
        image=data.get("image", {}),
    )


def load_env_for_ctx(
    obj: dict[str, Any] | None,
    overrides: dict[str, Any] | None = None,
    source_overrides: dict[str, Any] | None = None,
) -> Env:
    """Load :class:`Env` using the root callback's raw ``--settings`` value.

    The root callback stores the settings spec without fetching it, so commands
    that never call this helper stay network- and SDK-free. ``--tracking-uri``
    is resolved before the settings source and passed to
    :func:`resolve_settings` for the ``mlflow://`` guard.
    """
    settings_spec = obj.get("settings") if isinstance(obj, dict) else None
    document: dict[str, Any] | None = None
    if settings_spec is not None:
        # ``.env`` may carry MLFLOW_TRACKING_URI; load it before the guard so
        # the same chain the command uses applies to settings resolution.
        load_dotenv_if_present()
        document = resolve_settings(
            settings_spec,
            tracking_uri=(overrides or {}).get("tracking_uri"),
        )

    kwargs: dict[str, Any] = {}
    if overrides:
        kwargs["overrides"] = overrides
    if source_overrides:
        kwargs["source_overrides"] = source_overrides
    if document is not None:
        kwargs["settings"] = document
    return load_env(**kwargs)


def _gpu_config(raw: Any) -> GpuConfig:
    """Build a typed :class:`GpuConfig` from the nested GPU table."""
    if not isinstance(raw, dict):
        raise ValueError("[runtime.modal].gpu must be a table in config.toml")
    known = {f.name for f in dataclasses.fields(GpuConfig)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"Unknown keys in [runtime.modal.gpu]: {unknown}")
    return GpuConfig(**raw)


def modal_runtime_config_from_section(
    raw: dict[str, Any], *, require_checkpoint_volume: bool = False
) -> ModalRuntimeConfig:
    """Build a typed config from the raw ``[runtime.modal]`` table.

    Import-time Modal decorators use this directly so the client and the
    container re-import share one parser and one set of defaults.
    """
    if not isinstance(raw, dict):
        raise ValueError("[runtime.modal] must be a table in config.toml")

    known: dict[str, Any] = {}
    for f in dataclasses.fields(ModalRuntimeConfig):
        if f.name == "gpu":
            continue
        if f.name in raw:
            known[f.name] = raw[f.name]
    unknown = sorted(set(raw) - {f.name for f in dataclasses.fields(ModalRuntimeConfig)})
    if unknown:
        raise ValueError(f"Unknown keys in [runtime.modal]: {unknown}")
    known["gpu"] = _gpu_config(raw.get("gpu", {}))

    cfg = ModalRuntimeConfig(**known)
    if not isinstance(cfg.torch_version, str) or not cfg.torch_version:
        raise ValueError("[runtime.modal].torch_version must be a non-empty string")
    if cfg.torch_index_url is not None and not isinstance(cfg.torch_index_url, str):
        raise ValueError("[runtime.modal].torch_index_url must be a string or omitted")
    if cfg.app_name is not None and not isinstance(cfg.app_name, str):
        raise ValueError("[runtime.modal].app_name must be a string or omitted")
    if "+" in cfg.torch_version and not cfg.torch_index_url:
        raise ValueError(
            "[runtime.modal].torch_version "
            f"{cfg.torch_version!r} carries a local tag, so pip cannot resolve "
            "it from its default index. Set [runtime.modal].torch_index_url "
            "(for example https://download.pytorch.org/whl/cu124) or use a "
            "PyPI version without a '+' tag."
        )
    if not isinstance(cfg.secrets, list) or any(
        not isinstance(s, str) for s in cfg.secrets
    ):
        raise ValueError(
            "[runtime.modal].secrets must be a list of secret names"
        )
    if require_checkpoint_volume and not cfg.checkpoint_volume:
        raise ValueError(
            "[runtime.modal].checkpoint_volume is required for remote "
            "train/eval. Add it to config.toml under [runtime.modal]."
        )
    return cfg


def modal_runtime_config(
    env: Env, *, require_checkpoint_volume: bool = False
) -> ModalRuntimeConfig:
    """Build a typed :class:`ModalRuntimeConfig` from ``env.runtime["modal"]``.

    Set ``require_checkpoint_volume`` for train/eval dispatch paths: without a
    checkpoint volume there is nowhere to stage checkpoint scratch inside the
    container, so the call fails fast with the key to set.
    """
    raw = env.runtime.get("modal", {})
    return modal_runtime_config_from_section(
        raw, require_checkpoint_volume=require_checkpoint_volume
    )


def assert_staged_volume_matches_source(env: Env) -> None:
    """Fail fast when the Modal source volume and staged volume disagree.

    ``[source.modal].volume`` decides which volume the data-stage jobs read
    and write; ``[runtime.modal].staged_volume`` decides which one training
    mounts. A mismatch silently points training at a different (likely empty)
    volume, so reject it when the runtime is constructed. Pure: imports no
    Modal SDK, so it is testable without the optional extra.
    """
    cfg = modal_runtime_config(env)
    configured_volume = env.source.get("modal", {}).get("volume")
    if configured_volume != cfg.staged_volume:
        raise ValueError(
            "[source.modal].volume must equal [runtime.modal].staged_volume "
            f"({cfg.staged_volume!r}); got {configured_volume!r}."
        )


def load_modal_runtime_section(*, missing_ok: bool = False) -> dict[str, Any]:
    """Return the raw ``[runtime.modal]`` table from ``config.toml``.

    ``missing_ok`` tolerates an absent ``config.toml``. The Modal image no
    longer bakes ``config/``, so a container re-imports ``runtime.modal_runtime``
    with no config file present and must fall back to ``ModalRuntimeConfig``
    defaults; per-run config travels in the job payload instead. Only the
    missing-file case is tolerated: TOML parse errors still propagate.
    """
    try:
        env = load_env()
    except FileNotFoundError:
        if not missing_ok:
            raise
        return {}
    raw = env.runtime.get("modal", {})
    if not isinstance(raw, dict):
        raise ValueError("[runtime.modal] must be a table in config.toml")
    return raw
