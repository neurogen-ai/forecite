from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from .base import DataSource, SourceBackend, source_remote_identity
from .local import LocalDataSource, LocalSourceBackend
from .modal import ModalDataSource, ModalSourceBackend
from .registry import (
    available_source_backends,
    build_source_backend,
    register_source_backend,
)
from .s3 import S3DatasetSource, S3SourceBackend

if TYPE_CHECKING:
    from neurogen.config.env import Env


def build_default_source_backend(env: "Env") -> SourceBackend:
    """Build the backend named by ``env.source['default']`` with its config.

    Non-dataset apps use this machine-level selector. Dataset locations have
    their own ``resolve_dataset_source`` because a dataset ``loc`` scheme wins
    over ``[source].default``.
    """
    name = env.source.get("default", "local")
    return build_source_backend(name, env.source.get(name, {}))


def resolve_dataset_source(
    loc: str,
    env: "Env",
    *,
    max_workers: int = 4,
    retries: int = 3,
    disk_reserve: int | str = "10 GiB",
) -> DataSource:
    """Resolve a dataset ``loc`` to a backend source.

    ``s3://<bucket>[/<prefix>]`` stages the remote prefix and returns a local
    directory. An explicit ``local:<name>`` and a bare name both resolve
    through the local backend, independent of ``[source].default``; the scheme
    wins over the machine default. ``max_workers``, ``retries``, and
    ``disk_reserve`` are per-run staging tuning for the S3 backend only.
    """
    location = loc.strip()
    if not location:
        raise ValueError("Dataset loc must be a non-empty string")
    parts = urlsplit(location)
    scheme = parts.scheme.lower()
    if scheme == "s3":
        config: dict[str, Any] = dict(env.source.get("s3") or {})
        config.update(
            {
                "max_workers": max_workers,
                "retries": retries,
                "disk_reserve": disk_reserve,
            }
        )
        return build_source_backend("s3", config).get_source(location)

    if scheme == "local":
        name = location.split(":", 1)[1]
        if not name:
            raise ValueError("local: dataset locations must name a dataset")
        config = dict(env.source.get("local") or {})
        return build_source_backend("local", config).get_source(name)

    # Bare names stay local for backward compatibility. A URI-looking value
    # with an unsupported scheme is a mistake, not a dataset name.
    if scheme and "://" in location:
        raise ValueError(
            f"Unsupported dataset loc scheme {scheme!r} in {loc!r}; use "
            "s3://<bucket>[/<prefix>] or a local dataset name"
        )
    config = dict(env.source.get("local") or {})
    return build_source_backend("local", config).get_source(location)


__all__ = [
    "DataSource",
    "SourceBackend",
    "LocalDataSource",
    "LocalSourceBackend",
    "ModalDataSource",
    "ModalSourceBackend",
    "S3DatasetSource",
    "S3SourceBackend",
    "available_source_backends",
    "build_source_backend",
    "build_default_source_backend",
    "register_source_backend",
    "resolve_dataset_source",
    "source_remote_identity",
]
